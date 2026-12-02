# Copyright 2025 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Gemini Robotics Policy using bidirectional streaming."""

from collections.abc import Sequence
import copy
import dataclasses
import logging

import dm_env
from dm_env import specs
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np
import tree
from typing_extensions import override

from safari_sdk.model import additional_observations_provider
from safari_sdk.model import bidi_remote_model_interface
from safari_sdk.model import constants

# Latency metrics reported through the `extra` output, in milliseconds.
_LATENCY_METRIC_KEYS = bidi_remote_model_interface.LATENCY_METRIC_KEYS


@dataclasses.dataclass(kw_only=True)
class EpisodeStatistics:
  """Statistics for an episode.

  Attributes:
    action_stall_count: The number of times during an episode the policy had to
      wait for a new action chunk from the model because it had run out of
      buffered actions. This metric is used to measure the performance of the
      asynchronous inference, as ideally the policy should never have to wait
      for the model. It is only incremented in ASYNCHRONOUS mode when the policy
      needs to block execution to wait for the next action from the model.
  """

  action_stall_count: int


@dataclasses.dataclass
class _InFlightQuery:
  """Bundles an `ActionHorizon` with per-query policy metadata.

  Attributes:
    horizon: The streamed `ActionHorizon` returned by `query_model()`.
    stats_reported: Whether latency metrics have been emitted in `extra` for
      this query.
  """

  horizon: bidi_remote_model_interface.ActionHorizon
  stats_reported: bool = False


class BidiGeminiRoboticsPolicy(gdmr_policy.Policy[np.ndarray]):
  """Policy which uses the Gemini Robotics bidirectional streaming API."""

  def __init__(
      self,
      serve_id: str,
      task_instruction_key: str,
      image_observation_keys: Sequence[str],
      proprioceptive_observation_keys: Sequence[str],
      min_replan_interval: int = 15,
      inference_mode: constants.InferenceMode = constants.InferenceMode.ASYNCHRONOUS,
      additional_observations_providers: Sequence[
          additional_observations_provider.AdditionalObservationsProvider
      ] = (),
      robotics_api_connection: constants.RoboticsApiConnectionType = constants.RoboticsApiConnectionType.CLOUD,
      image_compression_jpeg_quality: int = constants.DEFAULT_JPEG_QUALITY,
      action_conditioning_chunk_length: int | None = None,
      action_conditioning_resample_factor: float | None = None,
      request_timeout: float = 30.0,
      asynchronous_inference: bool | None = None,
  ):
    """Initializes the evaluation policy.

    Note: this policy has an implicit state which is not returned by the
    functions.

    Important: Before using the policy (i.e. calling `initial_state` and `step`)
    you must initialize it by providing the timestep spec by calling
    `step_spec`.

    Args:
      serve_id: The serve ID to use for the policy.
      task_instruction_key: The key of the task instruction in the observation.
      image_observation_keys: A list of observation keys that are related to
        images.
      proprioceptive_observation_keys: The list of observation keys that are
        related to proprioceptive sensors (e.g. joints).
      min_replan_interval: The minimum number of steps to wait before replanning
        the task instruction.
      inference_mode: Whether to execute streamed chunks incrementally
        (ASYNCHRONOUS) or wait for the complete response horizon before stepping
        (SYNCHRONOUS).
      additional_observations_providers: A sequence of providers for additional
        observations.
      robotics_api_connection: Connection type for the Robotics API. Must be
        CLOUD.
      image_compression_jpeg_quality: The JPEG quality for encoding images.
      action_conditioning_chunk_length: Number of future actions from the active
        horizon used to condition overlapped replan queries when
        `asynchronous_inference=True`. Must be positive when
        `asynchronous_inference=True`, and `None` when
        `asynchronous_inference=False`.
      action_conditioning_resample_factor: Deprecated. Must be None or 1.0. The
        policy sends the conditioning actions at the rate the robot executes
        them, so it never resamples them. The argument remains only because the
        atari policy registry and the omega_star bidi agent still pass it.
      request_timeout: Seconds to wait for each individual response chunk, not
        for the whole request. The policy's own stall backstop is derived from
        this and is deliberately more permissive, so that a slow chunk is
        reported by the model interface rather than by the policy.
      asynchronous_inference: Whether to enable overlapped asynchronous
        replanning with action conditioning once `min_replan_interval` actions
        have been consumed. When `False`, `ASYNCHRONOUS` `inference_mode`
        streams chunks from a single query until its horizon is exhausted before
        issuing the next query. When `None` (default), inferred as `True` when
        `action_conditioning_chunk_length` is provided and `False` otherwise.

    Raises:
      ValueError: `robotics_api_connection` is not CLOUD, `request_timeout` or
        `min_replan_interval` is not positive,
        `action_conditioning_resample_factor` is not None or 1.0, or
        `asynchronous_inference`, `inference_mode`, and
        `action_conditioning_chunk_length` are inconsistent.
    """
    if robotics_api_connection != constants.RoboticsApiConnectionType.CLOUD:
      raise ValueError(
          'BidiGeminiRoboticsPolicy only supports robotics_api_connection '
          f'{constants.RoboticsApiConnectionType.CLOUD}, but got '
          f'{robotics_api_connection}.'
      )
    if min_replan_interval <= 0:
      raise ValueError(
          f'min_replan_interval must be positive, got {min_replan_interval}.'
      )
    # TODO: Remove `action_conditioning_resample_factor` once the
    # atari policy registry and the omega_star bidi agent stop passing it.
    if action_conditioning_resample_factor not in (None, 1.0):
      raise ValueError(
          'action_conditioning_resample_factor is deprecated and must be None'
          f' or 1.0, got {action_conditioning_resample_factor}.'
      )
    if asynchronous_inference is None:
      # TODO: Default asynchronous_inference to False once downstream
      # policy registries pass asynchronous_inference explicitly.
      asynchronous_inference = action_conditioning_chunk_length is not None
    if (
        asynchronous_inference
        and inference_mode != constants.InferenceMode.ASYNCHRONOUS
    ):
      raise ValueError(
          'asynchronous_inference=True requires'
          ' inference_mode=InferenceMode.ASYNCHRONOUS, got'
          f' {inference_mode}.'
      )
    if asynchronous_inference and (
        action_conditioning_chunk_length is None
        or action_conditioning_chunk_length <= 0
    ):
      raise ValueError(
          'action_conditioning_chunk_length must be positive when'
          ' asynchronous_inference=True, got'
          f' {action_conditioning_chunk_length}.'
      )
    if (
        not asynchronous_inference
        and action_conditioning_chunk_length is not None
    ):
      raise ValueError(
          'action_conditioning_chunk_length must be None when'
          ' asynchronous_inference=False, got'
          f' {action_conditioning_chunk_length}.'
      )

    self._model = bidi_remote_model_interface.BidiRemoteModelInterface(
        serve_id=serve_id,
        robotics_api_connection=robotics_api_connection,
        task_instruction_key=task_instruction_key,
        proprioceptive_observation_keys=proprioceptive_observation_keys,
        image_observation_keys=image_observation_keys,
        image_compression_jpeg_quality=image_compression_jpeg_quality,
        request_timeout=request_timeout,
        additional_observations_providers=additional_observations_providers,
    )

    # These are used only to validate the timestep spec in step_spec.
    self._string_observations_keys = [task_instruction_key]
    self._image_observation_keys = list(image_observation_keys)
    self._proprioceptive_observation_keys = list(
        proprioceptive_observation_keys
    )
    self._additional_observations_providers = list(
        additional_observations_providers
    )

    self._min_replan_interval = min_replan_interval
    self._action_conditioning_chunk_length = action_conditioning_chunk_length

    self._dummy_state = np.zeros(())

    # Actions of the query issued by `_setup()`, kept only to derive specs.
    self._spec_probe_actions = np.array([])
    self._action_spec: gdmr_types.UnboundedArraySpec | None = None
    self._timestep_spec: gdmr_types.TimeStepSpec | None = None

    self._inference_mode = inference_mode
    self._asynchronous_inference = asynchronous_inference
    self._initial_state_call_count = 0
    # `_active_query` owns the ActionHorizon currently being executed;
    # `_pending_query` holds a replan query in flight until its first actionable
    # chunk arrives and supersedes `_active_query`.
    self._active_query: _InFlightQuery | None = None
    self._pending_query: _InFlightQuery | None = None

    self._last_extra = self._get_empty_extra_dict()
    self._initialize_episode_statistics()

  def _initialize_episode_statistics(self):
    """Initializes the episode statistics."""
    self._episode_statistics = EpisodeStatistics(action_stall_count=0)

  @property
  def additional_observations_providers(
      self,
  ) -> Sequence[
      additional_observations_provider.AdditionalObservationsProvider
  ]:
    """Returns the additional observations providers."""
    return self._additional_observations_providers

  @override
  def initial_state(
      self,
  ) -> gdmr_types.StateStructure[np.ndarray]:  # pyrefly: ignore[invalid-type-var]
    """Resets the policy and returns the policy initial state."""
    if self._action_spec is None:
      raise ValueError('Cannot call initial_state before calling step_spec.')

    self._cleanup_previous_state()

    if self._initial_state_call_count >= 1:
      self._model.reset()
    self._initial_state_call_count += 1

    for provider in self._additional_observations_providers:
      provider.reset()

    self._initialize_episode_statistics()

    return self._dummy_state

  @override
  def step(
      self,
      timestep: dm_env.TimeStep,
      prev_state: gdmr_types.StateStructure[np.ndarray],  # pyrefly: ignore[invalid-type-var]
  ) -> tuple[  # pyrefly: ignore[invalid-type-var]
      tuple[
          gdmr_types.ActionType,
          gdmr_types.ExtraOutputStructure[np.ndarray],
      ],
      gdmr_types.StateStructure[np.ndarray],
  ]:
    """Takes a step with the policy given an environment timestep.

    Args:
      timestep: An instance of environment `TimeStep`.
      prev_state: This is ignored.

    Returns:
      A tuple of ((action, extra), state) with `action` indicating the action to
      be executed, extra a dictionary containing inference latency metrics, and
      state the dummy policy state.
    """
    del prev_state  # Unused.
    assert self._action_spec is not None

    if self._inference_mode == constants.InferenceMode.ASYNCHRONOUS:
      action = self._step_async(timestep)
    else:
      action = self._step_sync(timestep)

    return (action, self._last_extra), self._dummy_state  # pyrefly: ignore[bad-return]

  @override
  def step_spec(self, timestep_spec: gdmr_types.TimeStepSpec) -> tuple[  # pyrefly: ignore[invalid-type-var]
      tuple[gdmr_types.ActionSpec, gdmr_types.ExtraOutputSpec],
      gdmr_types.StateSpec,
  ]:
    """Returns the spec of the ((action, extra), state) from `step` method."""

    observation_spec = dict(timestep_spec.observation)  # pyrefly: ignore[no-matching-overload]

    # Add additional observations specs provided by the users.
    extra_specs = {}
    for provider in self._additional_observations_providers:
      extra_specs.update(provider.get_additional_observations_spec())

    if extra_specs:
      observation_spec.update(extra_specs)

      self._timestep_spec = gdmr_types.TimeStepSpec(
          observation=observation_spec,
          step_type=timestep_spec.step_type,
          reward=timestep_spec.reward,
          discount=timestep_spec.discount,
      )
    else:
      self._timestep_spec = timestep_spec

    assert self._timestep_spec is not None
    observation_spec = self._timestep_spec.observation

    # Validate that the timestep_spec contains the required keys.
    if self._string_observations_keys and not all(
        string_obs_key in observation_spec  # pyrefly: ignore[not-iterable]
        for string_obs_key in self._string_observations_keys
    ):
      raise ValueError(
          'timestep_spec does not contain all string observation keys.'
          f' Expected: {self._string_observations_keys}, actual:'
          f' {observation_spec}'
      )

    if self._image_observation_keys and not all(
        image_obs_key in observation_spec  # pyrefly: ignore[not-iterable]
        for image_obs_key in self._image_observation_keys
    ):
      raise ValueError(
          'timestep_spec does not contain all image observation keys.'
          f' Expected: {self._image_observation_keys}, actual:'
          f' {observation_spec}'
      )
    if self._proprioceptive_observation_keys and not all(
        proprio_obs_key in observation_spec  # pyrefly: ignore[not-iterable]
        for proprio_obs_key in self._proprioceptive_observation_keys
    ):
      raise ValueError(
          'timestep_spec does not contain all proprioceptive observation keys.'
          f' Expected: {self._proprioceptive_observation_keys}, actual:'
          f' {observation_spec}'
      )

    if self._action_spec is None:
      logging.warning('action_spec is None, initializing policy.')
      self._setup()
    if self._action_spec is None:
      raise ValueError('action_spec is None, setup failed')

    extra_spec = {
        key: specs.Array(shape=(), dtype=np.float32)
        for key in _LATENCY_METRIC_KEYS
    }
    extra_spec.update({
        'inference_sent': specs.Array(shape=(), dtype=np.uint8),
        'actions_left': specs.Array(shape=(), dtype=np.int32),
        'action_chunk': specs.Array(
            shape=self._spec_probe_actions.shape,
            dtype=self._spec_probe_actions.dtype,
        ),
    })

    return (  # pyrefly: ignore[bad-return]
        self._action_spec,
        extra_spec,
    ), specs.Array(shape=(), dtype=np.float32)

  def _setup(self):
    """Initializes the policy."""
    if self._timestep_spec is None:
      raise ValueError('timestep_spec is None. Call step_spec first.')

    empty_observation = tree.map_structure(
        lambda s: s.generate_value(), self._timestep_spec.observation
    )

    # Some models require a non-empty task instruction to be present
    observation_spec = dict(self._timestep_spec.observation)  # pyrefly: ignore[no-matching-overload]
    non_empty_strings = {
        key: np.array('non empty string', dtype=np.dtypes.StringDType())  # pyrefly: ignore[missing-attribute]
        for key, spec in observation_spec.items()
        if isinstance(spec, specs.StringArray)
    }
    empty_observation.update(non_empty_strings)
    for key in self._image_observation_keys:
      if (
          key in empty_observation
          and isinstance(empty_observation[key], np.ndarray)
          and empty_observation[key].dtype == object
      ):
        empty_observation[key] = np.zeros(
            empty_observation[key].shape, dtype=np.uint8
        )

    self._model.reset()
    probe_horizon = self._model.query_model(empty_observation)
    self._spec_probe_actions = probe_horizon.snapshot(wait_until_exhausted=True)

    # We support only sequence of actions, that is a 2D array with (num_actions,
    # action_dim) shape.
    if self._spec_probe_actions.ndim != 2:
      raise ValueError(
          'Action returned by the model must be a 2D array, got'
          f' {self._spec_probe_actions.shape}.'
      )
    # First axis is the number of actions.
    num_of_actions_per_request = self._spec_probe_actions.shape[0]
    if self._asynchronous_inference:
      assert self._action_conditioning_chunk_length is not None
      required_buffer_size = (
          self._action_conditioning_chunk_length + self._min_replan_interval
      )
      if num_of_actions_per_request < required_buffer_size:
        raise ValueError(
            'Number of actions per request must be at least the sum of the'
            ' action conditioning chunk length and the minimum replan'
            f' interval. Got {num_of_actions_per_request} actions per request,'
            f' but require at least {required_buffer_size} actions.'
            ' (Action conditioning chunk length:'
            f' {self._action_conditioning_chunk_length},'
            f' min replan interval: {self._min_replan_interval})'
        )

    self._action_spec = gdmr_types.UnboundedArraySpec(
        shape=self._spec_probe_actions.shape[1:],
        dtype=self._spec_probe_actions.dtype,
    )

  def _promote_pending_query_if_ready(self) -> None:
    """Promotes `_pending_query` to `_active_query` when ready."""
    if self._pending_query is None:
      return
    if self._active_query is None or self._active_query.horizon.is_exhausted:
      self._active_query = self._pending_query
      self._pending_query = None
      return
    assert self._action_conditioning_chunk_length is not None
    if (
        self._pending_query.horizon.has_arrived_actions()
        and self._pending_query.horizon.actions_consumed()
        >= self._action_conditioning_chunk_length
    ):
      self._active_query = self._pending_query
      self._pending_query = None

  def _ready_for_async_inference(self) -> bool:
    """Returns whether an overlapped replan query can be issued now.

    Only meaningful when `asynchronous_inference=True`. The active query must
    have consumed at least `min_replan_interval` actions and still hold at least
    `action_conditioning_chunk_length` arrived actions that have not been
    executed, which become the conditioning chunk of the new query.
    """
    if self._active_query is None or self._active_query.horizon.is_exhausted:
      return False
    if (
        self._active_query.horizon.actions_consumed()
        < self._min_replan_interval
    ):
      return False
    assert self._action_conditioning_chunk_length is not None
    return (
        self._active_query.horizon.available_actions_count
        >= self._action_conditioning_chunk_length
    )

  def _should_replan(self) -> bool:
    """Returns whether the policy should replan."""
    assert self._action_spec is not None
    if self._pending_query is not None:
      return False
    if self._active_query is None or self._active_query.horizon.is_exhausted:
      return True
    if self._inference_mode == constants.InferenceMode.SYNCHRONOUS:
      return (
          self._active_query.horizon.actions_consumed()
          >= self._min_replan_interval
      )
    if self._asynchronous_inference:
      return self._ready_for_async_inference()
    # Without overlapped replanning, ASYNCHRONOUS mode replans only once the
    # active horizon is exhausted, which is handled above.
    return False

  def _step_sync(self, timestep: dm_env.TimeStep) -> np.ndarray:
    """Computes an action from observations."""
    observation = timestep.observation
    extra = self._get_empty_query_stats_dict()
    inference_sent = False
    if self._should_replan():
      horizon = self._model.query_model(observation)
      horizon.snapshot(wait_until_exhausted=True)
      extra = self._build_query_stats(horizon)
      self._log_inference_timing(extra)
      self._active_query = _InFlightQuery(horizon=horizon, stats_reported=True)
      inference_sent = True

    assert self._active_query is not None
    action = self._active_query.horizon.take_next_action()

    extra['inference_sent'] = np.array(inference_sent, dtype=np.uint8)
    extra['actions_left'] = np.array(
        self._active_query.horizon.available_actions_count, dtype=np.int32
    )
    extra['action_chunk'] = self._active_query.horizon.snapshot()

    self._last_extra = extra
    return action

  def _step_async(self, timestep: dm_env.TimeStep) -> np.ndarray:
    """Computes an action from the given timestep in asynchronous mode."""
    observation = timestep.observation
    is_initial_step = timestep.step_type == dm_env.StepType.FIRST

    self._promote_pending_query_if_ready()

    inference_sent = False
    if self._should_replan():
      self._pending_query = self._issue_query(observation)
      inference_sent = True
      # Without an active query to finish first (cold start or exhausted
      # horizon), the new query takes over right away.
      self._promote_pending_query_if_ready()

    if self._active_query is None:
      raise ValueError(
          'No actions left and no query in flight to produce them.'
      )

    if (
        not self._active_query.horizon.has_arrived_actions()
        and not is_initial_step
    ):
      self._episode_statistics.action_stall_count += 1

    action = self._active_query.horizon.take_next_action()
    if self._pending_query is not None:
      self._pending_query.horizon.advance_cursor()

    extra = self._get_empty_query_stats_dict()
    if (
        not self._active_query.stats_reported
        and self._active_query.horizon.chunks_received > 0
    ):
      extra = self._build_query_stats(self._active_query.horizon)
      self._log_inference_timing(extra)
      self._active_query.stats_reported = True

    extra['inference_sent'] = np.array(inference_sent, dtype=np.uint8)
    extra['actions_left'] = np.array(
        self._active_query.horizon.available_actions_count, dtype=np.int32
    )
    extra['action_chunk'] = self._active_query.horizon.snapshot()

    self._last_extra = extra
    return action

  def _issue_query(self, observation: dict[str, np.ndarray]) -> _InFlightQuery:
    """Puts a query on the wire and returns its `_InFlightQuery` bundle."""
    model_input = (
        self._prepare_model_input_for_async(observation)
        if self._asynchronous_inference and self._ready_for_async_inference()
        else observation
    )
    return _InFlightQuery(horizon=self._model.query_model(model_input))

  def _cleanup_previous_state(self) -> None:
    """Drops any queries left over from the execution that just ended."""
    self._active_query = None
    self._pending_query = None

  def _prepare_model_input_for_async(
      self,
      model_input: dict[str, np.ndarray],
  ) -> dict[str, np.ndarray]:
    """Attaches action conditioning from the active horizon to `model_input`."""
    if (
        self._active_query is None
        or self._action_conditioning_chunk_length is None
        or self._action_conditioning_chunk_length <= 0
    ):
      raise ValueError(
          '_prepare_model_input_for_async requires an active query and a'
          ' positive action_conditioning_chunk_length.'
      )
    available_actions = self._active_query.horizon.available_actions()
    if available_actions.shape[0] < self._action_conditioning_chunk_length:
      raise ValueError(
          'Insufficient arrived actions to build conditioning chunk: got'
          f' {available_actions.shape[0]}, expected at least'
          f' {self._action_conditioning_chunk_length}.'
      )
    # TODO: Consider merging `min_replan_interval` and
    # `action_conditioning_chunk_length`. With a small `min_replan_interval`,
    # the available actions after the conditioning chunk are never executed.
    conditioning_chunk = available_actions[
        : self._action_conditioning_chunk_length
    ]
    model_input_copy = dict(model_input)
    model_input_copy[constants.CONDITIONING_ENCODED_OBS_KEY] = (
        conditioning_chunk.tolist()
    )
    return model_input_copy

  def _build_query_stats(
      self, horizon: bidi_remote_model_interface.ActionHorizon
  ) -> dict[str, np.ndarray]:
    """Returns the latency metrics for the query that just produced a chunk.

    Pure: performs no logging and mutates no state, so it is safe to call
    repeatedly as chunks stream in.

    Args:
      horizon: The `ActionHorizon` of the query whose telemetry is reported.

    Returns:
      A dict keyed by `_LATENCY_METRIC_KEYS`. Metrics the telemetry cannot
      derive yet are filled with the -1.0 sentinel.
    """
    latency_ms = horizon.telemetry.latency_ms()
    return {
        key: np.array(
            -1.0 if latency_ms[key] is None else latency_ms[key],
            dtype=np.float32,
        )
        for key in _LATENCY_METRIC_KEYS
    }

  def _log_inference_timing(self, stats: dict[str, np.ndarray]) -> None:
    """Logs one summary line for a completed query.

    Args:
      stats: A dict as returned by `_build_query_stats()`.
    """
    image_encode_ms = float(stats['client_image_encode_ms'])
    logging.info(
        'Inference: total=%.1fms, remote=%.1fms, wire=%.1fms, ping=%.1fms,'
        ' client_proc=%.1fms (img_encode=%s)',
        float(stats['inference_total_ms']),
        float(stats['remote_inference_ms']),
        float(stats['client_wire_transit_ms']),
        float(stats['server_ping_ms']),
        float(stats['client_processing_ms']),
        'N/A' if image_encode_ms < 0.0 else f'{image_encode_ms:.1f}ms',
    )

  def _get_empty_query_stats_dict(self) -> dict[str, np.ndarray]:
    """Returns a dictionary with sentinel inference latency metrics."""
    sentinel = np.array(-1.0, dtype=np.float32)
    return {key: sentinel for key in _LATENCY_METRIC_KEYS}

  def _get_empty_extra_dict(self) -> dict[str, np.ndarray]:
    """Returns a dictionary with sentinel values for every `extra` key."""
    extra = self._get_empty_query_stats_dict()
    extra['inference_sent'] = np.array(0, dtype=np.uint8)
    extra['actions_left'] = np.array(0, dtype=np.int32)
    extra['action_chunk'] = np.zeros_like(self._spec_probe_actions)
    return extra

  @property
  def episode_statistics(self) -> EpisodeStatistics:
    return copy.deepcopy(self._episode_statistics)

  def close(self) -> None:
    """Closes the policy resources and underlying model interface."""
    self._cleanup_previous_state()
    self._model.close()

  def __del__(self) -> None:
    # Releases only this policy's own resources. Unlike `close()`, it must not
    # close the model, which the caller may still own and use.
    try:
      self._cleanup_previous_state()
    except AttributeError:
      # `__init__` can reject its arguments before assigning any attribute,
      # and the resulting partially constructed object is still finalized.
      pass
