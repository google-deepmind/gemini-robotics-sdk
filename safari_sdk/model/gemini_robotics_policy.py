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

"""Gemini Robotics Policy."""

from collections.abc import Sequence
from concurrent import futures
import copy
import dataclasses
import logging
import threading
import time
from typing import Any

import dm_env
from dm_env import specs
from gdm_robotics.interfaces import policy as gdmr_policy
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np
import tree
from typing_extensions import override

from safari_sdk.model import action_chunk_resampling
from safari_sdk.model import additional_observations_provider
from safari_sdk.model import constants
from safari_sdk.model import get_string_value_from_observation
from safari_sdk.model import model_interface as model_interface_lib
from safari_sdk.model import remote_model_interface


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


class GeminiRoboticsPolicy(gdmr_policy.Policy[np.ndarray]):
  """Policy which uses the Gemini Robotics API."""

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
      num_retries: int = 1,
      action_conditioning_chunk_length: int | None = None,
      action_conditioning_resample_factor: float | None = None,
      hold_last_conditioning_action: bool = False,
      request_timeout: int | None = None,
      verify_endpoint_equivalence: bool = True,
      model_interface: model_interface_lib.ModelInterface | None = None,
      genai_base_url: str | None = None,
      reset_policy_on_task_instruction_change: bool = False,
      idle_rewarm_threshold_s: float | None = None,
  ):
    """Initializes the evaluation policy.

    Note: this is policy has an implicit state which is not returned by the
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
      inference_mode: Whether to use an async or sync implementation of the
        policy.
      additional_observations_providers: A sequence of providers for additional
        observations.
      robotics_api_connection: Connection type for the Robotics API.
      image_compression_jpeg_quality: The JPEG quality for encoding images.
      num_retries: The number of retries for inference calls to the server when
        the connection is CLOUD.
      action_conditioning_chunk_length: Controls the length of the action chunk
        that is used to condition the model from the available action chunk when
        the inference mode is ASYNCHRONOUS. If None, the model will receive all
        remaining actions not consumed so far from the available action chunk.
      action_conditioning_resample_factor: A resampling factor applied to the
        action chunk to be used to condition the next model query. When set and
        > 1, performs a linear interpolation between the actions in the
        conditioning chunk to resample them in accordance with the factor
        specified. (for example, a factor of 2 will effectively select every
        other action from the conditioning chunk). If None or 1.0, no resampling
        is performed. Currently only supported in ASYNCHRONOUS mode and must be
        >= 1.
      hold_last_conditioning_action: If True, when the policy has executed the
        conditioning length of the previous action, it will stay constant until
        the new action chunk is available, instead of executing the rest of the
        previous action chunk.
      request_timeout: Timeout in seconds for remote model inference requests.
        If None, the default timeout is used.
      verify_endpoint_equivalence: With several endpoints in `serve_id`, whether
        to check on connection that the endpoints serve the same model: every
        endpoint that reports a `serving_config` or `checkpoint_path` in its
        server info must report the same one, see `RemoteModelInterface`. Only
        used when `model_interface` is None; a provided `model_interface` keeps
        its own setting.
      model_interface: Internal use only.
      genai_base_url: Optional base URL override for `CLOUD_GENAI`.
      reset_policy_on_task_instruction_change: If True, resets the policy state
        if the instruction detected from the task instruction key in the
        observation changes between consecutive steps. Default is False.
      idle_rewarm_threshold_s: If set, `initial_state` re-warms the policy
        (drops pooled connections and sends a dummy inference) when no model
        query happened for at least this many seconds. This avoids a stall on
        the first inference of an episode caused by a stale keep-alive
        connection. If None (default), no re-warm is performed.
    """
    if model_interface is None:
      remote_kwargs: dict[str, Any] = {
          'serve_id': serve_id,
          'robotics_api_connection': robotics_api_connection,
          'task_instruction_key': task_instruction_key,
          'proprioceptive_observation_keys': proprioceptive_observation_keys,
          'image_observation_keys': image_observation_keys,
          'image_compression_jpeg_quality': image_compression_jpeg_quality,
          'num_of_retries': num_retries,
          'additional_observations_providers': (
              additional_observations_providers
          ),
          'request_timeout': request_timeout,
          'verify_endpoint_equivalence': verify_endpoint_equivalence,
      }
      if genai_base_url is not None:
        remote_kwargs['genai_base_url'] = genai_base_url
      model_interface = remote_model_interface.RemoteModelInterface(
          **remote_kwargs
      )
    self._model = model_interface

    # These are used only to validate the timestep spec in step_spec.
    self._string_observations_keys = [task_instruction_key]
    self._task_instruction_key = task_instruction_key
    self._image_observation_keys = list(image_observation_keys)
    self._proprioceptive_observation_keys = list(
        proprioceptive_observation_keys
    )
    self._additional_observations_providers = list(
        additional_observations_providers
    )

    self._min_replan_interval = min_replan_interval
    self._action_conditioning_chunk_length = action_conditioning_chunk_length
    self._action_conditioning_resample_factor = (
        action_conditioning_resample_factor or 1.0
    )
    if self._action_conditioning_resample_factor < 1.0:
      raise ValueError(
          'Only action conditioning resample factor >= 1.0 is supported.'
      )

    self._hold_last_conditioning_action = hold_last_conditioning_action

    self._replan_start_action_index = 0

    self._dummy_state = np.zeros((), dtype=np.float32)

    self._model_output = np.array([])
    self._current_action_index = 0
    self._action_spec: gdmr_types.UnboundedArraySpec | None = None
    self._timestep_spec: gdmr_types.TimeStepSpec | None = None

    # Threading setup
    self._inference_mode = inference_mode
    if inference_mode == constants.InferenceMode.ASYNCHRONOUS:
      self._executor = futures.ThreadPoolExecutor(max_workers=1)
      self._future: futures.Future[np.ndarray] | None = None
      self._model_output_lock = threading.Lock()
      self._actions_executed_during_inference = 0

    self._last_query_stats_dict = self._get_empty_query_stats_dict()
    self._last_extra = self._get_empty_extra_dict()
    self._initialize_episode_statistics()

    # Determines if the policy state should be reset when the task
    # instruction changes and keep track of the previous task instruction.
    self._reset_policy_on_task_instruction_change = (
        reset_policy_on_task_instruction_change or False
    )
    self._previous_task_instruction: str | None = None

    # Warm-up / readiness tracking.
    if idle_rewarm_threshold_s is not None and idle_rewarm_threshold_s < 0:
      raise ValueError('idle_rewarm_threshold_s must be >= 0 or None.')
    self._idle_rewarm_threshold_s = idle_rewarm_threshold_s
    # Monotonic time of the last completed model query.
    self._last_query_end_time: float | None = None
    self._last_warmup_ok: bool | None = None
    self._last_warmup_latency_ms: float | None = None
    self._last_warmup_error: str | None = None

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

    query_in_flight = False
    if self._inference_mode == constants.InferenceMode.ASYNCHRONOUS:
      # Cancel any pending futures on reset
      if self._future and self._future.running():
        self._future.cancel()
      query_in_flight = self._future is not None and not self._future.done()
      self._future = None

    # Never touch the connection while a request may still be using it.
    if not query_in_flight and self._should_rewarm():
      self.warmup()

    self._model_output = np.array([])
    self._current_action_index = 0
    self._replan_start_action_index = 0
    self._previous_task_instruction = None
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

    # Reset the policy state if the task instruction has changed between
    # consecutive steps.
    if self._reset_policy_on_task_instruction_change:
      self._reset_policy_if_task_instruction_has_changed(timestep.observation)

    should_replan = self._should_replan()
    new_observation = dict(timestep.observation)
    for provider in self._additional_observations_providers:
      additional_obs = provider.get_additional_observations(
          timestep, should_replan
      )
      new_observation.update(additional_obs)
    timestep = timestep._replace(observation=new_observation)

    if 'thinking' in timestep.observation:
      logging.info('thinking: %s', str(timestep.observation['thinking']))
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
        'inference_total_ms': specs.Array(shape=(), dtype=np.float32),
        'remote_inference_ms': specs.Array(shape=(), dtype=np.float32),
        'client_wire_transit_ms': specs.Array(shape=(), dtype=np.float32),
        'client_processing_ms': specs.Array(shape=(), dtype=np.float32),
        'client_image_encode_ms': specs.Array(shape=(), dtype=np.float32),
        'server_ping_ms': specs.Array(shape=(), dtype=np.float32),
        'network_overhead_ms': specs.Array(shape=(), dtype=np.float32),
        'inference_sent': specs.Array(shape=(), dtype=np.uint8),
        'actions_left': specs.Array(shape=(), dtype=np.int32),
        'action_chunk': specs.Array(
            shape=self._actions_buffer.shape,
            dtype=self._actions_buffer.dtype,
        ),
    }

    return (  # pyrefly: ignore[bad-return]
        self._action_spec,
        extra_spec,
    ), specs.Array(shape=(), dtype=np.float32)

  def _build_warmup_observation(self) -> dict[str, Any]:
    """Returns a dummy observation matching the timestep spec."""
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
    return empty_observation

  def _should_rewarm(self) -> bool:
    """Returns whether the policy has been idle long enough to re-warm."""
    if self._idle_rewarm_threshold_s is None:
      return False
    if self._timestep_spec is None or self._action_spec is None:
      return False
    idle_s = self.seconds_since_last_query
    return idle_s is None or idle_s >= self._idle_rewarm_threshold_s

  def warmup(self, refresh_connection: bool = True) -> bool:
    """Re-warms the policy with a dummy inference.

    Optionally drops pooled connections first (if the model interface supports
    it) so the dummy inference opens a fresh connection instead of reusing a
    potentially stale keep-alive socket. Failures are logged and recorded but
    not raised, so a transient failure does not abort the episode.

    Must not be called while a model query is in flight.

    Args:
      refresh_connection: Whether to drop pooled connections before the dummy
        inference.

    Returns:
      True if the dummy inference succeeded.
    """
    idle_s = self.seconds_since_last_query
    start = time.perf_counter()
    try:
      if refresh_connection:
        refresh_fn = getattr(self._model, 'refresh_connection', None)
        if callable(refresh_fn):
          refresh_fn()
      self._query_model(self._build_warmup_observation())
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._last_warmup_ok = False
      self._last_warmup_error = f'{type(e).__name__}: {e}'
      self._last_warmup_latency_ms = (time.perf_counter() - start) * 1000.0
      logging.warning(
          'Policy warm-up failed after %.1fms (idle=%s): %s',
          self._last_warmup_latency_ms,
          'n/a' if idle_s is None else f'{idle_s:.1f}s',
          self._last_warmup_error,
      )
      return False
    self._last_warmup_ok = True
    self._last_warmup_error = None
    self._last_warmup_latency_ms = (time.perf_counter() - start) * 1000.0
    logging.info(
        'Policy warm-up OK in %.1fms (idle=%s).',
        self._last_warmup_latency_ms,
        'n/a' if idle_s is None else f'{idle_s:.1f}s',
    )
    return True

  @property
  def seconds_since_last_query(self) -> float | None:
    """Seconds since the last completed model query, or None if never."""
    if self._last_query_end_time is None:
      return None
    return time.monotonic() - self._last_query_end_time

  @property
  def readiness(self) -> dict[str, Any]:
    """Returns warm-up / readiness information for monitoring."""
    return {
        'last_warmup_ok': self._last_warmup_ok,
        'last_warmup_latency_ms': self._last_warmup_latency_ms,
        'last_warmup_error': self._last_warmup_error,
        'seconds_since_last_query': self.seconds_since_last_query,
        'idle_rewarm_threshold_s': self._idle_rewarm_threshold_s,
    }

  def _setup(self):
    """Initializes the policy."""
    if self._timestep_spec is None:
      raise ValueError('timestep_spec is None. Call step_spec first.')

    self._actions_buffer = self._query_model(self._build_warmup_observation())

    # We support only sequence of actions, that is a 2D array with (num_actions,
    # action_dim) shape.
    if self._actions_buffer.ndim != 2:
      raise ValueError(
          'Action returned by the model must be a 2D array, got'
          f' {self._actions_buffer.shape}.'
      )
    # First axis is the number of actions.
    num_of_actions_per_request = self._actions_buffer.shape[0]
    # Verify that num_of_actions_per_request is at least
    # min_replan_interval + action_conditioning_chunk_length (accounting for
    # action_conditioning_resample_factor). Otherwise, the effective length of
    # the action_conditioning chunk used to query the model would end up being
    # less than the desired action_conditioning_chunk_length in ASYNCHRONOUS
    # mode.
    if (
        self._inference_mode == constants.InferenceMode.ASYNCHRONOUS
        and self._action_conditioning_chunk_length is not None
    ):
      required_buffer_size = (
          action_chunk_resampling.resampled_to_min_source_length(
              resampled_length=self._action_conditioning_chunk_length,
              resample_factor=self._action_conditioning_resample_factor,
          )
          + self._min_replan_interval
      )
      if num_of_actions_per_request < required_buffer_size:
        raise ValueError(
            'Number of actions per request must be at least the sum of the'
            ' action conditioning chunk length (after resampling if needed)'
            ' and the minimum replan interval. Got'
            f' {num_of_actions_per_request} actions per request, but'
            f' require at least {required_buffer_size} actions.'
            ' (Action conditioning chunk length:'
            f' {self._action_conditioning_chunk_length},'
            f' min replan interval: {self._min_replan_interval})'
        )

    self._action_spec = gdmr_types.UnboundedArraySpec(
        shape=self._actions_buffer.shape[1:],
        dtype=self._actions_buffer.dtype,
    )

  def _should_replan(self) -> bool:
    """Returns whether the policy should replan."""
    assert self._action_spec is not None
    # Handle the case where the model is empty. This is after initial_state is
    # called.
    if self._model_output.size == 0:
      return True
    actions_left = self._model_output.shape[0] - self._current_action_index
    if self._current_action_index >= self._min_replan_interval:
      return True
    if actions_left <= 0:
      return True
    return False

  def _step_sync(self, timestep: dm_env.TimeStep) -> np.ndarray:
    """Computes an action from observations."""
    observation = timestep.observation
    extra = self._get_empty_query_stats_dict()
    inference_sent = False
    if self._should_replan():
      self._model_output = self._query_model(observation)
      self._current_action_index = 0
      extra = dict(self._last_query_stats_dict)
      inference_sent = True
      assert self._model_output.shape[0] > 0

    action = self._model_output[self._current_action_index, :]
    self._current_action_index += 1

    extra['inference_sent'] = np.array(inference_sent, dtype=np.uint8)
    extra['actions_left'] = np.array(
        self._model_output.shape[0] - self._current_action_index, dtype=np.int32
    )
    extra['action_chunk'] = self._model_output.copy()

    self._last_extra = extra
    return action

  def _wait_for_pending_future(
      self, *, is_initial_step: bool
  ) -> dict[str, np.ndarray]:
    """Blocks until `self._future` completes and updates the action buffer."""
    with self._model_output_lock:
      future = self._future
    if future is None:
      raise ValueError('No actions left and no future to generate them.')
    result_from_blocking_wait = future.result()
    with self._model_output_lock:
      extra = dict(self._last_query_stats_dict)
      self._model_output = result_from_blocking_wait
      self._current_action_index = self._actions_executed_during_inference
      self._future = None
    if not is_initial_step:
      self._episode_statistics.action_stall_count += 1
    return extra

  def _step_async(self, timestep: dm_env.TimeStep) -> np.ndarray:
    """Computes an action from the given observation.

    Method:
    1. If a pending Gemini query has completed, update the action buffer.
    2. If no actions remain in the buffer while a query is already in flight,
       block until that query completes and update the action buffer before
       evaluating whether to replan.
    3. If no Gemini query is pending and replanning is needed (including the
       initial empty-buffer step), trigger a new query.
    4. If no actions remain in the buffer (e.g. on the initial query), block
       until the newly triggered query completes.
    5. Consume the next action from the buffer, advance the index, and return
       it.

    Args:
      timestep: An instance of environment `TimeStep`.

    Returns:
      The next action to take.

    Raises:
      ValueError: If no actions are available and no future to generate them is
        present.
    """
    observation = timestep.observation
    is_initial_step = timestep.step_type == dm_env.StepType.FIRST
    extra = self._get_empty_query_stats_dict()
    inference_sent = False

    with self._model_output_lock:
      # If new model output is available, update the buffer.
      if self._future and self._future.done():
        self._model_output = self._future.result()
        # Update the index of the first action keeping in account the actions
        # that were executed while the future was running.
        self._current_action_index = self._actions_executed_during_inference
        extra = dict(self._last_query_stats_dict)
        self._future = None

      actions_left = self._model_output.shape[0] - self._current_action_index
      wait_for_in_flight_future = (
          actions_left <= 0 and self._future is not None
      )

    # If the previous buffer is exhausted while an overlapped query is still in
    # flight, await that query before checking _should_replan() so any immediate
    # replan conditions on all unconsumed actions before consuming the current
    # step's action.
    if wait_for_in_flight_future:
      extra = self._wait_for_pending_future(is_initial_step=is_initial_step)

    with self._model_output_lock:
      actions_left = self._model_output.shape[0] - self._current_action_index

      # If replanning is needed and no query is in flight, trigger a replan.
      if self._should_replan() and self._future is None:
        model_input_for_async = self._prepare_model_input_for_async(observation)
        self._future = self._executor.submit(
            self._query_model,
            model_input_for_async,
        )
        self._actions_executed_during_inference = 0
        self._replan_start_action_index = self._current_action_index
        inference_sent = True

    # If no actions left (e.g. initial query or synchronous exhaustion), block
    # until the future is done.
    if actions_left <= 0:
      extra = self._wait_for_pending_future(is_initial_step=is_initial_step)

    # Consume the action.
    action_conditioning_chunk_length = self._action_conditioning_chunk_length
    with self._model_output_lock:
      if (
          self._hold_last_conditioning_action
          and self._future is not None
          and action_conditioning_chunk_length is not None
          and self._actions_executed_during_inference
          >= action_conditioning_chunk_length
      ):
        constant_index = (
            self._replan_start_action_index
            + action_conditioning_chunk_length
            - 1
        )
        constant_index = min(constant_index, self._model_output.shape[0] - 1)
        action = self._model_output[constant_index]
      else:
        action = self._model_output[self._current_action_index]
        self._current_action_index += 1
        self._actions_executed_during_inference += 1
      actions_left = self._model_output.shape[0] - self._current_action_index

    extra['inference_sent'] = np.array(inference_sent, dtype=np.uint8)
    extra['actions_left'] = np.array(actions_left, dtype=np.int32)
    extra['action_chunk'] = self._model_output.copy()

    self._last_extra = extra
    return action

  def _prepare_model_input_for_async(
      self,
      model_input: dict[str, np.ndarray],
  ) -> dict[str, np.ndarray]:
    """Prepares the model input for async model inference.

    Creates a deep copy of the model input and adds necessary changes to account
    for async inference.

    Args:
      model_input: The current model input dictionary.

    Returns:
      A deep copy of the model input, with changes for async inference.
    """
    model_input_copy = dict(model_input)
    # If needed, resample the conditioning chunk by the resampling factor before
    # trimming it to the desired action conditioning chunk length.
    remaining_actions = self._model_output[self._current_action_index :]
    if remaining_actions.size > 0:
      if self._action_conditioning_resample_factor > 1:
        remaining_actions = action_chunk_resampling.apply_linear_resampling(
            action_chunk=remaining_actions,
            resample_factor=self._action_conditioning_resample_factor,
        )
      conditioning_chunk = remaining_actions[
          : self._action_conditioning_chunk_length
      ]
      model_input_copy[constants.CONDITIONING_ENCODED_OBS_KEY] = (
          conditioning_chunk.tolist()
      )
    return model_input_copy

  def _query_model(
      self,
      observation: dict[str, np.ndarray],
  ) -> np.ndarray:
    """Queries the model with the given observation and task instruction."""
    query_start = time.perf_counter()
    actions = self._model.query_model(observation)
    query_duration_ms = (time.perf_counter() - query_start) * 1000.0
    self._last_query_end_time = time.monotonic()
    self._last_query_stats_dict = self._get_query_statistics(query_duration_ms)
    return actions

  def _get_query_statistics(
      self, query_duration_ms: float
  ) -> dict[str, np.ndarray]:
    """Returns the query statistics from the model."""
    remote_time = getattr(self._model, 'last_remote_inference_time_ms', None)
    network_time = getattr(self._model, 'last_network_overhead_ms', None)
    wire_transit_time = getattr(self._model, 'last_wire_transit_ms', None)
    client_processing_time = getattr(
        self._model, 'last_client_processing_ms', None
    )
    image_encode_time = getattr(
        self._model, 'last_client_image_encode_ms', None
    )
    server_ping_time = getattr(self._model, 'server_ping_ms', None)

    valid_remote = isinstance(remote_time, (int, float))
    valid_wire = isinstance(wire_transit_time, (int, float))
    valid_client_proc = isinstance(client_processing_time, (int, float))
    valid_ping = isinstance(server_ping_time, (int, float))

    logging.info(
        'Inference: total=%.1fms, remote=%.1fms, wire=%.1fms, ping=%.1fms,'
        ' client_proc=%.1fms (img_encode=%s)',
        query_duration_ms,
        remote_time if valid_remote else -1.0,
        wire_transit_time if valid_wire else -1.0,
        server_ping_time if valid_ping else -1.0,
        client_processing_time if valid_client_proc else -1.0,
        (
            f'{image_encode_time:.1f}ms'
            if isinstance(image_encode_time, (int, float))
            else 'N/A'
        ),
    )

    def _to_arr(val: Any) -> np.ndarray:
      if isinstance(val, (int, float)):
        return np.array(val, dtype=np.float32)
      return np.array(-1.0, dtype=np.float32)

    extra = {
        # Total time from query start to query return on the robot client.
        'inference_total_ms': np.array(query_duration_ms, dtype=np.float32),
        # Remote model execution duration inside the cloud backend.
        'remote_inference_ms': _to_arr(remote_time),
        # Pure physical wire transit RTT excluding server compute.
        'client_wire_transit_ms': _to_arr(wire_transit_time),
        # Client workstation CPU processing time (image encode, prep, parsing).
        'client_processing_ms': _to_arr(client_processing_time),
        # Client CPU time spent JPEG compressing camera observation images.
        'client_image_encode_ms': _to_arr(image_encode_time),
        # Baseline ping round-trip time to server measured at start.
        'server_ping_ms': _to_arr(server_ping_time),
        # Legacy aggregate non-server overhead (total - remote).
        'network_overhead_ms': _to_arr(network_time),
    }

    return extra

  def _get_empty_query_stats_dict(self) -> dict[str, np.ndarray]:
    """Returns a dictionary with sentinel inference latency metrics."""
    sentinel = np.array(-1.0, dtype=np.float32)
    extra = {
        'inference_total_ms': sentinel,
        'remote_inference_ms': sentinel,
        'client_wire_transit_ms': sentinel,
        'client_processing_ms': sentinel,
        'client_image_encode_ms': sentinel,
        'server_ping_ms': sentinel,
        'network_overhead_ms': sentinel,
    }
    return extra

  def _get_empty_extra_dict(self) -> dict[str, np.ndarray]:
    """Returns a dictionary with sentinel extra output metrics."""
    extra = self._get_empty_query_stats_dict()
    extra['inference_sent'] = np.array(0, dtype=np.uint8)
    extra['actions_left'] = np.array(0, dtype=np.int32)
    return extra

  def _reset_policy_if_task_instruction_has_changed(
      self,
      observation: dict[str, np.ndarray],
  ) -> None:
    """Resets the policy state if the task instruction has changed."""
    # Early return if the policy should not be reset on task instruction change
    # or if the task instruction is not in the observation.
    if not self._reset_policy_on_task_instruction_change:
      return
    if self._task_instruction_key not in observation:
      return
    # Retrieve the task instruction from the observation and explicitly convert
    # to string for comparison with previous task instruction.
    task_instruction_obs = observation[self._task_instruction_key]
    task_instruction_str = (
        get_string_value_from_observation.get_string_value_from_observation(
            task_instruction_obs,
            self._task_instruction_key,
        )
    )
    # If the task instruction has changed, reset the policy state.
    if (
        self._previous_task_instruction is not None
        and task_instruction_str != self._previous_task_instruction
    ):
      logging.info(
          'Task instruction changed from %s to %s, resetting policy state.',
          self._previous_task_instruction,
          task_instruction_str,
      )
      self.initial_state()
    # Update the previous task instruction to the current task instruction for
    # the next reset check.
    self._previous_task_instruction = task_instruction_str

  @property
  def episode_statistics(self) -> EpisodeStatistics:
    return copy.deepcopy(self._episode_statistics)

  def close(self) -> None:
    """Closes the policy resources and underlying model interface."""
    if self._inference_mode == constants.InferenceMode.ASYNCHRONOUS:
      if self._future and self._future.running():
        self._future.cancel()
      self._future = None
      self._executor.shutdown(wait=False)
    close_fn = getattr(self._model, 'close', None)
    if callable(close_fn):
      close_fn()
