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

"""Logger for Episodic data."""

import collections
from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
import time
from typing import Any
import uuid

from absl import logging
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import episodic_logger
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np
import tree

from google.protobuf import struct_pb2
from safari_sdk.logging.cc.python import log_writer
from safari_sdk.logging.python import constants
from safari_sdk.logging.python import session_manager as session_manager_lib
from safari_sdk.logging.python import session_metadata as session_metadata_lib
from safari_sdk.protos import label_pb2


_SUPPORTED_NUMERIC_DTYPES = (
    np.uint8,
    np.uint16,
    np.uint32,
    np.int32,
    np.int64,
    np.float32,
    np.float64,
)


def _is_valid_policy_extra_value(value: Any) -> bool:
  """Returns whether a policy_extra value can be serialized by LogWriter."""
  arr = np.asarray(value)
  if arr.dtype in _SUPPORTED_NUMERIC_DTYPES:
    return True
  # Besides numeric arrays, C++ LogWriter only supports scalar (0-D) strings or
  # bytes. String values may use np.str_, np.bytes_, or np.object_ (which
  # dm_env.specs.StringArray uses). Because np.asarray() also wraps arbitrary
  # Python objects (e.g. dicts) into a 0-D np.object_ array, we must verify both
  # that the array is 0-D and that its unwrapped item is actually str or bytes.
  if (
      np.issubdtype(arr.dtype, np.str_)
      or np.issubdtype(arr.dtype, np.bytes_)
      or np.issubdtype(arr.dtype, np.object_)
  ):
    return arr.ndim == 0 and isinstance(arr.item(), (str, bytes))
  return False


@dataclasses.dataclass(frozen=True)
class EpisodeTimeRange:
  """The start and end time of an episode in nanoseconds."""

  start_time_ns: int
  end_time_ns: int


@dataclasses.dataclass(frozen=True)
class EpisodicLoggerConfig:
  """Configuration for EpisodicLogger.

  Attributes:
    agent_id: The ID of the agent.
    task_id: The ID of the task.
    output_directory: The output directory. Note that episodes will be written
      to a subdirectory of this directory. The directory structure will be
      YYYY/MM/DD.
    image_observation_keys: A container of camera names in observation, used to
      encode images as jpeg (without th the /observation prefix).
    proprioceptive_observation_keys: A container of keys for the proprioceptive
      data in the observations.
    timestep_spec: The timestep spec.
    action_spec: The action spec.
    policy_extra_spec: The policy extra spec.
    metadata_config: The configuration for the session metadata.
    extra_stream_topics: A sequence of extra topic names (like raw byte topics)
      that you want to register in the session proto's `streams` list as
      optional side-channels for SSOT linkage.
    validate_data_with_spec: Whether to validate the data with the spec.
    timestamp_key: The observation key that maps to the timestamps of each step
      in an episode. This is used to set the publish time of each MCAP message.
      This is optional, if not provided, the logger will generate timestamps
      using time.time_ns().
    batch_size: The number of steps to batch before writing to disk. If None, no
      batching will be done and the entire episode will stored in memory and
      written to disk in a single batch.
    num_workers: The number of workers to use for writing to disk. If None, the
      default number of workers will be used.
    file_shard_size_limit_bytes: Optional file shard size limit in bytes. If
      None, defaults to constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES (1 GiB),
      or to single_file_episode_max_bytes when single_file_episode_feature_group
      is a static string. Cannot be set together with
      single_file_episode_feature_group.
    setup_configs: The setup configs to be added to the session.
    single_file_episode_feature_group: Optional feature group name, or a
      callable evaluated once per episode in reset() returning the episode's
      feature group name (single-file episode mode) or None (standard sharded
      episode mode). When active for an episode, that episode targets a single
      MCAP file capped at single_file_episode_max_bytes, flush() drains pending
      writes without closing open file handles, and the finalized session
      carries the feature group label (or single_file_episode_overflow=True if
      the episode exceeded single_file_episode_max_bytes and spanned multiple
      shards).
    single_file_episode_output_directory: Optional output directory used for
      single-file episodes (for example, when an uploader watches a dedicated
      directory for single-file episodes while standard episodes go to
      output_directory). Defaults to output_directory.
    single_file_episode_max_bytes: Maximum uncompressed payload bytes for a
      single-file episode before shard rollover (default 5 GiB).
  """

  agent_id: str
  task_id: str
  output_directory: str
  image_observation_keys: Sequence[str]
  proprioceptive_observation_keys: Sequence[str]
  timestep_spec: gdmr_types.TimeStepSpec
  action_spec: gdmr_types.ActionSpec  # pyrefly: ignore[invalid-type-var]
  policy_extra_spec: gdmr_types.ExtraOutputSpec  # pyrefly: ignore[invalid-type-var]
  metadata_config: session_metadata_lib.SessionMetadataConfig = (
      dataclasses.field(
          default_factory=session_metadata_lib.SessionMetadataConfig
      )
  )
  extra_stream_topics: Sequence[str] = ()
  validate_data_with_spec: bool = True
  timestamp_key: str | None = None
  batch_size: int | None = None
  num_workers: int | None = None
  file_shard_size_limit_bytes: int | None = None
  setup_configs: Mapping[str, struct_pb2.Value] | None = None
  single_file_episode_feature_group: str | Callable[[], str | None] | None = (
      None
  )
  single_file_episode_output_directory: str | None = None
  single_file_episode_max_bytes: int = (
      constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES
  )

  def __post_init__(self):
    for field_name in (
        "agent_id",
        "task_id",
        "single_file_episode_feature_group",
        "single_file_episode_output_directory",
    ):
      value = getattr(self, field_name)
      if not isinstance(value, str):
        continue
      stripped = value.strip()
      if stripped != value:
        logging.warning(
            "%s %r has leading/trailing whitespace; stripping to %r.",
            field_name,
            value,
            stripped,
        )
        object.__setattr__(self, field_name, stripped)


class EpisodicLogger(episodic_logger.EpisodicLogger):
  """Episodic Logger implementation, accumulating data in memory."""

  @classmethod
  def create(
      cls,
      config: EpisodicLoggerConfig,
  ) -> "EpisodicLogger":
    """Creates a EpisodicLogger with its dependencies.

    Args:
      config: The configuration for the episodic logger.

    Returns:
        A EpisodicLogger instance.
    """
    if not config.task_id:
      raise ValueError("task_id must be provided as a non-empty string.")

    if not config.agent_id:
      raise ValueError("agent_id must be provided as a non-empty string.")

    if (
        config.batch_size is not None
        and config.batch_size < constants.MIN_BATCH_SIZE
    ):
      raise ValueError(
          f"Batch size must be at least {constants.MIN_BATCH_SIZE}. If you want"
          " to disable batching, please set batch_size to None."
      )

    if (
        config.single_file_episode_output_directory is not None
        and not config.single_file_episode_output_directory
    ):
      raise ValueError(
          "single_file_episode_output_directory must be a non-empty string"
          " when set."
      )

    if config.single_file_episode_feature_group is not None:
      if isinstance(config.single_file_episode_feature_group, str):
        if not config.single_file_episode_feature_group:
          raise ValueError(
              "single_file_episode_feature_group must be a non-empty string"
              " when set."
          )
      elif not callable(config.single_file_episode_feature_group):
        raise TypeError(
            "single_file_episode_feature_group must be a str, callable, or"
            " None."
        )
      if config.file_shard_size_limit_bytes is not None:
        raise ValueError(
            "file_shard_size_limit_bytes cannot be set when"
            " single_file_episode_feature_group is set; use"
            " single_file_episode_max_bytes instead."
        )
      if config.single_file_episode_max_bytes <= 0:
        raise ValueError("single_file_episode_max_bytes must be positive.")
    topics = {
        constants.ACTION_TOPIC_NAME,
        constants.TIMESTEP_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    }
    if config.extra_stream_topics:
      topics.update(config.extra_stream_topics)
    # Timestep and action are required to pass the SSOT consistency check.
    required_topics = {
        constants.ACTION_TOPIC_NAME,
        constants.TIMESTEP_TOPIC_NAME,
    }

    if config.validate_data_with_spec:
      # Validate the specs are of the correct type before we pass to the session
      # manager and the logger.
      _validate_metadata(
          config.image_observation_keys,
          config.proprioceptive_observation_keys,
          config.timestep_spec,
          config.action_spec,
      )

    session_manager = session_manager_lib.SessionManager(
        topics=topics,
        required_topics=required_topics,
        policy_environment_metadata_params=session_metadata_lib.PolicyEnvironmentMetadataParams(
            jpeg_compression_keys=config.image_observation_keys,
            observation_spec=config.timestep_spec.observation,  # pyrefly: ignore[bad-argument-type]
            reward_spec=config.timestep_spec.reward,  # pyrefly: ignore[bad-argument-type]
            discount_spec=config.timestep_spec.discount,  # pyrefly: ignore[bad-argument-type]
            action_spec=config.action_spec,  # pyrefly: ignore[bad-argument-type]
            policy_extra_spec=config.policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            policy_type=config.metadata_config.policy_type,
            control_timestep=config.metadata_config.control_timestep_seconds,
            embodiment_version=config.metadata_config.embodiment_version,
        ),
        session_metadata_config=config.metadata_config,
    )

    primary_output_dir = (
        config.single_file_episode_output_directory or config.output_directory
        if isinstance(config.single_file_episode_feature_group, str)
        else config.output_directory
    )
    if config.file_shard_size_limit_bytes is not None:
      file_shard_size_limit_bytes = config.file_shard_size_limit_bytes
    elif isinstance(config.single_file_episode_feature_group, str):
      file_shard_size_limit_bytes = config.single_file_episode_max_bytes
    else:
      file_shard_size_limit_bytes = (
          constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES
      )
    thread_pool_log_writer_config = _build_writer_config(
        config=config,
        output_dir=primary_output_dir,
        file_shard_size_limit_bytes=file_shard_size_limit_bytes,
    )

    writer = log_writer.create_log_writer(config=thread_pool_log_writer_config)
    if writer is None:
      raise ValueError("Failed to create log writer.")

    return cls(
        config=config,
        session_manager=session_manager,
        writer=writer,
    )

  def __init__(
      self,
      config: EpisodicLoggerConfig,
      session_manager: session_manager_lib.SessionManager,
      writer: log_writer.LogWriter,
  ):
    """Initializes the episodic logger.

    Args:
      config: The configuration for the episodic logger.
      session_manager: The session manager for managing session metadata.
      writer: The log writer.
    """
    self._config = config
    self._writer = writer
    self._single_file_writer: log_writer.LogWriter | None = None
    self._active_writer: log_writer.LogWriter = writer
    self._active_single_file_feature_group: str | None = (
        config.single_file_episode_feature_group
        if isinstance(config.single_file_episode_feature_group, str)
        else None
    )
    self._batch_size = config.batch_size

    if self._batch_size is not None:
      logging.info(
          "Batching logging is enabled with batch size: %s steps.",
          self._batch_size,
      )
    else:
      logging.info("Batching logging is disabled.")

    self._current_batch_size = 0
    self._batch_number = 0
    self._current_episode_step = 0

    self._timestep_batch = collections.defaultdict(list)
    self._action_batch = collections.defaultdict(list)
    self._policy_extra_batch = collections.defaultdict(list)
    # Will be filled in the first call to _add_policy_extra_to_batch to ensure
    # that all policy_extra keys are consistent across all steps in an episode.
    self._policy_extra_keys: set[str] | None = None

    self._session_manager = session_manager

    self._output_directory = config.output_directory

    self._timestep_publish_time_ns: list[int] = []
    self._action_publish_time_ns: list[int] = []
    self._last_timestep_publish_time_ns = 0

    self._episode_start_time_ns: int | None = None
    self._episode_end_time_ns: int | None = None

    self._task_id = config.task_id
    self._image_observation_keys = config.image_observation_keys
    self._proprioceptive_observation_keys = (
        config.proprioceptive_observation_keys
    )

    self._timestep_spec = config.timestep_spec
    self._action_spec = config.action_spec
    self._policy_extra_spec = config.policy_extra_spec
    self._validate_data_with_spec = config.validate_data_with_spec
    self._timestamp_key = config.timestamp_key

    self._episode_uuid: str = ""

    # Whether the logger is currently recording data.
    # We mark as True when reset is called and False after writing an episode
    # has been completed.
    self._is_recording = False
    # Whether the logger has been stopped. This is set to True when stop is
    # called.
    self._stopped = False

    self._setup_configs = config.setup_configs

  def __del__(self):
    """Stops the logger and writes any remaining data."""
    self.stop()

  def stop(self) -> None:
    """Stops the logger and writes any remaining data."""
    self._writer.stop()
    if self._single_file_writer is not None:
      self._single_file_writer.stop()
    self._is_recording = False
    self._stopped = True

  def flush(self) -> None:
    """Flushes the logger and writes any remaining data."""
    if isinstance(self._config.single_file_episode_feature_group, str):
      self._writer.flush()
      return
    if self._single_file_writer is not None:
      self._single_file_writer.flush()
    self._writer.stop()
    self._writer.start()

  def _get_or_create_single_file_writer(self) -> log_writer.LogWriter:
    """Lazily creates and returns the writer used for single-file episodes."""
    if self._single_file_writer is None:
      output_dir = (
          self._config.single_file_episode_output_directory
          or self._config.output_directory
      )
      writer_config = _build_writer_config(
          config=self._config,
          output_dir=output_dir,
          file_shard_size_limit_bytes=self._config.single_file_episode_max_bytes,
      )
      writer = log_writer.create_log_writer(config=writer_config)
      if writer is None:
        raise ValueError("Failed to create single-file episode log writer.")
      self._single_file_writer = writer
    return self._single_file_writer

  def _resolve_episode_feature_group(self) -> str | None:
    """Returns the single-file feature group for the current episode, or None."""
    configured = self._config.single_file_episode_feature_group
    if configured is None:
      return None
    if isinstance(configured, str):
      return configured
    try:
      resolved = configured()
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "single_file_episode_feature_group callable raised an exception;"
          " falling back to standard episode logging.",
          exc_info=True,
      )
      return None
    if resolved is None:
      return None
    if not isinstance(resolved, str):
      logging.warning(
          "single_file_episode_feature_group callable returned non-str %r;"
          " falling back to standard episode logging.",
          type(resolved),
      )
      return None
    stripped = resolved.strip()
    if not stripped:
      logging.warning(
          "single_file_episode_feature_group callable returned an empty"
          " string; falling back to standard episode logging."
      )
      return None
    return stripped

  def _get_timestamp_ns_from_timestep(self, timestep: dm_env.TimeStep) -> int:
    """Returns the timestamp from the TimeStep in nanoseconds."""
    timestamp = timestep.observation[self._timestamp_key]
    if isinstance(timestamp, int):
      return timestamp
    elif isinstance(timestamp, np.ndarray):
      if not np.issubdtype(timestamp.dtype, np.integer):
        msg = (
            "Timestamp array must be an integer type, but got "
            f"{timestamp.dtype}."
        )
      elif timestamp.size != 1:
        msg = f"Timestamp array must have size 1, but got {timestamp.size}."
      else:
        return int(timestamp.item())
    else:
      msg = f"Unsupported timestamp type: {type(timestamp)}."

    raise ValueError(f"Fetching timestamp from Timestep failed: {msg}")

  def reset(self, timestep: dm_env.TimeStep) -> None:
    """Resets the logger with a starting TimeStep.

    All existing data will be flushed to the current episode.

    In this method, we mark the logger as recording (i.e. set _is_recording to
    True).

    Args:
      timestep: The starting timestep of the episode.
    """
    # Call write to flush previous episode.
    if self._current_episode_step > 0:
      self.write()

    if self._timestamp_key:
      timestamp_ns = self._get_timestamp_ns_from_timestep(timestep)
    else:
      timestamp_ns = time.time_ns()

    if self._session_manager.session_started:
      # Make sure the session is stopped before starting a new one.
      self._session_manager.stop_session(stop_timestamp_nsec=timestamp_ns)

    self._reset_saved_data()
    self._episode_end_time_ns = None
    self._episode_start_time_ns = timestamp_ns
    self._active_single_file_feature_group = (
        self._resolve_episode_feature_group()
    )
    if self._active_single_file_feature_group is not None and callable(
        self._config.single_file_episode_feature_group
    ):
      self._active_writer = self._get_or_create_single_file_writer()
    else:
      self._active_writer = self._writer

    # Try to start a new session.
    try:
      self._session_manager.start_session(
          start_timestamp_nsec=timestamp_ns, task_id=self._task_id
      )
    except ValueError:
      logging.exception("Failed to start session for logging episode.")
      raise

    self._add_timestep_to_batch(timestep)
    self._timestep_publish_time_ns.append(timestamp_ns)

    self._current_episode_step += 1
    self._current_batch_size += 1

    self._episode_uuid = str(uuid.uuid4())

    logging.info("Resetting logger for Episode uuid: %s", self._episode_uuid)

    # Mark the logger as recording.
    self._is_recording = True

  def record_action_and_next_timestep(
      self,
      action: gdmr_types.ActionType,  # pyrefly: ignore[invalid-type-var]
      next_timestep: dm_env.TimeStep,
      policy_extra: Mapping[str, Any],
  ) -> None:
    """Logs an action and the resulting timestep.

    Note that this method assumes recorded actions and timesteps have the same
    length. Please don't use it together with the reset method.

    Args:
      action: The action taken in the current step.
      next_timestep: The resulting timestep of the action.
      policy_extra: The extra output from the policy.
    """
    if self._stopped:
      logging.warning("Logger is stopped. Ignoring the current step.")
      return

    if self._timestamp_key:
      timestamp_ns = self._get_timestamp_ns_from_timestep(next_timestep)
    else:
      timestamp_ns = time.time_ns()

    # The next action push time should be equal to the previous timestep
    # publish time.
    if self._timestep_publish_time_ns:
      self._action_publish_time_ns.append(self._timestep_publish_time_ns[-1])

    self._timestep_publish_time_ns.append(timestamp_ns)

    # Validate the data before adding it to the batch.
    if self._validate_data_with_spec:
      self._validate_timestep(next_timestep)
      self._validate_action(action)
      self._validate_policy_extra(policy_extra)

    self._add_timestep_to_batch(next_timestep)
    self._add_action_to_batch(action)
    self._add_policy_extra_to_batch(policy_extra)

    self._current_batch_size += 1
    self._current_episode_step += 1

    last_batch = next_timestep.step_type == dm_env.StepType.LAST
    # Write the batch if the batch size is reached.
    # Or if the next timestep is the last timestep of the episode.
    if self._batch_size and (
        self._current_batch_size == self._batch_size or last_batch
    ):
      self._write_batch(last_batch)

  def _add_timestep_to_batch(self, timestep: dm_env.TimeStep) -> None:
    # Adds the timestep to the current batch.

    if not isinstance(timestep.observation, Mapping):
      raise TypeError(
          f"Unsupported observation type: {type(timestep.observation)}"
      )
    # Append the step type to the batch.
    self._timestep_batch[constants.STEP_TYPE_KEY].append(
        np.asarray(timestep.step_type, dtype=np.int32)
    )

    # Append the observations to the batch.
    for key, value in timestep.observation.items():
      self._timestep_batch[
          constants.OBSERVATION_KEY_TEMPLATE.format(key)
      ].append(value)

    # Append the rewards to the batch.
    if isinstance(timestep.reward, Mapping):
      for key, value in timestep.reward.items():
        self._timestep_batch[constants.REWARD_KEY_TEMPLATE.format(key)].append(
            value
        )
    else:
      reward = np.asarray(timestep.reward)
      # Reward is a float. If the `asarray` converted it to something different,
      # cast it back to a float.
      if reward.dtype not in (np.float64, np.float32):
        reward = reward.astype(np.float32, copy=False)
      self._timestep_batch[constants.REWARD_KEY].append(reward)

    # Append the discounts to the batch.
    if isinstance(timestep.discount, Mapping):
      for key, value in timestep.discount.items():
        self._timestep_batch[
            constants.DISCOUNT_KEY_TEMPLATE.format(key)
        ].append(value)
    else:
      discount = np.asarray(timestep.discount)
      # Discount is a float. If the `asarray` converted it to something
      # different, cast it back to a float. Casting should be always safe.
      if discount.dtype not in (np.float64, np.float32):
        discount = discount.astype(np.float32, copy=False)
      self._timestep_batch[constants.DISCOUNT_KEY].append(discount)

  def _add_action_to_batch(self, action: gdmr_types.ActionType) -> None:  # pyrefly: ignore[invalid-type-var]
    # Adds the action to the current batch.
    if isinstance(action, Mapping):
      for key, value in action.items():
        self._action_batch[constants.ACTION_KEY_TEMPLATE.format(key)].append(
            value
        )
    elif isinstance(action, np.ndarray):
      self._action_batch[constants.ACTION_KEY_PREFIX].append(action)
    else:
      raise TypeError(f"Unsupported action type: {type(action)}")

  def _add_policy_extra_to_batch(self, policy_extra: Mapping[str, Any]) -> None:
    # Adds the policy extra to the current batch.
    current_keys = set(policy_extra.keys())
    if (
        self._policy_extra_keys is not None
        and current_keys != self._policy_extra_keys
    ):
      raise ValueError(
          "policy_extra keys must be consistent across all steps in an"
          f" episode. Expected {sorted(self._policy_extra_keys)}, got"
          f" {sorted(current_keys)}."
      )

    for key, value in policy_extra.items():
      if not _is_valid_policy_extra_value(value):
        arr = np.asarray(value)
        raise TypeError(
            f"Unsupported policy_extra value for key '{key}': expected a"
            f" numeric array with dtype in {_SUPPORTED_NUMERIC_DTYPES} or a"
            f" scalar string/bytes, got {type(value).__name__}"
            f" (dtype={arr.dtype}, shape={arr.shape})."
        )

    if self._policy_extra_keys is None:
      self._policy_extra_keys = current_keys

    for key, value in policy_extra.items():
      self._policy_extra_batch[
          constants.POLICY_EXTRA_KEY_TEMPLATE.format(key)
      ].append(value)

  def _pad_action_and_policy_extra_batch(self) -> None:
    # Pad the last action and policy extra with the last corresponding values so
    # as to have the same length for all repeated fields. This is because the
    # last environment transition does not have an associated action and policy
    # extra.
    for key in self._action_batch.keys():
      padded_action = copy.deepcopy(self._action_batch[key][-1])
      self._action_batch[key].append(padded_action)

    for key in self._policy_extra_batch.keys():
      padded_policy_extra = copy.deepcopy(self._policy_extra_batch[key][-1])
      self._policy_extra_batch[key].append(padded_policy_extra)

    self._action_publish_time_ns.append(self._timestep_publish_time_ns[-1])

  def _write_batch(self, last_batch: bool = False) -> None:
    # Writes the current batch of data to disk.
    # If the last batch is true, we will pad the action and policy extra batch.
    if self._current_batch_size == 0:
      logging.info("No data to write. Batch size is 0.")
      return

    timestep_options = log_writer.EnqueueMcapFileOptions(
        episode_uuid=self._episode_uuid,
        topic=constants.TIMESTEP_TOPIC_NAME,
        timestamp_ns=self._timestep_publish_time_ns[-1],
    )

    for key, value in self._timestep_batch.items():
      self._timestep_batch[key] = np.asarray(value)  # pyrefly: ignore[unsupported-operation]

    self._active_writer.enqueue_episode_data(
        self._timestep_batch, self._timestep_publish_time_ns, timestep_options
    )

    # Pad the last action and policy extra with the last corresponding values
    # so as to have the same length for all repeated fields. This is because the
    # last environment transition does not have an associated action and policy
    # extra.
    if last_batch:
      self._pad_action_and_policy_extra_batch()
      self._last_timestep_publish_time_ns = self._timestep_publish_time_ns[-1]

    action_options = log_writer.EnqueueMcapFileOptions(
        episode_uuid=self._episode_uuid,
        topic=constants.ACTION_TOPIC_NAME,
        timestamp_ns=self._action_publish_time_ns[-1],
    )

    for key, value in self._action_batch.items():
      self._action_batch[key] = np.asarray(value)  # pyrefly: ignore[unsupported-operation]

    self._active_writer.enqueue_episode_data(
        self._action_batch, self._action_publish_time_ns, action_options
    )

    policy_extra_options = log_writer.EnqueueMcapFileOptions(
        episode_uuid=self._episode_uuid,
        topic=constants.POLICY_EXTRA_TOPIC_NAME,
        timestamp_ns=self._action_publish_time_ns[-1],
    )
    for key, value in self._policy_extra_batch.items():
      self._policy_extra_batch[key] = np.asarray(value)  # pyrefly: ignore[unsupported-operation]

    self._active_writer.enqueue_episode_data(
        self._policy_extra_batch,
        self._action_publish_time_ns,
        policy_extra_options,
    )

    # Reset the batch variables. Increase the batch number for the same episode.
    self._current_batch_size = 0
    self._batch_number += 1

    self._reset_batch_data()

  def write(self) -> None:
    """Writes the current episode logged data.

    Converts accumulated data to protos.
    """

    # If the logger is not recording data, we should not write.
    # This protects against cases where we try to call write() without calling
    # reset() first.
    if not self._is_recording:
      logging.info("Logger is not recording data. Skipping write.")
      return

    if self._current_episode_step <= 1:
      logging.info("No episode data to write.")
      return

    logging.info("Writing episode with %d steps.", self._current_episode_step)

    self._write_batch(last_batch=True)
    self._write_session()
    self._active_writer.finalize_episode(self._episode_uuid)

    # Mark the logger as not recording once the episode has been written.
    self._is_recording = False

    logging.info(
        "Episode written to mcap. Episode steps: %d", self._current_episode_step
    )
    self._reset_saved_data()

  def get_episode_start_and_end_time_ns(self) -> EpisodeTimeRange:
    """Returns the start and end episode time in nanoseconds.

    Returns:
      A dataclass of the episode start and episode end time in nanoseconds.

    Raises:
      ValueError: If the episode has not been started or if the episode has not
        been completed.
    """
    if self._episode_start_time_ns is None:
      raise ValueError("Episode has not been started. Call reset() first.")

    if self._episode_end_time_ns is None:
      raise ValueError(
          "Episode has not been completed. Call write() to finalize the"
          " episode."
      )

    return EpisodeTimeRange(
        start_time_ns=self._episode_start_time_ns,
        end_time_ns=self._episode_end_time_ns,
    )

  def set_task_id(self, task_id: str) -> None:
    """Sets the task ID of the logger.

    This should be called before reset() to change the task_id for a new
    episode.

    Args:
      task_id: The task ID of the logger.
    """
    if self._is_recording:
      raise ValueError("Logger is recording data. Cannot set task ID.")

    stripped = task_id.strip()
    if stripped != task_id:
      logging.warning(
          "set_task_id: task_id %r has leading/trailing whitespace;"
          " stripping to %r.",
          task_id,
          stripped,
      )
    self._task_id = stripped

  def _write_session(self) -> None:
    """Writes the Session message to an mcap file.

    Also logs the camera names and proprio key as session labels.
    """
    self._session_manager.add_session_label(
        label_pb2.LabelMessage(
            key=constants.IMAGE_OBSERVATION_KEYS_LABEL_KEY,
            label_value=struct_pb2.Value(
                list_value=struct_pb2.ListValue(
                    values=[
                        struct_pb2.Value(string_value=camera_name)
                        for camera_name in self._image_observation_keys
                    ]
                )
            ),
        )
    )
    self._session_manager.add_session_label(
        label_pb2.LabelMessage(
            key=constants.PROPRIOCEPTIVE_OBSERVATION_KEYS_LABEL_KEY,
            label_value=struct_pb2.Value(
                list_value=struct_pb2.ListValue(
                    values=[
                        struct_pb2.Value(string_value=proprio_key)
                        for proprio_key in self._proprioceptive_observation_keys
                    ]
                )
            ),
        )
    )

    self._session_manager.add_session_label(
        label_pb2.LabelMessage(
            key=constants.NUMBER_OF_TIMESTEPS_LABEL_KEY,
            label_value=struct_pb2.Value(
                number_value=self._current_episode_step
            ),
        )
    )

    if self._setup_configs:
      for config_id, config in self._setup_configs.items():
        self._session_manager.add_setup_config(config_id, config)

    if self._active_single_file_feature_group is not None:
      num_shards = self._active_writer.get_num_shards(self._episode_uuid)
      if num_shards <= 1:
        self._session_manager.add_session_label(
            label_pb2.LabelMessage(
                key=constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY,
                label_value=struct_pb2.Value(
                    string_value=self._active_single_file_feature_group
                ),
            )
        )
      else:
        logging.warning(
            "Episode %s spanned %d shards (exceeding"
            " single_file_episode_max_bytes=%d); setting %s=True instead of"
            " %s.",
            self._episode_uuid,
            num_shards,
            self._config.single_file_episode_max_bytes,
            constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY,
            constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY,
        )
        self._session_manager.add_session_label(
            label_pb2.LabelMessage(
                key=constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY,
                label_value=struct_pb2.Value(bool_value=True),
            )
        )

    episode_end_time_ns = self._last_timestep_publish_time_ns
    logging.info("Episode end time ns: %d", episode_end_time_ns)
    session = self._session_manager.stop_session(
        stop_timestamp_nsec=episode_end_time_ns
    )
    self._episode_end_time_ns = episode_end_time_ns

    self._active_writer.enqueue_session_data(
        session,
        log_writer.EnqueueMcapFileOptions(
            episode_uuid=self._episode_uuid,
            topic=constants.SESSION_TOPIC_NAME,
            timestamp_ns=episode_end_time_ns,
        ),
    )

  def _reset_batch_data(self, reset_episode: bool = False) -> None:
    # If the episode is not being reset, we can reuse the previous timestep
    # publish time as the action publish time for the current step.
    if not reset_episode and self._timestep_publish_time_ns:
      self._action_publish_time_ns = [self._timestep_publish_time_ns[-1]]
    else:
      self._action_publish_time_ns = []
    self._timestep_publish_time_ns = []
    self._timestep_batch = collections.defaultdict(list)
    self._action_batch = collections.defaultdict(list)
    self._policy_extra_batch = collections.defaultdict(list)

  def _reset_saved_data(self) -> None:
    self._reset_batch_data(reset_episode=True)
    self._policy_extra_keys = None
    self._current_episode_step = 0
    self._current_batch_size = 0
    self._batch_number = 0

  def _validate_timestep(self, timestep: dm_env.TimeStep) -> None:
    """Validates a timestep."""
    observation_spec = self._timestep_spec.observation
    reward_spec = self._timestep_spec.reward
    discount_spec = self._timestep_spec.discount
    try:
      tree.map_structure(
          lambda obs, spec: spec.validate(obs),
          timestep.observation,
          observation_spec,
      )
    except ValueError:
      logging.exception("Observation validation failed for timestep.")
      raise

    try:
      tree.map_structure(
          lambda reward, spec: spec.validate(reward),
          timestep.reward,
          reward_spec,
      )
    except ValueError:
      logging.exception("Reward validation failed for timestep.")
      raise

    try:
      tree.map_structure(
          lambda discount, spec: spec.validate(discount),
          timestep.discount,
          discount_spec,
      )
    except ValueError:
      logging.exception("Discount validation failed for timestep.")
      raise

  def _validate_action(self, raw_action: gdmr_types.ActionType) -> None:  # pyrefly: ignore[invalid-type-var]
    try:
      tree.map_structure(
          lambda action, spec: spec.validate(action),
          raw_action,
          self._action_spec,
      )
    except ValueError:
      logging.exception("Action validation failed for action.")
      raise

  def _validate_policy_extra(self, raw_policy_extra: Mapping[str, Any]) -> None:
    try:
      tree.map_structure(
          lambda policy_extra, spec: spec.validate(policy_extra),
          raw_policy_extra,
          self._policy_extra_spec,
      )
    except ValueError:
      logging.exception("Policy extra validation failed for policy extra.")
      raise


def _build_writer_config(
    config: EpisodicLoggerConfig,
    output_dir: str,
    file_shard_size_limit_bytes: int,
) -> log_writer.ThreadPoolLogWriterConfig:
  """Builds a ThreadPoolLogWriterConfig for the given output directory."""
  max_num_workers = (
      config.num_workers
      if config.num_workers
      else constants.DEFAULT_NUM_WORKERS
  )
  return log_writer.ThreadPoolLogWriterConfig(
      max_num_workers=max_num_workers,
      image_observation_keys=[
          constants.OBSERVATION_KEY_TEMPLATE.format(key)
          for key in config.image_observation_keys
      ],
      mcap_file_config=log_writer.McapFileConfig(
          output_dir=output_dir,
          filename_prefix=constants.MCAP_FILE_NAME_PREFIX,
          file_metadata_topic=constants.FILE_METADATA_TOPIC_NAME,
          agent_id=config.agent_id,
          file_shard_size_limit_bytes=file_shard_size_limit_bytes,
      ),
  )


def _validate_metadata(
    image_observation_keys: Sequence[str],
    proprioceptive_observation_keys: Sequence[str],
    timestep_spec: gdmr_types.TimeStepSpec,
    action_spec: gdmr_types.ActionSpec,  # pyrefly: ignore[invalid-type-var]
) -> None:
  """Validates that the metadata to comply with the specs we currently support."""
  _validate_observation_is_mapping(timestep_spec)
  _validate_task_instruction_in_timestep(timestep_spec)
  _validate_image_observation_keys(timestep_spec, image_observation_keys)
  _validate_proprioceptive_observation_keys(
      timestep_spec, proprioceptive_observation_keys
  )
  _validate_action(action_spec)


def _validate_observation_is_mapping(
    timestep_spec: gdmr_types.TimeStepSpec,
) -> None:
  if not isinstance(timestep_spec.observation, Mapping):
    raise TypeError("Observation in timestep_spec must be a Mapping.")


def _validate_task_instruction_in_timestep(
    timestep_spec: gdmr_types.TimeStepSpec,
) -> None:
  if (
      "task_instruction" not in timestep_spec.observation  # pyrefly: ignore[not-iterable]
      and "instruction" not in timestep_spec.observation  # pyrefly: ignore[not-iterable]
  ):
    raise KeyError(
        "'task_instruction' (or legacy 'instruction') is required in"
        " timestep_spec.observation."
    )


def _validate_action(action_spec: gdmr_types.ActionSpec):  # pyrefly: ignore[invalid-type-var]
  if isinstance(action_spec, Mapping):
    for _, value in action_spec.items():
      if not isinstance(value, specs.BoundedArray):
        raise TypeError("action_spec must be a mapping of BoundedArrays.")
  else:
    if not isinstance(action_spec, specs.BoundedArray):
      raise TypeError(
          "action_spec must be a BoundedArray or a Mapping of BoundedArrays."
      )


def _validate_image_observation_keys(
    timestep_spec: gdmr_types.TimeStepSpec,
    image_observation_keys: Sequence[str],
) -> None:
  """Validates that the camera names are listed in the observation spec."""
  if not image_observation_keys:
    return
  for image_key in image_observation_keys:
    if image_key not in timestep_spec.observation:  # pyrefly: ignore[not-iterable]
      raise KeyError(
          f"Image observation key {image_key} not found in observation spec."
      )


def _validate_proprioceptive_observation_keys(
    timestep_spec: gdmr_types.TimeStepSpec,
    proprioceptive_observation_keys: Sequence[str],
) -> None:
  """Validates that the proprio key is listed in the observation spec."""
  if not proprioceptive_observation_keys:
    return

  for proprio_key in proprioceptive_observation_keys:
    if proprio_key not in timestep_spec.observation:  # pyrefly: ignore[not-iterable]
      raise KeyError(
          f"Proprio key {proprio_key} not found in observation spec."
      )

    if not isinstance(timestep_spec.observation[proprio_key], specs.Array):  # pyrefly: ignore[bad-index]
      raise TypeError(
          f"Proprio data {proprio_key} must be a specs.Array in observation"
          " spec."
      )
