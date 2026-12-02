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

"""Safari robot Base Logger class."""

from collections.abc import Collection
import queue
import threading
import time
from typing import Any

from absl import logging

from google.protobuf import struct_pb2
from google.protobuf import descriptor_pb2
from google.protobuf import descriptor as descriptor_lib
from google.protobuf import message as message_lib
from safari_sdk.logging.cc.python import log_writer
from safari_sdk.logging.python import constants
from safari_sdk.logging.python import file_handler
from safari_sdk.logging.python import message as message_holder
from safari_sdk.protos import label_pb2
from safari_sdk.protos.logging import metadata_pb2

HAS_CPP_LOG_WRITER = True

_SENTINEL = object()


def _is_reserved_topic_name(topic: str) -> bool:
  return topic in file_handler.RESERVED_TOPICS


class _PyBaseLogger:
  """Pure-Python BaseLogger implementation.

  Enqueues unserialized protobuf `Message` objects onto a Python `queue.Queue`
  and writes them to MCAP files on a background `threading.Thread` via
  `file_handler.FileHandler`.
  """

  def __init__(
      self,
      agent_id: str,
      output_directory: str,
      required_topics: Collection[str],
      optional_topics: Collection[str] | None = None,
      internal_topics: Collection[str] | None = None,
      file_shard_size_limit_bytes: int = constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
      message_queue_size_limit: int = 0,
      mcap_chunk_size_bytes: int = constants.DEFAULT_MCAP_CHUNK_SIZE_BYTES,
  ):

    self._agent_id: str = agent_id
    self._session_started: bool = False
    self._session: metadata_pb2.Session = None  # pyrefly: ignore[bad-assignment]
    # If True, data outside of sessions will be logged to the same file too.
    self._log_outside_session: bool = False
    self._is_recording: bool = False
    self._stop_nsec = None

    # For non-blocking writes.
    # It's not pratical to prescribe one meaningful limit to handle different
    # traffic patterns. The expectation is the robot system should be able to
    # handle writes fast enough than produced log data so this queue never grows
    # big. This issue typically manifest as:
    #   1) memory use consistently grows during data collection and/or
    #   2) self._log_writer_thread.join(timeout=...) is frequently hit.
    # If maxsize is less than or equal to zero, the queue size is infinite.
    self._message_queue: queue.Queue[message_holder.Message] = queue.Queue(
        maxsize=message_queue_size_limit
    )
    self._log_writer_thread: threading.Thread | None = None
    self._worker_exception: Exception | None = None

    optional_topics = optional_topics or []
    internal_topics = internal_topics or []

    self._required_topics: set[str] = set(required_topics)
    self._all_topics: set[str] = self._required_topics.union(
        optional_topics
    ).union(internal_topics)
    duplicate_topics: set[str] = self._required_topics.intersection(
        set(optional_topics)
    )
    if duplicate_topics:
      raise ValueError(
          'required_topics and optional_topics must not have common elements; '
          f'elements present in both: {duplicate_topics}.'
      )
    for topic in self._required_topics.union(optional_topics):
      if _is_reserved_topic_name(topic):
        raise ValueError(f'Topic name "{topic}" is reserved.')

    self._file_handler: file_handler.FileHandler = file_handler.FileHandler(
        agent_id=self._agent_id,
        topics=self._all_topics,
        output_directory=output_directory,
        file_shard_size_limit_bytes=file_shard_size_limit_bytes,
        mcap_chunk_size_bytes=mcap_chunk_size_bytes,
    )

  @property
  def session(self) -> metadata_pb2.Session | None:
    return self._session

  def is_session_started(self) -> bool:
    return self._session_started

  def is_logging_outside_session(self) -> bool:
    return self._log_outside_session

  def is_recording(self) -> bool:
    return self._is_recording

  def pending_messages(self) -> int:
    return self._message_queue.qsize()

  def start_session(
      self,
      *,
      start_nsec: int,
      task_id: str,
      output_file_prefix: str = '',
  ) -> bool:
    """Starts a new logging session and opens the initial MCAP file."""
    if self._session_started:
      raise ValueError('Session has already been started.')
    if self._log_outside_session:
      raise ValueError(
          'Cannot start a session when outside session logging is started.'
      )
    assert not self._is_recording
    self._worker_exception = None
    self._file_handler.reset_for_new_file(
        output_file_prefix=output_file_prefix, start_nsec=start_nsec
    )
    self._session = metadata_pb2.Session(
        interval=label_pb2.IntervalValue(
            start_nsec=start_nsec,
        ),
        task_id=task_id,
    )
    for topic in self._all_topics:
      self._session.streams.append(
          metadata_pb2.Session.StreamMetadata(
              key_range=metadata_pb2.KeyRange(
                  topic=topic,
                  interval=label_pb2.IntervalValue(
                      start_nsec=start_nsec,
                  ),
              ),
              is_required=topic in self._required_topics,
          )
      )
    self._session_started = True
    self._is_recording = True
    self._stop_nsec = None
    self._ensure_worker_started()
    return True

  def stop_recording_without_saving_session(self, stop_nsec: int) -> None:
    """Stops recording messages without writing the session metadata."""
    if not self._session_started:
      raise ValueError('Session is not started.')
    self._is_recording = False
    self._stop_nsec = stop_nsec

  def stop_session(self, stop_nsec: int) -> None:
    """Stops the current session, writes session metadata, and closes the file."""
    if not self._session_started:
      raise ValueError('Session is not started.')
    assert not self._log_outside_session
    self._is_recording = False
    if self._stop_nsec is not None:
      stop_nsec = self._stop_nsec
      self._stop_nsec = None
    self._session.interval.stop_nsec = stop_nsec
    for stream in self._session.streams:
      stream.key_range.interval.stop_nsec = stop_nsec
    self._message_queue.put(
        message_holder.Message(
            topic=constants.SESSION_TOPIC_NAME,
            message=self._session,
            log_time_nsec=stop_nsec,
            publish_time_nsec=stop_nsec,
        )
    )
    try:
      self._flush_queue_and_stop_worker()
    finally:
      self._session_started = False
      self._file_handler.finalize_and_close_file(stop_nsec=stop_nsec)

  def write_proto_message(
      self,
      topic: str,
      message: message_lib.Message,
      publish_time_nsec: int,
      log_time_nsec: int = 0,
  ) -> None:
    """Enqueues a protobuf message for writing if currently recording."""
    if self._worker_exception:
      raise RuntimeError(
          'Log writer thread has failed. Cannot write new messages.'
      ) from self._worker_exception
    if self.is_recording():
      self._message_queue.put(
          message_holder.Message(
              topic=topic,
              message=message,
              publish_time_nsec=publish_time_nsec,
              log_time_nsec=log_time_nsec if log_time_nsec else time.time_ns(),
          )
      )

  def add_session_label(self, label: label_pb2.LabelMessage) -> None:
    """Appends a label to the current session metadata."""
    if not self._session_started:
      raise ValueError(
          'add_session_label is called before session has been started.'
      )
    self._session.labels.append(label)

  def add_setup_config(self, config_id: str, config: struct_pb2.Value) -> None:
    """Adds or updates a setup config entry on the current session."""
    if not self._session_started:
      raise ValueError(
          f'add_setup_config(config_id={config_id!r}) called before session has'
          ' been started.'
      )
    if config_id in self._session.setup_configs:
      logging.warning(
          (
              'Setup config with id %s already exists, overwriting. Overwrote'
              ' content:\n%s\nwith content:\n%s'
          ),
          config_id,
          self._session.setup_configs[config_id],
          config,
      )
    self._session.setup_configs[config_id].CopyFrom(config)

  def start_outside_session_logging(
      self,
      start_nsec: int,
      output_file_prefix: str,
  ) -> None:
    """Starts logging messages outside of a session."""
    if self._session_started:
      raise ValueError(
          'Cannot start outside session logging when a session is started.'
      )
    if not self._log_outside_session:
      self._worker_exception = None
      self._log_outside_session = True
      self._is_recording = True
      self._file_handler.reset_for_new_file(
          output_file_prefix=output_file_prefix, start_nsec=start_nsec
      )
      self._ensure_worker_started()

  def stop_outside_session_logging_and_finalize_file(
      self, stop_nsec: int
  ) -> None:
    """Stops outside-session logging and finalizes the MCAP file."""
    if self._session_started:
      raise ValueError(
          'stop_outside_session_logging_and_finalize_file() should not be'
          ' called while recording a session.'
      )
    if self._log_outside_session:
      self._log_outside_session = False
      self._is_recording = False
      try:
        self._flush_queue_and_stop_worker()
      finally:
        self._file_handler.finalize_and_close_file(stop_nsec=stop_nsec)

  def _ensure_worker_started(self) -> None:
    """Starts the log writer thread if not already running and recording."""
    if self._is_recording and (
        self._log_writer_thread is None
        or not self._log_writer_thread.is_alive()
    ):
      self._log_writer_thread = threading.Thread(
          target=self._process_message_queue,
          daemon=True,
      )
      self._log_writer_thread.start()

  def _process_message_queue(self) -> None:
    """Processes messages from the queue and writes them to the file handler."""
    try:
      while True:
        message = self._message_queue.get()
        if message is _SENTINEL:  # Sentinel to stop the thread
          self._message_queue.task_done()
          break
        try:
          self._file_handler.write_message(message=message)
        finally:
          self._message_queue.task_done()
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._worker_exception = e

  def _drain_message_queue(self) -> None:
    """Drains all items from the message queue.

    Called when the worker stops, either cleanly or due to an error,
    to ensure the queue is empty.
    """
    while not self._message_queue.empty():
      try:
        self._message_queue.get_nowait()
        self._message_queue.task_done()
      except queue.Empty:
        # This can happen in a race condition if queue becomes empty
        # between check and get_nowait(). It's safe to ignore.
        break

  def _flush_queue_and_stop_worker(self) -> None:
    """Signals the worker thread to stop and waits for queue processing.

    Raises:
      Exception: Re-raises an exception if the worker thread recorded one.
      RuntimeError: If the worker thread fails to stop within the timeout
                    and no specific exception was recorded by the worker.
    """
    current_thread = self._log_writer_thread
    if current_thread and current_thread.is_alive():
      self._message_queue.put(_SENTINEL)  # pyrefly: ignore[bad-argument-type]
      current_thread.join(timeout=2 * 60)  # Wait for thread to finish
    recorded_exception = self._worker_exception
    self._log_writer_thread = None
    self._worker_exception = None
    # Always drain the queue before raising exceptions.
    self._drain_message_queue()

    if recorded_exception:
      raise RuntimeError(
          'Log writer thread failed with an exception.'
      ) from recorded_exception
    if current_thread and current_thread.is_alive():
      raise RuntimeError('Failed to stop log writer thread within 2 minutes.')


_STOP_TIMEOUT_SECONDS = 2.0 * 60.0
_SCHEMA_CACHE: dict[type[Any], tuple[str, bytes]] = {}


def _build_file_descriptor_set_bytes(
    file_descriptor: descriptor_lib.FileDescriptor,
) -> bytes:
  """Builds a serialized FileDescriptorSet containing all transitive dependencies."""
  file_descriptor_set = descriptor_pb2.FileDescriptorSet()
  seen_dependencies: set[str] = set()

  def _append_file_descriptor(fd: descriptor_lib.FileDescriptor) -> None:
    for dep in fd.dependencies:
      if dep.name not in seen_dependencies:
        seen_dependencies.add(dep.name)
        _append_file_descriptor(dep)
    fd.CopyToProto(file_descriptor_set.file.add())

  _append_file_descriptor(file_descriptor)
  return file_descriptor_set.SerializeToString()


def _get_or_build_schema_info(
    message: message_lib.Message,
) -> tuple[str, bytes]:
  """Returns cached (schema_name, serialized_file_descriptor_set) for message."""
  msg_type = type(message)
  schema_info = _SCHEMA_CACHE.get(msg_type)
  if schema_info is None:
    schema_name = msg_type.DESCRIPTOR.full_name
    schema_bytes = _build_file_descriptor_set_bytes(msg_type.DESCRIPTOR.file)
    schema_info = (schema_name, schema_bytes)
    _SCHEMA_CACHE[msg_type] = schema_info
  return schema_info


class _CppBaseLogger:
  """C++-backed BaseLogger implementation using StreamLogWriter.

  Serializes protobuf messages and caches `FileDescriptorSet` schemas on the
  caller thread, then hands off the serialized bytes to the C++
  `StreamLogWriter`. The C++ writer performs asynchronous batch queue draining,
  MCAP chunking, Zstd compression, shard rotation, and `FileMetadata`
  finalization on a dedicated C++ worker thread without holding the Python GIL.
  """

  def __init__(
      self,
      agent_id: str,
      output_directory: str,
      required_topics: Collection[str],
      optional_topics: Collection[str] | None = None,
      internal_topics: Collection[str] | None = None,
      file_shard_size_limit_bytes: int = constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
      message_queue_size_limit: int = 0,
      mcap_chunk_size_bytes: int = constants.DEFAULT_MCAP_CHUNK_SIZE_BYTES,
  ):
    if not HAS_CPP_LOG_WRITER or log_writer is None:
      raise RuntimeError(
          'C++ log_writer extension is unavailable on this platform.'
      )

    self._agent_id: str = agent_id
    self._session_started: bool = False
    self._session: metadata_pb2.Session = None  # pyrefly: ignore[bad-assignment]
    self._log_outside_session: bool = False
    self._is_recording: bool = False
    self._stop_nsec: int | None = None

    optional_topics = optional_topics or []
    internal_topics = internal_topics or []

    self._required_topics: set[str] = set(required_topics)
    self._all_topics: set[str] = self._required_topics.union(
        optional_topics
    ).union(internal_topics)
    duplicate_topics: set[str] = self._required_topics.intersection(
        set(optional_topics)
    )
    if duplicate_topics:
      raise ValueError(
          'required_topics and optional_topics must not have common elements; '
          f'elements present in both: {duplicate_topics}.'
      )
    for topic in self._required_topics.union(optional_topics):
      if _is_reserved_topic_name(topic):
        raise ValueError(f'Topic name "{topic}" is reserved.')

    self._recognized_topics: set[str] = self._all_topics.union(
        file_handler.RESERVED_TOPICS
    )
    self._registered_topics: dict[str, str] = {}

    stream_writer_config = log_writer.StreamLogWriterConfig(
        mcap_file_config=log_writer.McapFileConfig(
            output_dir=output_directory,
            filename_prefix='',
            file_metadata_topic=constants.FILE_METADATA_TOPIC_NAME,
            agent_id=self._agent_id,
            file_shard_size_limit_bytes=file_shard_size_limit_bytes,
            mcap_chunk_size_bytes=mcap_chunk_size_bytes,
            use_hyphen_shard_naming=True,
            initial_topics=list(self._all_topics),
        ),
        max_queue_size=max(0, message_queue_size_limit),
    )
    self._cpp_writer: Any = log_writer.create_stream_log_writer(
        stream_writer_config
    )

  @property
  def session(self) -> metadata_pb2.Session | None:
    return self._session

  def is_session_started(self) -> bool:
    return self._session_started

  def is_logging_outside_session(self) -> bool:
    return self._log_outside_session

  def is_recording(self) -> bool:
    return self._is_recording

  def pending_messages(self) -> int:
    return self._cpp_writer.queue_size()

  def start_session(
      self,
      *,
      start_nsec: int,
      task_id: str,
      output_file_prefix: str = '',
  ) -> bool:
    """Starts a new logging session and opens the initial MCAP file."""
    if self._session_started:
      raise ValueError('Session has already been started.')
    if self._log_outside_session:
      raise ValueError(
          'Cannot start a session when outside session logging is started.'
      )
    assert not self._is_recording
    self._registered_topics.clear()
    self._cpp_writer.start_file(
        output_file_prefix=output_file_prefix, start_nsec=start_nsec
    )
    self._session = metadata_pb2.Session(
        interval=label_pb2.IntervalValue(
            start_nsec=start_nsec,
        ),
        task_id=task_id,
    )
    for topic in self._all_topics:
      self._session.streams.append(
          metadata_pb2.Session.StreamMetadata(
              key_range=metadata_pb2.KeyRange(
                  topic=topic,
                  interval=label_pb2.IntervalValue(
                      start_nsec=start_nsec,
                  ),
              ),
              is_required=topic in self._required_topics,
          )
      )
    self._session_started = True
    self._is_recording = True
    self._stop_nsec = None
    return True

  def stop_recording_without_saving_session(self, stop_nsec: int) -> None:
    """Stops recording messages without writing the session metadata."""
    if not self._session_started:
      raise ValueError('Session is not started.')
    self._is_recording = False
    self._stop_nsec = stop_nsec

  def stop_session(self, stop_nsec: int) -> None:
    """Stops the current session, writes session metadata, and closes the file."""
    if not self._session_started:
      raise ValueError('Session is not started.')
    assert not self._log_outside_session
    self._is_recording = False
    if self._stop_nsec is not None:
      stop_nsec = self._stop_nsec
      self._stop_nsec = None
    self._session.interval.stop_nsec = stop_nsec
    for stream in self._session.streams:
      stream.key_range.interval.stop_nsec = stop_nsec

    try:
      try:
        self._enqueue_proto_message(
            topic=constants.SESSION_TOPIC_NAME,
            message=self._session,
            publish_time_nsec=stop_nsec,
            log_time_nsec=stop_nsec,
        )
      except RuntimeError:
        pass
      self._stop_and_finalize_cpp_writer(stop_nsec=stop_nsec)
    finally:
      self._session_started = False

  def write_proto_message(
      self,
      topic: str,
      message: message_lib.Message,
      publish_time_nsec: int,
      log_time_nsec: int = 0,
  ) -> None:
    """Enqueues a protobuf message for writing if currently recording."""
    if not self.is_recording():
      return
    self._enqueue_proto_message(
        topic=topic,
        message=message,
        publish_time_nsec=publish_time_nsec,
        log_time_nsec=log_time_nsec if log_time_nsec else time.time_ns(),
    )

  def _enqueue_proto_message(
      self,
      topic: str,
      message: message_lib.Message,
      publish_time_nsec: int,
      log_time_nsec: int,
  ) -> None:
    """Registers the topic channel if needed and enqueues the serialized message."""
    if topic not in self._recognized_topics:
      raise ValueError(
          f'Unknown topic not present in during initialization: {topic}'
      )
    schema_name, schema_bytes = _get_or_build_schema_info(message)
    existing_schema = self._registered_topics.get(topic)
    if existing_schema is None:
      self._cpp_writer.register_channel(topic, schema_name, schema_bytes)
      self._registered_topics[topic] = schema_name
    elif existing_schema != schema_name:
      raise ValueError(
          f"topic '{topic}' has type {existing_schema}, cannot write a"
          f' {schema_name}'
      )

    serialized_bytes = message.SerializeToString()
    try:
      self._cpp_writer.write_serialized_message(
          topic=topic,
          serialized_message=serialized_bytes,
          publish_time_ns=publish_time_nsec,
          log_time_ns=log_time_nsec,
      )
    except RuntimeError as e:
      raise RuntimeError(
          'Log writer thread has failed. Cannot write new messages.'
      ) from e

  def _stop_and_finalize_cpp_writer(self, stop_nsec: int) -> None:
    """Waits for the C++ writer thread to drain and finalize the file."""
    try:
      self._cpp_writer.stop_and_finalize_file(
          stop_nsec=stop_nsec, timeout_seconds=_STOP_TIMEOUT_SECONDS
      )
    except RuntimeError as e:
      msg = str(e)
      if 'Failed to stop log writer thread' in msg:
        raise RuntimeError(
            'Failed to stop log writer thread within 2 minutes.'
        ) from e
      raise RuntimeError('Log writer thread failed with an exception.') from e

  def add_session_label(self, label: label_pb2.LabelMessage) -> None:
    """Appends a label to the current session metadata."""
    if not self._session_started:
      raise ValueError(
          'add_session_label is called before session has been started.'
      )
    self._session.labels.append(label)

  def add_setup_config(self, config_id: str, config: struct_pb2.Value) -> None:
    """Adds or updates a setup config entry on the current session."""
    if not self._session_started:
      raise ValueError(
          f'add_setup_config(config_id={config_id!r}) called before session has'
          ' been started.'
      )
    if config_id in self._session.setup_configs:
      logging.warning(
          (
              'Setup config with id %s already exists, overwriting. Overwrote'
              ' content:\n%s\nwith content:\n%s'
          ),
          config_id,
          self._session.setup_configs[config_id],
          config,
      )
    self._session.setup_configs[config_id].CopyFrom(config)

  def start_outside_session_logging(
      self,
      start_nsec: int,
      output_file_prefix: str,
  ) -> None:
    """Starts logging messages outside of a session."""
    if self._session_started:
      raise ValueError(
          'Cannot start outside session logging when a session is started.'
      )
    if not self._log_outside_session:
      self._registered_topics.clear()
      self._log_outside_session = True
      self._is_recording = True
      self._cpp_writer.start_file(
          output_file_prefix=output_file_prefix, start_nsec=start_nsec
      )

  def stop_outside_session_logging_and_finalize_file(
      self, stop_nsec: int
  ) -> None:
    """Stops outside-session logging and finalizes the MCAP file."""
    if self._session_started:
      raise ValueError(
          'stop_outside_session_logging_and_finalize_file() should not be'
          ' called while recording a session.'
      )
    if self._log_outside_session:
      self._log_outside_session = False
      self._is_recording = False
      self._stop_and_finalize_cpp_writer(stop_nsec=stop_nsec)


class BaseLogger:
  """Safari robot Base Logger class.

  Logs messages to mcap files which can be uploaded into SSOT.

  Logging can be done with or without creating a session.

  Use start_session() and stop_session() to log a session.

  Use start_outside_session_logging() and
  stop_outside_session_logging_and_finalize_file() to log without creating a
  session.

  In both cases write_proto_message() is used to write a message to the log.
  Calls to write_proto_message() are ignored if logging is not started (if
  is_recording() returns False).

  Delegates to `_CppBaseLogger` when `use_cc_extension=True` (and the C++
  extension is
  available) or `_PyBaseLogger` otherwise.
  """

  def __init__(
      self,
      agent_id: str,
      output_directory: str,
      required_topics: Collection[str],
      optional_topics: Collection[str] | None = None,
      internal_topics: Collection[str] | None = None,
      file_shard_size_limit_bytes: int = constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
      message_queue_size_limit: int = 0,
      mcap_chunk_size_bytes: int = constants.DEFAULT_MCAP_CHUNK_SIZE_BYTES,
      use_cc_extension: bool = True,
  ):
    if use_cc_extension and not HAS_CPP_LOG_WRITER:
      logging.warning(
          'use_cc_extension=True was requested for BaseLogger (agent_id=%s),'
          ' but the C++ log_writer extension is unavailable; falling back to'
          ' the Python BaseLogger implementation.',
          agent_id,
      )
    self._use_cc_extension = use_cc_extension and HAS_CPP_LOG_WRITER
    self._impl: _CppBaseLogger | _PyBaseLogger
    if self._use_cc_extension:
      self._impl = _CppBaseLogger(
          agent_id=agent_id,
          output_directory=output_directory,
          required_topics=required_topics,
          optional_topics=optional_topics,
          internal_topics=internal_topics,
          file_shard_size_limit_bytes=file_shard_size_limit_bytes,
          message_queue_size_limit=message_queue_size_limit,
          mcap_chunk_size_bytes=mcap_chunk_size_bytes,
      )
    else:
      self._impl = _PyBaseLogger(
          agent_id=agent_id,
          output_directory=output_directory,
          required_topics=required_topics,
          optional_topics=optional_topics,
          internal_topics=internal_topics,
          file_shard_size_limit_bytes=file_shard_size_limit_bytes,
          message_queue_size_limit=message_queue_size_limit,
          mcap_chunk_size_bytes=mcap_chunk_size_bytes,
      )

  @property
  def uses_cc_extension(self) -> bool:
    return self._use_cc_extension

  @property
  def session(self) -> metadata_pb2.Session | None:
    return self._impl.session

  def is_session_started(self) -> bool:
    return self._impl.is_session_started()

  def is_logging_outside_session(self) -> bool:
    return self._impl.is_logging_outside_session()

  def is_recording(self) -> bool:
    return self._impl.is_recording()

  def pending_messages(self) -> int:
    """Returns the number of messages currently queued for writing."""
    return self._impl.pending_messages()

  def start_session(
      self,
      *,
      start_nsec: int,
      task_id: str,
      output_file_prefix: str = '',
  ) -> bool:
    """Starts a new session for logging.

    Args:
      start_nsec: The start time of this new session.
      task_id: The task id of this new session.
      output_file_prefix: file name before the shard number and .mcap extension.
        If is_logging_outside_session() is true (because _log_outside_session()
        was called), then this value is ignored because the log file is already
        created and opened.

    Returns:
      True if the session is started successfully.

    Raises:
      ValueError: If the session has already been started.
      ValueError: If outside session logging is started.
    """
    return self._impl.start_session(
        start_nsec=start_nsec,
        task_id=task_id,
        output_file_prefix=output_file_prefix,
    )

  def stop_recording_without_saving_session(self, stop_nsec: int) -> None:
    """Stops recording the current session, but does not save the metadata.

    IMPORTANT: stop_recording_without_saving_session() DOES NOT SAVE THE
    SESSION.  Keep reading for details.

    Note: This method is optional.  The straightforward way to record a session
    is to call start_session() and then call stop_session().

    Calling stop_recording_without_saving_session() is useful when some of the
    labels are not available at the time the recoding is stopped.  Once the
    labels have all been added (with add_session_label()) the session must be
    saved with stop_session().  If you call
    stop_recording_without_saving_session() but do not call stop_session() then
    the session WILL NOT BE SAVED.  The start_session() method will raise an
    exception if stop_recording_without_saving_session() was called but
    stop_session() was not called afterwards.

    Args:
      stop_nsec: The stop time of this session.  This is typically the current
        time when stop_recording_without_saving_session() is called.

    Raises:
      ValueError: If the session has not been started.
    """
    self._impl.stop_recording_without_saving_session(stop_nsec)

  def stop_session(self, stop_nsec: int) -> None:
    """Stops the current session, updates the metadata and writes to file.

    Args:
      stop_nsec: The stop time of this session.  If
        stop_recording_without_saving_session() was called then the stop_nsec
        passed to stop_recording_without_saving_session is used and this
        argument is ignored.

    Raises:
      ValueError: If the session has not been started.
    """
    self._impl.stop_session(stop_nsec)

  def write_proto_message(
      self,
      topic: str,
      message: message_lib.Message,
      publish_time_nsec: int,
      log_time_nsec: int = 0,
  ) -> None:
    """Writes a proto message to the log file if logging is enabled.

    Args:
      topic: The safari_logging_topic of the message.
      message: The proto message to be written.
      publish_time_nsec: The timestamp of the message (this may be the time the
        message was published, or the time the data in the  message was
        sampled).
      log_time_nsec: The time when the logger received the message. If 0, the
        current time will be used.

    Raises:
      RuntimeError: If the log writer thread has failed.
    """
    self._impl.write_proto_message(
        topic=topic,
        message=message,
        publish_time_nsec=publish_time_nsec,
        log_time_nsec=log_time_nsec,
    )

  def add_session_label(self, label: label_pb2.LabelMessage) -> None:
    """Adds a label to the current session."""
    self._impl.add_session_label(label)

  def add_setup_config(self, config_id: str, config: struct_pb2.Value) -> None:
    """Adds or overwrites a setup configuration to the current session.

    Args:
      config_id: A unique identifier for the configuration.
      config: The configuration data as a `struct_pb2.Value`.
    """
    self._impl.add_setup_config(config_id, config)

  def start_outside_session_logging(
      self,
      start_nsec: int,
      output_file_prefix: str,
  ) -> None:
    """Enables logging outside of sessions.

    This starts logging to a file, just like start_session does.  But this does
    not create a session object.

    Args:
      start_nsec: The time when this file starts (should be the current time).
      output_file_prefix: file name before the shard number and .mcap extension.

    Raises:
      ValueError: If a session has been started.
    """
    self._impl.start_outside_session_logging(
        start_nsec=start_nsec, output_file_prefix=output_file_prefix
    )

  def stop_outside_session_logging_and_finalize_file(
      self, stop_nsec: int
  ) -> None:
    """Stops logging outside of sessions and finalizes the log file.

    Args:
      stop_nsec: The time when logging is stopped.

    Raises:
      ValueError: If a session has been started.
    """
    self._impl.stop_outside_session_logging_and_finalize_file(
        stop_nsec=stop_nsec
    )
