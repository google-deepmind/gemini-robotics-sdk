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

import os
import pathlib
import time
from unittest import mock

from google.protobuf import struct_pb2
from absl.testing import absltest
from absl.testing import parameterized
from safari_sdk.logging.python import base_logger
from safari_sdk.logging.python import constants
from safari_sdk.protos import label_pb2
from safari_sdk.protos.logging import constants_pb2


class BaseLoggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path
    self.agent_id = 'test_agent'
    self.required_topics = {'/sensor/cam0'}
    self.optional_topics = {'/sensor/imu'}

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_constructor_duplicate_topics_raises_value_error(
      self, use_cc_extension
  ):
    with self.assertRaisesRegex(ValueError, 'must not have common elements'):
      base_logger.BaseLogger(
          agent_id=self.agent_id,
          output_directory=self.output_dir,
          required_topics={'/sensor/cam0'},
          optional_topics={'/sensor/cam0'},
          use_cc_extension=use_cc_extension,
      )

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_constructor_reserved_topic_raises_value_error(
      self, use_cc_extension
  ):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      base_logger.BaseLogger(
          agent_id=self.agent_id,
          output_directory=self.output_dir,
          required_topics={constants.SESSION_TOPIC_NAME},
          use_cc_extension=use_cc_extension,
      )

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_state_machine_session_lifecycle(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        optional_topics=self.optional_topics,
        use_cc_extension=use_cc_extension,
    )
    self.assertEqual(logger.uses_cc_extension, use_cc_extension)
    self.assertFalse(logger.is_session_started())
    self.assertFalse(logger.is_recording())

    # Start session
    logger.start_session(
        start_nsec=1000, task_id='task_123', output_file_prefix='test_pref'
    )
    self.assertTrue(logger.is_session_started())
    self.assertTrue(logger.is_recording())

    # Double start raises
    with self.assertRaisesRegex(ValueError, 'already been started'):
      logger.start_session(start_nsec=1100, task_id='task_123')

    # Stop recording without saving session
    logger.stop_recording_without_saving_session(stop_nsec=1500)
    self.assertTrue(logger.is_session_started())
    self.assertFalse(logger.is_recording())

    # Stop session
    logger.stop_session(stop_nsec=2000)
    self.assertFalse(logger.is_session_started())
    self.assertFalse(logger.is_recording())

    # Stop session again raises
    with self.assertRaisesRegex(ValueError, 'Session is not started'):
      logger.stop_session(stop_nsec=2100)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_outside_session_logging_lifecycle(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    self.assertFalse(logger.is_logging_outside_session())

    logger.start_outside_session_logging(
        start_nsec=1000, output_file_prefix='outside_pref'
    )
    self.assertTrue(logger.is_logging_outside_session())
    self.assertTrue(logger.is_recording())

    # Cannot start session while outside logging is active
    with self.assertRaisesRegex(
        ValueError, 'Cannot start a session when outside session logging'
    ):
      logger.start_session(start_nsec=1100, task_id='task_123')

    logger.stop_outside_session_logging_and_finalize_file(stop_nsec=2000)
    self.assertFalse(logger.is_logging_outside_session())
    self.assertFalse(logger.is_recording())

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_write_proto_message_queue_and_worker(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    fake_msg = label_pb2.LabelMessage(key='test')

    # Outside recording, message is ignored
    logger.write_proto_message(
        topic='/sensor/cam0', message=fake_msg, publish_time_nsec=1000
    )
    self.assertEqual(logger.pending_messages(), 0)

    logger.start_session(start_nsec=1000, task_id='task_1')
    logger.write_proto_message(
        topic='/sensor/cam0', message=fake_msg, publish_time_nsec=1050
    )
    logger.stop_session(stop_nsec=2000)
    self.assertEqual(logger.pending_messages(), 0)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_add_session_label(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    with self.assertRaisesRegex(ValueError, 'add_session_label is called'):
      logger.add_session_label(label_pb2.LabelMessage())

    logger.start_session(start_nsec=1000, task_id='task_1')
    logger.add_session_label(label_pb2.LabelMessage())
    assert logger.session is not None
    self.assertLen(logger.session.labels, 1)
    logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_worker_exception_propagation(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    logger.start_session(start_nsec=1000, task_id='task_1')

    fake_msg = label_pb2.LabelMessage(key='test')
    if use_cc_extension:
      logger._impl._cpp_writer.inject_worker_error_for_testing('Write failure')
    else:
      # Force file_handler to raise Exception
      logger._impl._file_handler.write_message = mock.Mock(
          side_effect=ValueError('Write failure')
      )
      logger.write_proto_message(
          topic='/sensor/cam0', message=fake_msg, publish_time_nsec=1050
      )
      # Give worker thread time to process message and catch exception
      time.sleep(0.1)

    # Subsequent write_proto_message should raise RuntimeError
    with self.assertRaisesRegex(RuntimeError, 'Log writer thread has failed'):
      logger.write_proto_message(
          topic='/sensor/cam0', message=fake_msg, publish_time_nsec=1100
      )

    # stop_session should also propagate exception
    with self.assertRaisesRegex(RuntimeError, 'Log writer thread failed'):
      logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_worker_thread_timeout_guard(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    logger.start_session(start_nsec=1000, task_id='task_1')

    if use_cc_extension:
      logger._impl._cpp_writer.inject_worker_error_for_testing(
          'Failed to stop log writer thread within 2m.'
      )
    else:
      # Stop and join the real background thread first so it isn't orphaned
      real_thread = logger._impl._log_writer_thread
      logger._impl._message_queue.put(base_logger._SENTINEL)
      real_thread.join()

      # Mock the thread join to simulate a hung thread that stays alive
      mock_thread = mock.Mock()
      mock_thread.is_alive.return_value = True
      logger._impl._log_writer_thread = mock_thread

    with self.assertRaisesRegex(
        RuntimeError, 'Failed to stop log writer thread within 2 minutes'
    ):
      logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_add_setup_config_before_start_raises_error(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    config = struct_pb2.Value(string_value='value1')
    with self.assertRaisesRegex(
        ValueError,
        'add_setup_config.*called before session has been started',
    ):
      logger.add_setup_config('config1', config)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_add_setup_config(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    logger.start_session(
        start_nsec=1000, task_id='task_123', output_file_prefix='test_pref'
    )
    config1 = struct_pb2.Value(string_value='value1')
    config2 = struct_pb2.Value(string_value='value2')
    logger.add_setup_config('config1', config1)
    logger.add_setup_config('config2', config2)
    assert logger.session is not None
    self.assertLen(logger.session.setup_configs, 2)
    self.assertEqual(logger.session.setup_configs['config1'], config1)
    self.assertEqual(logger.session.setup_configs['config2'], config2)
    logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_add_setup_config_overwrites_existing_config(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    logger.start_session(
        start_nsec=1000, task_id='task_123', output_file_prefix='test_pref'
    )
    config1 = struct_pb2.Value(string_value='value1')
    config2 = struct_pb2.Value(string_value='value2')
    logger.add_setup_config('config1', config1)
    logger.add_setup_config('config1', config2)
    assert logger.session is not None
    self.assertLen(logger.session.setup_configs, 1)
    self.assertEqual(logger.session.setup_configs['config1'], config2)
    logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_add_setup_config_with_enum_config_id(self, use_cc_extension):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    logger.start_session(
        start_nsec=1000, task_id='task_123', output_file_prefix='test_pref'
    )
    config = struct_pb2.Value(string_value='value1')
    logger.add_setup_config(
        constants_pb2.SetupConfig.Name(
            constants_pb2.SetupConfig.SETUP_CONFIG_EXTERNAL_CAMERA_NAMES
        ),
        config,
    )
    assert logger.session is not None
    self.assertLen(logger.session.setup_configs, 1)
    self.assertEqual(
        logger.session.setup_configs[
            constants_pb2.SetupConfig.Name(
                constants_pb2.SetupConfig.SETUP_CONFIG_EXTERNAL_CAMERA_NAMES
            )
        ],
        config,
    )
    logger.stop_session(stop_nsec=2000)

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_mcap_chunk_size_bytes_default_and_override(self, use_cc_extension):
    default_logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    if use_cc_extension:
      self.assertEqual(
          default_logger._impl._cpp_writer.mcap_chunk_size_bytes,
          constants.DEFAULT_MCAP_CHUNK_SIZE_BYTES,
      )
    else:
      self.assertEqual(
          default_logger._impl._file_handler._mcap_chunk_size_bytes,
          constants.DEFAULT_MCAP_CHUNK_SIZE_BYTES,
      )

    custom_chunk_size = 16 * 1024 * 1024
    custom_logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        mcap_chunk_size_bytes=custom_chunk_size,
        use_cc_extension=use_cc_extension,
    )
    if use_cc_extension:
      self.assertEqual(
          custom_logger._impl._cpp_writer.mcap_chunk_size_bytes,
          custom_chunk_size,
      )
    else:
      self.assertEqual(
          custom_logger._impl._file_handler._mcap_chunk_size_bytes,
          custom_chunk_size,
      )

  @parameterized.named_parameters(('cpp', True), ('python', False))
  def test_stop_session_finalizes_and_prevents_leaks_on_worker_error(
      self, use_cc_extension
  ):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        use_cc_extension=use_cc_extension,
    )
    real_write = (
        logger._impl._file_handler.write_message
        if not use_cc_extension
        else None
    )
    fds_before = len(os.listdir('/proc/self/fd'))

    for i in range(5):
      logger.start_session(
          start_nsec=1000 + i * 1000,
          task_id=f'task_{i}',
          output_file_prefix=f'session_{i}',
      )
      if use_cc_extension:
        logger.write_proto_message(
            topic='/sensor/cam0',
            message=label_pb2.LabelMessage(key='test'),
            publish_time_nsec=1050 + i * 1000,
        )
        logger._impl._cpp_writer.inject_worker_error_for_testing(
            'Simulated writer failure'
        )
      else:
        logger._impl._file_handler.write_message = mock.Mock(
            side_effect=ValueError('Simulated writer failure')
        )
        logger.write_proto_message(
            topic='/sensor/cam0',
            message=label_pb2.LabelMessage(key='test'),
            publish_time_nsec=1050 + i * 1000,
        )
        time.sleep(0.05)

      with self.assertRaisesRegex(RuntimeError, 'Log writer thread failed'):
        logger.stop_session(stop_nsec=2000 + i * 1000)

      # Verify session state is reset, file handle and mcap writer are released,
      # and no unfinalized shards are stranded in tmp/.
      self.assertFalse(logger.is_session_started())
      if use_cc_extension:
        self.assertFalse(logger._impl._cpp_writer.has_active_file_handle())
      else:
        self.assertIsNone(logger._impl._file_handler._file_handle)
        self.assertIsNone(logger._impl._file_handler._mcap_writer)
        logger._impl._file_handler.write_message = real_write
      tmp_dir = pathlib.Path(self.output_dir) / 'tmp'
      self.assertEqual(list(tmp_dir.glob('*.mcap')), [])

    fds_after = len(os.listdir('/proc/self/fd'))
    self.assertLessEqual(fds_after, fds_before)

  def test_no_shard_size_limit_when_non_positive(self):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
        optional_topics=self.optional_topics,
        file_shard_size_limit_bytes=0,
        use_cc_extension=True,
    )
    logger.start_session(
        start_nsec=1000, task_id='task_unbounded', output_file_prefix='unb'
    )
    for i in range(5):
      logger.write_proto_message(
          topic='/sensor/cam0',
          message=label_pb2.LabelMessage(key=f'frame_{i}'),
          publish_time_nsec=1100 + i * 10,
      )
    logger.stop_session(stop_nsec=2000)

    self.assertLen(
        list(pathlib.Path(self.output_dir).rglob('unb-shard0.mcap')), 1
    )
    self.assertEmpty(
        list(pathlib.Path(self.output_dir).rglob('unb-shard1.mcap'))
    )

  def test_automatic_fallback_when_cpp_extension_unavailable(self):
    with mock.patch.object(base_logger, 'HAS_CPP_LOG_WRITER', False):
      with self.assertLogs(level='WARNING') as log_output:
        logger = base_logger.BaseLogger(
            agent_id=self.agent_id,
            output_directory=self.output_dir,
            required_topics=self.required_topics,
            use_cc_extension=True,
        )
      self.assertTrue(
          any(
              'falling back to the Python BaseLogger implementation' in msg
              for msg in log_output.output
          )
      )
      self.assertFalse(logger.uses_cc_extension)
      logger.start_session(
          start_nsec=1000, task_id='task_fb', output_file_prefix='fb'
      )
      logger.write_proto_message(
          topic='/sensor/cam0',
          message=label_pb2.LabelMessage(key='test'),
          publish_time_nsec=1500,
      )
      logger.stop_session(stop_nsec=2000)
      self.assertLen(
          list(pathlib.Path(self.output_dir).rglob('fb-shard0.mcap')), 1
      )

  def test_default_use_cc_extension_is_true(self):
    logger = base_logger.BaseLogger(
        agent_id=self.agent_id,
        output_directory=self.output_dir,
        required_topics=self.required_topics,
    )
    self.assertTrue(logger.uses_cc_extension)


if __name__ == '__main__':
  absltest.main()
