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

from collections.abc import Mapping
import copy
import glob
import os
import re
import shutil
from typing import Any, cast
import unittest
from unittest import mock

import cv2
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
from gdm_robotics.testing import specs_utils
import numpy as np

from google.protobuf import struct_pb2
from absl.testing import absltest
from absl.testing import parameterized
from safari_sdk.logging.cc.python import log_writer
from safari_sdk.logging.python import constants
from safari_sdk.logging.python import mcap_parser_utils
from safari_sdk.logging.python import episodic_logger
from safari_sdk.logging.python import session_manager as session_manager_lib
from safari_sdk.logging.python import session_metadata as session_metadata_lib
from safari_sdk.protos.logging import orchestrator_info_pb2

_TEST_AGENT_ID = "fake_agent_id_for_test"
_TEST_TASK_ID = "fake_task_id_for_test"
_TEST_TASK_ID_2 = "fake_task_id_for_test_2"
_TEST_PROPRIO_KEY = "joints_pos"
_DEFAULT_NUMBER_STEPS = 3


class EpisodicLoggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._episode_path = self.create_tempdir()  # Use create_tempdir

  def test_is_recording_is_set_correctly(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)
    self.assertTrue(logger._is_recording)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    logger.write()
    self.assertFalse(logger._is_recording)

  def test_session_manager_called_with_correct_topics(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    with mock.patch.object(
        session_manager_lib, "SessionManager", autospec=True
    ) as mock_session_manager:
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              image_observation_keys=[],
              policy_extra_spec={},
          )
      )

      mock_session_manager.assert_called_once()
      _, kwargs = mock_session_manager.call_args
      self.assertEqual(
          kwargs["required_topics"],
          {
              constants.ACTION_TOPIC_NAME,
              constants.TIMESTEP_TOPIC_NAME,
          },
      )
      self.assertEqual(
          kwargs["topics"],
          {
              constants.ACTION_TOPIC_NAME,
              constants.TIMESTEP_TOPIC_NAME,
              constants.POLICY_EXTRA_TOPIC_NAME,
          },
      )

  def test_session_manager_called_with_extra_topics(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    mock_session_manager = self.enter_context(
        mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
    )
    episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
            extra_stream_topics=("raw_pose", "my_custom_topic"),
        )
    )

    mock_session_manager.assert_called_once()
    _, kwargs = mock_session_manager.call_args
    self.assertEqual(
        kwargs["required_topics"],
        {
            constants.ACTION_TOPIC_NAME,
            constants.TIMESTEP_TOPIC_NAME,
        },
    )
    self.assertEqual(
        kwargs["topics"],
        {
            constants.ACTION_TOPIC_NAME,
            constants.TIMESTEP_TOPIC_NAME,
            constants.POLICY_EXTRA_TOPIC_NAME,
            "raw_pose",
            "my_custom_topic",
        },
    )

  def test_data_is_written_correctly(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    expected_timesteps = []
    expected_actions = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)
      expected_actions.append(action)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    action = specs_utils.valid_value_for_spec(action_spec)
    expected_actions.append(action)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )
    logger.write()
    logger.stop()

    # Append the last action to the expected actions as the logger will pad the
    # last action with the last corresponding value.
    expected_actions.append(action)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            {},
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )
      else:
        np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    expected_policy_extras = [{}] * (_DEFAULT_NUMBER_STEPS + 2)
    self.assertEqual(policy_extras, expected_policy_extras)

  def test_publish_times_are_within_session_interval(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    # There should only be one session for a single episode.
    self.assertLen(sessions, 1)
    session = sessions[0]

    # Read the raw mcap messages to get the publish times.
    # The publish times should be within the session interval.
    messages = mcap_parser_utils.read_raw_mcap_messages(
        self._episode_path.full_path, constants.TIMESTEP_TOPIC_NAME
    )

    self.assertEqual(session.interval.start_nsec, messages[0].publish_time)
    self.assertGreaterEqual(
        session.interval.stop_nsec, messages[-1].publish_time
    )

  def test_publish_times_are_within_file_metadata_interval(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    file_metadata_protos = mcap_parser_utils.read_file_metadata_proto_data(
        self._episode_path.full_path, constants.FILE_METADATA_TOPIC_NAME
    )
    # There should only be one file metadata for a single file.
    self.assertLen(file_metadata_protos, 1)
    file_metadata = file_metadata_protos[0]

    # Read the raw mcap messages to get the publish times.
    # The stream coverages of the file metadata should contain the publish
    # times.
    timestep_messages = mcap_parser_utils.read_raw_mcap_messages(
        self._episode_path.full_path, constants.TIMESTEP_TOPIC_NAME
    )
    action_messages = mcap_parser_utils.read_raw_mcap_messages(
        self._episode_path.full_path, constants.ACTION_TOPIC_NAME
    )
    policy_extra_messages = mcap_parser_utils.read_raw_mcap_messages(
        self._episode_path.full_path, constants.POLICY_EXTRA_TOPIC_NAME
    )
    session_messages = mcap_parser_utils.read_raw_mcap_messages(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )

    min_publish_time = min(
        [
            timestep_messages[0].publish_time,
            action_messages[0].publish_time,
            policy_extra_messages[0].publish_time,
            session_messages[0].publish_time,
        ],
        default=0,
    )
    max_publish_time = max(
        [
            timestep_messages[-1].publish_time,
            action_messages[-1].publish_time,
            policy_extra_messages[-1].publish_time,
            session_messages[-1].publish_time,
        ],
        default=0,
    )

    for stream_coverage in file_metadata.stream_coverages:
      self.assertEqual(stream_coverage.interval.start_nsec, min_publish_time)
      self.assertGreaterEqual(
          stream_coverage.interval.stop_nsec, max_publish_time
      )

  def test_reward_is_scalar(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float64),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    expected_timesteps = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    # Override the reward to be a scalar.
    initial_timestep = initial_timestep._replace(reward=1.0)
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      # Override the reward to be a scalar.
      next_timestep = next_timestep._replace(reward=1.0)
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

  def test_reward_is_dict(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={  # pyrefly: ignore[bad-argument-type]
            "reward1": specs.Array(shape=(), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "reward2": specs.Array(shape=(3,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    expected_timesteps = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

  def test_discount_is_scalar(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    expected_timesteps = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    # Override the discount to be a scalar.
    initial_timestep = initial_timestep._replace(discount=np.float32(1.0))
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      # Override the discount to be a scalar.
      next_timestep = next_timestep._replace(discount=np.float32(1.0))
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

  def test_discount_is_dict(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount={  # pyrefly: ignore[bad-argument-type]
            "discount1": specs.Array(shape=(), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "discount2": specs.Array(shape=(3,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
        )
    )

    expected_timesteps = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

  def test_action_is_dict(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = {
        "action1": specs.BoundedArray(
            shape=(5,),
            dtype=np.float32,
            minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
            maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
        ),
        "action2": specs.BoundedArray(
            shape=(5,),
            dtype=np.float32,
            minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
            maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
        ),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    expected_actions = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    # Override the discount to be a scalar.
    initial_timestep = initial_timestep._replace(discount=np.float32(1.0))
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      # Override the discount to be a scalar.
      next_timestep = next_timestep._replace(discount=np.float32(1.0))
      action = specs_utils.valid_value_for_spec(action_spec)  # pyrefly: ignore[bad-argument-type]

      expected_actions.append(action)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    last_action = specs_utils.valid_value_for_spec(action_spec)  # pyrefly: ignore[bad-argument-type]

    expected_actions.append(last_action)

    logger.record_action_and_next_timestep(
        action=last_action,
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    # Append the last action to the expected actions as internally the logger
    # will pad the last values.
    expected_actions.append(last_action)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    _, actions, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )

  def test_has_policy_extra(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
        "extra2": specs.Array(shape=(4,), dtype=np.float64),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
        )
    )

    expected_timesteps = []
    expected_actions = []
    expected_policy_extras = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      policy_extra = specs_utils.valid_value_for_spec(policy_extra_spec)  # pyrefly: ignore[bad-argument-type]

      expected_timesteps.append(next_timestep)
      expected_actions.append(action)
      expected_policy_extras.append(policy_extra)

      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra  # pyrefly: ignore[bad-argument-type]
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    action = action_spec.generate_value()
    policy_extra = specs_utils.valid_value_for_spec(policy_extra_spec)  # pyrefly: ignore[bad-argument-type]

    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra=policy_extra,  # pyrefly: ignore[bad-argument-type]
    )
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)
    logger.write()
    logger.stop()

    # Append the action and last policy extra to the expected policy extras as
    # internally the logger will pad the last values.
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )
      else:
        np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    for idx, _ in enumerate(policy_extras):
      keys = policy_extras[idx].keys()  # pyrefly: ignore[missing-attribute]
      expected_policy_extras_keys = cast(
          Mapping[str, Any], expected_policy_extras[idx]
      ).keys()
      self.assertSameElements(keys, expected_policy_extras_keys)
      for key in keys:
        np.testing.assert_allclose(
            policy_extras[idx][key], expected_policy_extras[idx][key]
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="string",
          string_type=str,
      ),
  )
  def test_string_values_are_written_correctly(self, string_type):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={  # pyrefly: ignore[bad-argument-type]
            "num_reward": specs.Array(shape=(), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "string_reward": specs.StringArray(  # pyrefly: ignore[bad-assignment]
                shape=(), string_type=string_type
            ),
        },
        discount={  # pyrefly: ignore[bad-argument-type]
            "num_discount": specs.Array(shape=(), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "string_discount": specs.StringArray(  # pyrefly: ignore[bad-assignment]
                shape=(), string_type=string_type
            ),
        },
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(  # pyrefly: ignore[bad-assignment]
                shape=(), name="task_instruction", string_type=string_type
            ),
            "string_feature": specs.StringArray(  # pyrefly: ignore[bad-assignment]
                shape=(), string_type=string_type
            ),
            "feature": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "string_extra": specs.StringArray(shape=(), string_type=string_type),
        "num_extra": specs.Array(
            shape=(),
            dtype=np.float32,
        ),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
        )
    )

    expected_timesteps = []
    expected_actions = []
    expected_policy_extras = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      policy_extra = specs_utils.valid_value_for_spec(policy_extra_spec)  # pyrefly: ignore[bad-argument-type]

      expected_timesteps.append(next_timestep)
      expected_actions.append(action)
      expected_policy_extras.append(policy_extra)

      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,  # pyrefly: ignore[bad-argument-type]
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    policy_extra = specs_utils.valid_value_for_spec(policy_extra_spec)  # pyrefly: ignore[bad-argument-type]

    expected_timesteps.append(last_timestep)
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)

    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra=policy_extra,  # pyrefly: ignore[bad-argument-type]
    )

    logger.write()
    logger.stop()

    # Append the action and last policy extra to the expected policy extras as
    # internally the logger will pad the last values.
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    # Numpy testing does not work with string arrays. We need to manually check
    # all the features.

    for idx, _ in enumerate(timesteps):
      timestep = timesteps[idx]
      expected_timestep = expected_timesteps[idx]

      np.testing.assert_equal(timestep.step_type, expected_timestep.step_type)

      keys = timestep.reward.keys()
      self.assertSameElements(keys, expected_timestep.reward.keys())
      for key in keys:
        if (
            timestep.reward[key].dtype == np.object_
            or timestep.reward[key].dtype.type == np.str_
            or timestep.reward[key].dtype.type == np.bytes_
        ):
          # String.
          self.assertEqual(timestep.reward[key], expected_timestep.reward[key])
        else:
          # Any other type.
          np.testing.assert_allclose(
              timestep.reward[key], expected_timestep.reward[key]
          )

      keys = timestep.discount.keys()
      self.assertSameElements(keys, expected_timestep.discount.keys())
      for key in keys:
        if (
            timestep.discount[key].dtype == np.object_
            or timestep.discount[key].dtype.type == np.str_
            or timestep.discount[key].dtype.type == np.bytes_
        ):
          # String.
          self.assertEqual(
              timestep.discount[key], expected_timestep.discount[key]
          )
        else:
          # Any other type.
          np.testing.assert_allclose(
              timestep.discount[key], expected_timestep.discount[key]
          )

      keys = timestep.observation.keys()
      self.assertSameElements(keys, expected_timestep.observation.keys())
      for key in keys:
        if (
            timestep.observation[key].dtype == np.object_
            or timestep.observation[key].dtype.type == np.str_
            or timestep.observation[key].dtype.type == np.bytes_
        ):
          # String.
          self.assertEqual(
              timestep.observation[key], expected_timestep.observation[key]
          )
        else:
          # Any other type.
          np.testing.assert_allclose(
              timestep.observation[key], expected_timestep.observation[key]
          )

    for idx, _ in enumerate(actions):
      np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    for idx, _ in enumerate(policy_extras):
      keys = policy_extras[idx].keys()  # pyrefly: ignore[missing-attribute]
      expected_policy_extras_keys = cast(
          Mapping[str, Any], expected_policy_extras[idx]
      ).keys()
      self.assertSameElements(keys, expected_policy_extras_keys)
      for key in keys:
        if (
            policy_extras[idx][key].dtype == np.object_
            or policy_extras[idx][key].dtype.type == np.str_
            or policy_extras[idx][key].dtype.type == np.bytes_
        ):
          # String.
          self.assertEqual(
              policy_extras[idx][key], expected_policy_extras[idx][key]
          )
        else:
          # Any other type.
          np.testing.assert_allclose(
              policy_extras[idx][key], expected_policy_extras[idx][key]
          )

  @parameterized.named_parameters(
      dict(
          testcase_name="wrong_observation",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array(
                      [1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32
                  ),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
          expected_error_message="Expected shape (4,) but found (5,)",
      ),
      dict(
          testcase_name="wrong_action",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
          expected_error_message="Values were not all within bounds",
      ),
      dict(
          testcase_name="wrong_policy_extra",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0], dtype=np.float32)},
          expected_error_message="Expected shape (3,) but found (2,)",
      ),
      dict(
          testcase_name="wrong_reward",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array([1.0, 2.0], dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
          expected_error_message="Expected shape () but found (2,)",
      ),
      dict(
          testcase_name="wrong_discount",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount={"discount1": np.array(1.0, dtype=np.float32)},
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
          expected_error_message=(
              "The two structures don't have the same nested structure"
          ),
      ),
  )
  def test_logger_validates_data(
      self,
      timestep: dm_env.TimeStep,
      action: gdmr_types.ActionType,  # pyrefly: ignore[invalid-type-var]
      policy_extra: Mapping[str, Any],
      expected_error_message: str,
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    # Note: the logger does not validate that the last timestep is LAST.
    regex_pattern = re.escape(expected_error_message)
    with self.assertRaisesRegex(ValueError, regex_pattern):
      logger.record_action_and_next_timestep(
          action=action, next_timestep=timestep, policy_extra=policy_extra
      )
    logger.write()
    logger.stop()

  @parameterized.named_parameters(
      dict(
          testcase_name="unbounded_array",
          action_spec=gdmr_types.UnboundedArraySpec(
              shape=(5,), dtype=np.float32
          ),
          expected_error_message=(
              "action_spec must be a BoundedArray or a Mapping of"
              " BoundedArrays."
          ),
      ),
      dict(
          testcase_name="mapping_of_unbounded_arrays",
          action_spec={
              "action1": gdmr_types.UnboundedArraySpec(
                  shape=(5,), dtype=np.float32
              ),
              "action2": gdmr_types.UnboundedArraySpec(
                  shape=(3,), dtype=np.float64
              ),
          },
          expected_error_message=(
              "action_spec must be a mapping of BoundedArrays"
          ),
      ),
  )
  def test_validates_action_spec(
      self, action_spec: gdmr_types.ActionSpec, expected_error_message: str  # pyrefly: ignore[invalid-type-var]
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
    }

    with self.assertRaisesRegex(TypeError, expected_error_message):
      _ = episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              image_observation_keys=[],
              proprioceptive_observation_keys=["feature1"],
              policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
          )
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="wrong_observation",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array(
                      [1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32
                  ),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
      ),
      dict(
          testcase_name="wrong_action",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
      ),
      dict(
          testcase_name="wrong_policy_extra",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0], dtype=np.float32)},
      ),
      dict(
          testcase_name="wrong_reward",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array([1.0, 2.0], dtype=np.float32),
              discount=np.array(1.0, dtype=np.float32),
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
      ),
      dict(
          testcase_name="wrong_discount",
          timestep=dm_env.TimeStep(
              step_type=np.asarray(dm_env.StepType.MID, dtype=np.uint8),
              reward=np.array(1.0, dtype=np.float32),
              discount={"discount1": np.array(1.0, dtype=np.float32)},
              observation={
                  "feature1": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                  "task_instruction": np.array("task_instruction", dtype=object),
              },
          ),
          action=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
          policy_extra={"extra1": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
      ),
  )
  def test_disabling_validation_does_not_raise_error(
      self,
      timestep: dm_env.TimeStep,
      action: gdmr_types.ActionType,  # pyrefly: ignore[invalid-type-var]
      policy_extra: Mapping[str, Any],
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
        "extra2": specs.Array(shape=(4,), dtype=np.float64),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            validate_data_with_spec=False,
        )
    )

    # The dimensions of each timestep are different from the spec, but
    # they still must match, otherwise they cannot be converted to a numpy
    # array.
    initial_timestep = dm_env.TimeStep(
        step_type=dm_env.StepType.FIRST,
        reward=copy.deepcopy(timestep.reward),
        discount=copy.deepcopy(timestep.discount),
        observation=copy.deepcopy(timestep.observation),
    )
    logger.reset(initial_timestep)

    logger.record_action_and_next_timestep(
        action=action, next_timestep=timestep, policy_extra=policy_extra
    )
    # Note: the logger does not validate that the last timestep is LAST.
    logger.write()
    logger.stop()

  @parameterized.named_parameters(
      dict(
          testcase_name="dict_value",
          policy_extra={"model_input": {"query_start_time_ns": 123}},
          expected_error_message=(
              "Unsupported policy_extra value for key 'model_input'"
          ),
      ),
      dict(
          testcase_name="object_array_with_dict",
          policy_extra={"model_input": np.array({"a": 1}, dtype=object)},
          expected_error_message=(
              "Unsupported policy_extra value for key 'model_input'"
          ),
      ),
      dict(
          testcase_name="multidim_string_array",
          policy_extra={"tags": np.array(["a", "b"])},
          expected_error_message=(
              "Unsupported policy_extra value for key 'tags'"
          ),
      ),
      dict(
          testcase_name="unsupported_bool_dtype",
          policy_extra={"flag": np.array(True, dtype=bool)},
          expected_error_message=(
              "Unsupported policy_extra value for key 'flag'"
          ),
      ),
  )
  def test_unsupported_policy_extra_value_raises_type_error(
      self,
      policy_extra: Mapping[str, Any],
      expected_error_message: str,
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec={},
            validate_data_with_spec=False,
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    next_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.MID)
    action = specs_utils.valid_value_for_spec(action_spec)

    with self.assertRaisesRegex(TypeError, re.escape(expected_error_message)):
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,
      )
    logger.stop()

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_key_on_subsequent_step",
          first_policy_extra={
              "inference_sent": np.array(1, dtype=np.uint8),
              "model_input": np.array("{}", dtype=object),
          },
          second_policy_extra={
              "inference_sent": np.array(0, dtype=np.uint8),
          },
      ),
      dict(
          testcase_name="extra_key_on_subsequent_step",
          first_policy_extra={
              "inference_sent": np.array(0, dtype=np.uint8),
          },
          second_policy_extra={
              "inference_sent": np.array(1, dtype=np.uint8),
              "model_input": np.array("{}", dtype=object),
          },
      ),
  )
  def test_inconsistent_policy_extra_keys_across_steps_raises_value_error(
      self,
      first_policy_extra: Mapping[str, Any],
      second_policy_extra: Mapping[str, Any],
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec={},
            validate_data_with_spec=False,
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=self._generate_timestep(
            timestep_spec, dm_env.StepType.MID
        ),
        policy_extra=first_policy_extra,
    )

    with self.assertRaisesRegex(
        ValueError,
        "policy_extra keys must be consistent across all steps in an episode",
    ):
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=self._generate_timestep(
              timestep_spec, dm_env.StepType.LAST
          ),
          policy_extra=second_policy_extra,
      )
    logger.stop()

  def test_writing_multiple_episodes_can_be_read_correctly(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec={},
        )
    )

    for _ in range(2):
      initial_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.FIRST
      )
      logger.reset(initial_timestep)

      for _ in range(_DEFAULT_NUMBER_STEPS):
        next_timestep = self._generate_timestep(
            timestep_spec, dm_env.StepType.MID
        )
        action = specs_utils.valid_value_for_spec(action_spec)

        policy_extra = {}
        logger.record_action_and_next_timestep(
            action=action,
            next_timestep=next_timestep,
            policy_extra=policy_extra,
        )

      last_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.LAST
      )

      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=last_timestep,
          policy_extra={},
      )

      logger.write()

    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra
    # The mcap reader does not order the files. In this test we only check that
    # the size of the data is correct without checking the actual data.
    self.assertLen(timesteps_examples, 2 * (_DEFAULT_NUMBER_STEPS + 2))
    self.assertLen(actions_examples, 2 * (_DEFAULT_NUMBER_STEPS + 2))
    self.assertLen(policy_extras_examples, 2 * (_DEFAULT_NUMBER_STEPS + 2))

  def test_data_is_cleared_between_episodes(self):
    # We test that the data is cleared between episodes by writing two episodes
    # and checking that the data in the second episode contains only the second
    # episode data.
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)

    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    # Flush the logger to ensure that the data is written to the mcap files
    # before we read the data.
    logger.flush()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    self.assertLen(timesteps_examples, _DEFAULT_NUMBER_STEPS + 2)
    self.assertLen(actions_examples, _DEFAULT_NUMBER_STEPS + 2)
    self.assertLen(policy_extras_examples, _DEFAULT_NUMBER_STEPS + 2)

    shutil.rmtree(
        self._episode_path.full_path
    )  # Clean up directory so that we load only the second episode.
    # We now write a second episode and check that the data is cleared.

    os.makedirs(self._episode_path.full_path)  # Recreate directory.

    expected_timesteps = []
    expected_actions = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)
    expected_timesteps.append(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      expected_actions.append(action)
      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)

    action = specs_utils.valid_value_for_spec(action_spec)
    expected_actions.append(action)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )
    # Append action another time for padding.
    expected_actions.append(action)

    logger.write()
    logger.stop()

    # Now check that the data is only for the second episode.
    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            {},
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )
      else:
        np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    expected_policy_extras = [{}] * (_DEFAULT_NUMBER_STEPS + 2)
    self.assertEqual(policy_extras, expected_policy_extras)

  def test_each_episode_is_written_with_a_unique_file_prefix(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec={},
        )
    )

    for _ in range(2):
      initial_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.FIRST
      )
      logger.reset(initial_timestep)

      for _ in range(_DEFAULT_NUMBER_STEPS):
        next_timestep = self._generate_timestep(
            timestep_spec, dm_env.StepType.MID
        )
        action = specs_utils.valid_value_for_spec(action_spec)

        policy_extra = {}
        logger.record_action_and_next_timestep(
            action=action,
            next_timestep=next_timestep,
            policy_extra=policy_extra,
        )

      last_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.LAST
      )

      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=last_timestep,
          policy_extra={},
      )

      logger.write()
    logger.stop()

    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )

    file_name = set(
        os.path.basename(file_path).split(".")[0] for file_path in episode_paths
    )
    self.assertLen(file_name, 2, "Not all episodes have unique file prefixes")

  def test_writing_steps_over_shard_size_limit_creates_multiple_files(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
        "extra2": specs.Array(shape=(4,), dtype=np.float64),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            file_shard_size_limit_bytes=50,
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(10):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      policy_extra = specs_utils.valid_dict_value(policy_extra_spec)

      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    policy_extra = specs_utils.valid_dict_value(policy_extra_spec)

    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra=policy_extra,
    )

    logger.write()
    logger.stop()

    # Check the number of mcap files created. The number of files should be
    # greater than 1.
    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertGreater(len(episode_paths), 1)

  def test_shard_ordering_is_correct(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
        "extra2": specs.Array(shape=(4,), dtype=np.float64),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            file_shard_size_limit_bytes=50,
        )
    )

    expected_timesteps = []
    expected_actions = []
    expected_policy_extras = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(10):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      policy_extra = specs_utils.valid_dict_value(policy_extra_spec)

      expected_timesteps.append(next_timestep)
      expected_actions.append(action)
      expected_policy_extras.append(policy_extra)

      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=policy_extra,
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    policy_extra = specs_utils.valid_dict_value(policy_extra_spec)

    expected_timesteps.append(last_timestep)
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)

    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra=policy_extra,
    )

    # Append action and policy extra another time for padding.
    expected_actions.append(action)
    expected_policy_extras.append(policy_extra)

    logger.write()
    logger.stop()

    # Check that the date can be reconstructed in the correct order.
    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )
      else:
        np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    for idx, _ in enumerate(policy_extras):
      keys = policy_extras[idx].keys()  # pyrefly: ignore[missing-attribute]
      expected_policy_extras_keys = cast(
          Mapping[str, Any], expected_policy_extras[idx]
      ).keys()
      self.assertSameElements(keys, expected_policy_extras_keys)
      for key in keys:
        np.testing.assert_allclose(
            policy_extras[idx][key], expected_policy_extras[idx][key]
        )

  def test_file_metadata_proto_per_shard(self):
    """Tests that a FileMetadata proto is written for each shard."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float64),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
            file_shard_size_limit_bytes=50,
        )
    )

    expected_timesteps = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    # Override the reward to be a scalar.
    initial_timestep = initial_timestep._replace(reward=1.0)
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      # Override the reward to be a scalar.
      next_timestep = next_timestep._replace(reward=1.0)
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_timestep,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    mcap_file_paths = mcap_parser_utils.get_mcap_file_paths(
        self._episode_path.full_path
    )
    file_metadata_protos = mcap_parser_utils.read_file_metadata_proto_data(
        self._episode_path.full_path, constants.FILE_METADATA_TOPIC_NAME
    )
    self.assertLen(file_metadata_protos, len(mcap_file_paths))

  def test_no_data_is_written_if_reset_or_record_action_is_not_called(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    policy_extra_spec = {
        "extra1": specs.Array(shape=(3,), dtype=np.float32),
        "extra2": specs.Array(shape=(4,), dtype=np.float64),
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=["feature1"],
            policy_extra_spec=policy_extra_spec,  # pyrefly: ignore[bad-argument-type]
        )
    )
    logger.write()
    logger.stop()
    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertEmpty(episode_paths, "No mcap files should be written")

  @parameterized.named_parameters(
      dict(
          testcase_name="with_none_agent_id",
          agent_id=None,
          task_id=_TEST_TASK_ID,
      ),
      dict(
          testcase_name="with_empty_agent_id",
          agent_id="",
          task_id=_TEST_TASK_ID,
      ),
      dict(
          testcase_name="with_none_task_id",
          agent_id=_TEST_AGENT_ID,
          task_id=None,
      ),
      dict(
          testcase_name="with_empty_task_id",
          agent_id=_TEST_AGENT_ID,
          task_id="",
      ),
  )
  def test_create_with_invalid_ids_raises_assertion_error(
      self, agent_id, task_id
  ):
    """Tests that AssertionError is raised for invalid agent_id or task_id."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )
    with self.assertRaises(ValueError):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=agent_id,
              task_id=task_id,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              proprioceptive_observation_keys=[],
              image_observation_keys=[],
              policy_extra_spec={},
          )
      )

  def test_invalid_camera_name_raises_value_error(self):
    """Tests that ValueError is raised for invalid camera names."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "rgb_camera": specs.Array(shape=(64, 64, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "depth_camera": specs.Array(shape=(64, 64), dtype=np.uint16),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )
    policy_extra_spec = {}

    invalid_image_observation_keys = ["rgb_camera", "non_existent_camera"]

    with self.assertRaisesRegex(
        KeyError,
        "Image observation key non_existent_camera not found in observation"
        " spec.",
    ):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
              image_observation_keys=invalid_image_observation_keys,
              policy_extra_spec=policy_extra_spec,
          )
      )

  def test_camera_name_validation_fails_if_observation_spec_not_mapping(self):
    """Tests TypeError if observation_spec is not a Mapping and cameras are listed."""
    # Create a TimeStepSpec where observation is not a Mapping.
    timestep_spec_non_mapping_obs = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation=specs.Array(shape=(64, 64, 3), dtype=np.uint8),
    )
    action_spec = specs.BoundedArray(
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )
    policy_extra_spec = {}
    # Camera names list must be non-empty for the TypeError to be raised.
    image_observation_keys_for_type_error = ["some_camera"]

    with self.assertRaisesRegex(
        TypeError,
        "Observation in timestep_spec must be a Mapping.",
    ):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              proprioceptive_observation_keys=["feature1"],
              timestep_spec=timestep_spec_non_mapping_obs,
              image_observation_keys=image_observation_keys_for_type_error,
              policy_extra_spec=policy_extra_spec,
          )
      )

  def test_invalid_proprioceptive_observation_keys_not_in_observation_raises_key_error(
      self,
  ):
    """Tests KeyError if proprio_key is not in observation_spec."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "some_other_feature": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            # The _TEST_PROPRIO_KEY or any specific invalid key is missing here.
        },
    )
    action_spec = specs.BoundedArray(  # Valid action spec
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )
    invalid_proprio_key = "non_existent_proprio_key"

    with self.assertRaisesRegex(
        KeyError,
        f"Proprio key {invalid_proprio_key} not found in observation spec.",
    ):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              proprioceptive_observation_keys=[invalid_proprio_key],
              image_observation_keys=[],
              policy_extra_spec={},
          )
      )

  def test_invalid_proprio_key_not_spec_array_raises_type_error(self):
    """Tests TypeError if proprio_key in spec is not a specs.Array."""
    proprio_key_to_test = "proprio_is_dict"
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            proprio_key_to_test: {
                "sub_field": specs.Array(shape=(1,), dtype=np.float32)  # pyrefly: ignore[bad-assignment]
            },  # Not a specs.Array
        },
    )
    action_spec = specs.BoundedArray(  # Valid action spec
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )

    with self.assertRaisesRegex(
        TypeError,
        f"Proprio data {proprio_key_to_test} must be a specs.Array in"
        " observation spec.",
    ):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              proprioceptive_observation_keys=[proprio_key_to_test],
              image_observation_keys=[],
              policy_extra_spec={},
          )
      )

  def test_missing_task_instruction_in_observation_raises_key_error(self):
    """Tests KeyError if instruction key is missing in observation_spec."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            # 'task_instruction' and 'instruction' keys are missing here.
            "some_other_feature": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(  # Valid action spec
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )

    with self.assertRaisesRegex(
        KeyError,
        r"'task_instruction' \(or legacy 'instruction'\) is required in"
        r" timestep_spec\.observation\.",
    ):
      episodic_logger.EpisodicLogger.create(
          episodic_logger.EpisodicLoggerConfig(
              agent_id=_TEST_AGENT_ID,
              task_id=_TEST_TASK_ID,
              output_directory=self._episode_path.full_path,
              action_spec=action_spec,
              timestep_spec=timestep_spec,
              proprioceptive_observation_keys=[],
              image_observation_keys=[],
              policy_extra_spec={},
          )
      )

  def test_legacy_instruction_in_observation_succeeds(self):
    """Tests that legacy 'instruction' key is accepted in observation_spec."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
            "some_other_feature": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(), dtype=np.float32, minimum=-np.inf, maximum=np.inf
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )
    self.assertIsNotNone(logger)

  def test_data_is_written_correctly_when_batching_is_enabled(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
            batch_size=2,
            # Only one worker to ensure ordering is deterministic.
            num_workers=1,
        )
    )

    expected_timesteps = []
    expected_actions = []

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    expected_timesteps.append(initial_timestep)
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      expected_timesteps.append(next_timestep)
      expected_actions.append(action)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_timestep)

    action = specs_utils.valid_value_for_spec(action_spec)
    expected_actions.append(action)
    logger.record_action_and_next_timestep(
        action=action,
        next_timestep=last_timestep,
        policy_extra={},
    )
    logger.write()
    logger.stop()

    # Append the last action to the expected actions as the logger will pad the
    # last action with the last corresponding value.
    expected_actions.append(action)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, actions, policy_extras = (
        mcap_parser_utils.parse_examples_to_dm_env_types(
            timestep_spec,
            action_spec,
            {},
            timesteps_examples,
            actions_examples,
            policy_extras_examples,
            constants.STEP_TYPE_KEY,
            constants.OBSERVATION_KEY_PREFIX,
            constants.REWARD_KEY,
            constants.DISCOUNT_KEY,
            constants.ACTION_KEY_PREFIX,
            constants.POLICY_EXTRA_PREFIX,
        )
    )

    for idx, _ in enumerate(timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_timesteps[idx])

    for idx, _ in enumerate(actions):
      if isinstance(actions[idx], Mapping):
        keys = actions[idx].keys()  # pyrefly: ignore[missing-attribute]
        expected_actions_keys = cast(
            Mapping[str, np.ndarray], expected_actions[idx]
        ).keys()
        self.assertSameElements(keys, expected_actions_keys)
        for key in keys:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              actions[idx][key], expected_actions[idx][key]
          )
      else:
        np.testing.assert_allclose(actions[idx], expected_actions[idx])  # pyrefly: ignore[no-matching-overload]

    expected_policy_extras = [{}] * (_DEFAULT_NUMBER_STEPS + 2)
    self.assertEqual(policy_extras, expected_policy_extras)

  def test_set_task_id(self):
    """Tests that the task ID can be set before the logger is created."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )
    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )
    self.assertEqual(logger._task_id, _TEST_TASK_ID)
    logger.set_task_id(_TEST_TASK_ID_2)
    self.assertEqual(logger._task_id, _TEST_TASK_ID_2)

  def test_set_task_id_fails_during_episode(self):
    """Tests that task ID cannot be set during an episode."""
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )
    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)
    self.assertTrue(logger._is_recording)

    with self.assertRaisesRegex(
        ValueError, "Logger is recording data. Cannot set task ID."
    ):
      logger.set_task_id(_TEST_TASK_ID_2)

    logger.write()
    logger.stop()

  def test_timestamp_key_is_set_correctly_in_observation_dictionary_and_session_metadata(
      self,
  ):
    timestamp_key = "timestamp_ns"
    expected_timestamps = [
        np.array(i) for i in range(_DEFAULT_NUMBER_STEPS + 1)
    ]

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            timestamp_key: specs.Array(shape=(), dtype=np.int64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
            timestamp_key=timestamp_key,
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    initial_timestep.observation[timestamp_key] = expected_timestamps[0]
    logger.reset(initial_timestep)

    for idx in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      next_timestep.observation[timestamp_key] = expected_timestamps[idx + 1]
      action = specs_utils.valid_value_for_spec(action_spec)
      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    logger.write()
    logger.stop()

    # Check that each timestep has the timestep key
    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for idx, timestep in enumerate(timesteps):
      # Check that the timestamp key is in the mcap timestep observations dicts.
      self.assertIn(timestamp_key, timestep.observation)
      # Check that the timestamp key has the expected value.
      np.testing.assert_equal(
          timestep.observation[timestamp_key], expected_timestamps[idx]
      )

    # Check that the session metadata has the correct timestamps.
    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    session = sessions[0]

    self.assertEqual(session.interval.start_nsec, expected_timestamps[0].item())
    self.assertGreaterEqual(
        session.interval.stop_nsec, expected_timestamps[-1].item()
    )

  def test_dynamic_tags_set_correctly_in_session(self):
    """Tests that dynamic tags are set correctly in the session."""

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
            # Test with multiple dynamic tagger to ensure that the returned tags
            # lists are correctly merged.
            metadata_config=session_metadata_lib.SessionMetadataConfig(
                dynamic_episode_taggers=[
                    lambda: ["tag1", "tag2"],
                    lambda: ["tag3", "tag4"],
                ],
            ),
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)

      policy_extra = {}
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra=policy_extra
      )

    logger.write()
    logger.stop()

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    # There should only be one session for a single episode.
    self.assertLen(sessions, 1)
    session = sessions[0]
    self.assertSequenceEqual(session.tags, ["tag1", "tag2", "tag3", "tag4"])

  @parameterized.named_parameters(
      dict(testcase_name="success", is_success=True),
      dict(testcase_name="failure", is_success=False),
  )
  def test_is_success_provider_writes_label(self, is_success):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
            metadata_config=session_metadata_lib.SessionMetadataConfig(
                is_success_provider=lambda: is_success,
            ),
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra={}
      )

    logger.write()
    logger.stop()

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    session = sessions[0]

    success_labels = [l for l in session.labels if l.key == "success"]
    self.assertLen(success_labels, 1)
    self.assertEqual(success_labels[0].label_value.bool_value, is_success)

  def test_no_success_label_when_provider_is_none(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra={}
      )

    logger.write()
    logger.stop()

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    session = sessions[0]

    success_labels = [l for l in session.labels if l.key == "success"]
    self.assertEmpty(success_labels)

  def _generate_timestep(
      self, timestep_spec: gdmr_types.TimeStepSpec, step_type: dm_env.StepType
  ) -> dm_env.TimeStep:
    return dm_env.TimeStep(
        step_type=np.asarray(step_type, dtype=np.uint8),
        reward=specs_utils.valid_value_for_spec(timestep_spec.reward),
        discount=specs_utils.valid_value_for_spec(timestep_spec.discount),
        observation=specs_utils.valid_dict_value(timestep_spec.observation),  # pyrefly: ignore[bad-argument-type]
    )

  def _assert_timestep_is_close(
      self, timestep: dm_env.TimeStep, expected_timestep: dm_env.TimeStep
  ) -> None:
    """Asserts that a timestep is close to an expected timestep."""
    # Check that the step type is the same.
    np.testing.assert_equal(timestep.step_type, expected_timestep.step_type)

    if isinstance(timestep.reward, Mapping):
      keys = timestep.reward.keys()
      self.assertSameElements(keys, expected_timestep.reward.keys())
      for key in keys:
        if timestep.reward[key].dtype == np.object_:
          self.assertEqual(timestep.reward[key], expected_timestep.reward[key])
        else:
          np.testing.assert_allclose(
              timestep.reward[key], expected_timestep.reward[key]
          )
    else:
      if (
          hasattr(timestep.reward, "dtype")
          and timestep.reward.dtype == np.object_
      ):
        self.assertEqual(timestep.reward, expected_timestep.reward)
      else:
        np.testing.assert_allclose(timestep.reward, expected_timestep.reward)

    if isinstance(timestep.discount, Mapping):
      keys = timestep.discount.keys()
      self.assertSameElements(keys, expected_timestep.discount.keys())
      for key in keys:
        if timestep.discount[key].dtype == np.object_:
          self.assertEqual(
              timestep.discount[key], expected_timestep.discount[key]
          )
        else:
          np.testing.assert_allclose(
              timestep.discount[key], expected_timestep.discount[key]
          )
    else:
      if (
          hasattr(timestep.discount, "dtype")
          and timestep.discount.dtype == np.object_
      ):
        self.assertEqual(timestep.discount, expected_timestep.discount)
      else:
        np.testing.assert_allclose(
            timestep.discount, expected_timestep.discount
        )

    keys = timestep.observation.keys()
    self.assertSameElements(keys, expected_timestep.observation.keys())
    for key in keys:
      if timestep.observation[key].dtype == np.object_:
        self.assertEqual(
            timestep.observation[key], expected_timestep.observation[key]
        )
      else:
        np.testing.assert_allclose(
            timestep.observation[key], expected_timestep.observation[key]
        )

  def test_get_episode_start_and_end_time_ns(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            policy_extra_spec={},
        )
    )

    # 1. Before reset
    with self.assertRaisesRegex(ValueError, "Episode has not been started"):
      logger.get_episode_start_and_end_time_ns()

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    # 2. After reset, before write (completed)
    with self.assertRaisesRegex(ValueError, "Episode has not been completed"):
      logger.get_episode_start_and_end_time_ns()

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra={}
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action, next_timestep=last_timestep, policy_extra={}
    )

    logger.write()

    # 3. After write
    time_range = logger.get_episode_start_and_end_time_ns()
    self.assertIsNotNone(time_range.start_time_ns)
    self.assertIsNotNone(time_range.end_time_ns)
    self.assertLess(time_range.start_time_ns, time_range.end_time_ns)

  def test_float64_reward_and_discount_are_not_downcast(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float64),
        discount=specs.Array(shape=(), dtype=np.float64),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )

    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            image_observation_keys=[],
            policy_extra_spec={},
        )
    )

    initial_timestep = self._generate_timestep(
        timestep_spec, dm_env.StepType.FIRST
    )
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = self._generate_timestep(
          timestep_spec, dm_env.StepType.MID
      )
      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra={}
      )

    last_timestep = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action, next_timestep=last_timestep, policy_extra={}
    )

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    timesteps_examples = mcap_proto_data.timesteps
    actions_examples = mcap_proto_data.actions
    policy_extras_examples = mcap_proto_data.policy_extra

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        timesteps_examples,
        actions_examples,
        policy_extras_examples,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    for ts in timesteps:
      self.assertEqual(ts.reward.dtype, np.float64)
      self.assertEqual(ts.discount.dtype, np.float64)

  def _get_test_jpeg_bytes(self, image_rgb: np.ndarray) -> bytes:
    """Encodes an RGB numpy array to JPEG bytes."""
    # Encode to JPEG (mimicking the C++ writer: RGB->BGR->imencode).
    test_image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    _, jpeg_buf = cv2.imencode(".jpg", test_image_bgr)
    return jpeg_buf.tobytes()

  def test_maybe_decode_image_jpeg_decodes_successfully(self):
    test_image_rgb = np.full((48, 64, 3), [255, 0, 0], dtype=np.uint8)
    jpeg_bytes = self._get_test_jpeg_bytes(test_image_rgb)
    result = mcap_parser_utils._maybe_decode_image([jpeg_bytes])
    self.assertIsNotNone(result)

  def test_maybe_decode_image_jpeg_correct_metadata(self):
    test_image_rgb = np.full((48, 64, 3), [255, 0, 0], dtype=np.uint8)
    jpeg_bytes = self._get_test_jpeg_bytes(test_image_rgb)
    result = mcap_parser_utils._maybe_decode_image([jpeg_bytes])
    assert result is not None
    self.assertEqual(result.dtype, np.uint8)
    self.assertEqual(result.shape, (48, 64, 3))

  def test_maybe_decode_image_jpeg_correct_pixel_values(self):
    test_image_rgb = np.full((48, 64, 3), [255, 0, 0], dtype=np.uint8)
    jpeg_bytes = self._get_test_jpeg_bytes(test_image_rgb)
    result = mcap_parser_utils._maybe_decode_image([jpeg_bytes])
    assert result is not None
    # Solid color survives JPEG compression well — tight tolerance.
    np.testing.assert_allclose(result[24, 32, :], [255, 0, 0], atol=5)

  @parameterized.named_parameters(
      dict(
          testcase_name="non_image_bytes",
          data=[b"\x00\x01\x02\x03"],
      ),
      dict(
          testcase_name="multi_entry_byteslist",
          # This is how non-image uint8 data is serialized — one byte per entry.
          data=[b"\xff", b"\xd8", b"\xff"],
      ),
      dict(
          testcase_name="numeric_list",
          data=[1.0, 2.0, 3.0],
      ),
  )
  def test_maybe_decode_image_returns_none(self, data):
    result = mcap_parser_utils._maybe_decode_image(data)
    self.assertIsNone(result)

  def test_maybe_decode_image_grayscale_jpeg(self):
    # Create a known grayscale test image.
    test_image_gray = np.full((48, 64), 128, dtype=np.uint8)

    # Encode to JPEG (grayscale — no color conversion needed, matching C++
    # writer behavior for 1-channel images).
    _, jpeg_buf = cv2.imencode(".jpg", test_image_gray)
    jpeg_bytes = jpeg_buf.tobytes()

    result = mcap_parser_utils._maybe_decode_image([jpeg_bytes])

    assert result is not None
    self.assertEqual(result.dtype, np.uint8)
    self.assertEqual(result.shape, (48, 64, 1))
    # Solid grayscale survives JPEG compression well.
    np.testing.assert_allclose(result[24, 32, 0], 128, atol=5)

  def test_maybe_decode_image_rgba_png_rejected(self):
    # Create a 4-channel RGBA image.
    test_image_rgba = np.full((16, 16, 4), 128, dtype=np.uint8)
    _, png_buf = cv2.imencode(".png", test_image_rgba)
    png_bytes = png_buf.tobytes()

    with self.assertRaisesRegex(ValueError, "Alpha-channel images"):
      mcap_parser_utils._maybe_decode_image([png_bytes])

  def test_maybe_decode_image_16bit_png_rejected(self):
    # Create a 16-bit grayscale image.
    test_image_16bit = np.full((16, 16), 1000, dtype=np.uint16)
    _, png_buf = cv2.imencode(".png", test_image_16bit)
    png_bytes = png_buf.tobytes()

    with self.assertRaisesRegex(ValueError, "expected uint8"):
      mcap_parser_utils._maybe_decode_image([png_bytes])

  def test_parse_and_match_spec_single_image_value(self):
    """Test _parse_and_match_spec single-value branch with JPEG image."""
    # Create a JPEG-encoded image (mimicking C++ writer output).
    test_image_rgb = np.full((48, 64, 3), [0, 255, 0], dtype=np.uint8)
    test_image_bgr = cv2.cvtColor(test_image_rgb, cv2.COLOR_RGB2BGR)
    _, jpeg_buf = cv2.imencode(".jpg", test_image_bgr)
    jpeg_bytes = jpeg_buf.tobytes()

    spec = specs.Array(shape=(48, 64, 3), dtype=np.uint8)
    # Single-value branch: one key matching the prefix exactly.
    result = mcap_parser_utils._parse_and_match_spec(
        spec, "cam", {"cam": [jpeg_bytes]}
    )

    assert isinstance(result, np.ndarray)
    self.assertEqual(result.dtype, np.uint8)
    self.assertEqual(result.shape, (48, 64, 3))
    np.testing.assert_allclose(result[24, 32, :], [0, 255, 0], atol=5)

  def test_data_with_image_observations_round_trip(self):
    """Test full write-read JPEG round-trip with image observations."""

    image_height, image_width = 48, 64
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            "cam": specs.Array(  # pyrefly: ignore[bad-assignment]
                shape=(image_height, image_width, 3), dtype=np.uint8
            ),
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=["cam"],
            policy_extra_spec={},
        )
    )

    # Use a solid blue image — survives JPEG compression cleanly.
    test_image = np.full(
        (image_height, image_width, 3), [0, 0, 255], dtype=np.uint8
    )
    expected_images = []

    # Build timesteps manually (can't use _generate_timestep for images).
    def _make_timestep(step_type):
      return dm_env.TimeStep(
          step_type=np.asarray(step_type, dtype=np.uint8),
          reward=specs_utils.valid_value_for_spec(timestep_spec.reward),
          discount=specs_utils.valid_value_for_spec(timestep_spec.discount),
          observation={
              "task_instruction": "test_instruction",
              "cam": test_image.copy(),
              _TEST_PROPRIO_KEY: specs_utils.valid_value_for_spec(
                  timestep_spec.observation[_TEST_PROPRIO_KEY]  # pyrefly: ignore[bad-argument-type, bad-index]
              ),
          },
      )

    initial_timestep = _make_timestep(dm_env.StepType.FIRST)
    expected_images.append(test_image.copy())
    logger.reset(initial_timestep)

    for _ in range(_DEFAULT_NUMBER_STEPS):
      next_timestep = _make_timestep(dm_env.StepType.MID)
      expected_images.append(test_image.copy())
      action = specs_utils.valid_value_for_spec(action_spec)
      logger.record_action_and_next_timestep(
          action=action, next_timestep=next_timestep, policy_extra={}
      )

    last_timestep = _make_timestep(dm_env.StepType.LAST)
    expected_images.append(test_image.copy())
    action = specs_utils.valid_value_for_spec(action_spec)
    logger.record_action_and_next_timestep(
        action=action, next_timestep=last_timestep, policy_extra={}
    )
    logger.write()
    logger.stop()

    # Read back via mcap_parser_utils.
    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )

    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        mcap_proto_data.timesteps,
        mcap_proto_data.actions,
        mcap_proto_data.policy_extra,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )

    # Validate decoded image observations.
    self.assertLen(timesteps, len(expected_images))
    for idx, ts in enumerate(timesteps):
      with self.subTest(timestep=idx):
        cam_obs = ts.observation["cam"]
        self.assertEqual(cam_obs.dtype, np.uint8)
        self.assertEqual(cam_obs.shape, (image_height, image_width, 3))
        # JPEG is lossy — solid colors compress well, use atol=10.
        np.testing.assert_allclose(
            cam_obs,
            expected_images[idx],
            atol=10,
            err_msg=f"Image mismatch at timestep {idx}",
        )

  def test_single_file_episode_writes_one_file_and_feature_group_label(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            single_file_episode_feature_group="test_feature_group",
        )
    )

    logger.reset(self._generate_timestep(timestep_spec, dm_env.StepType.FIRST))
    for _ in range(3):
      logger.record_action_and_next_timestep(
          action=specs_utils.valid_value_for_spec(action_spec),
          next_timestep=self._generate_timestep(
              timestep_spec, dm_env.StepType.MID
          ),
          policy_extra={},
      )
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=self._generate_timestep(
            timestep_spec, dm_env.StepType.LAST
        ),
        policy_extra={},
    )
    logger.write()
    logger.stop()

    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertLen(episode_paths, 1)

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    labels_by_key = {l.key: l.label_value for l in sessions[0].labels}
    self.assertIn(
        constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY, labels_by_key
    )
    self.assertEqual(
        labels_by_key[
            constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY
        ].string_value,
        "test_feature_group",
    )
    self.assertEqual(labels_by_key["number_of_timesteps"].number_value, 5)
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY, labels_by_key
    )

  def test_single_file_episode_flush_mid_episode_keeps_single_file(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            batch_size=2,
            single_file_episode_feature_group="test_feature_group",
        )
    )

    expected_timesteps = []
    first_ts = self._generate_timestep(timestep_spec, dm_env.StepType.FIRST)
    expected_timesteps.append(first_ts)
    logger.reset(first_ts)

    for _ in range(2):
      mid_ts = self._generate_timestep(timestep_spec, dm_env.StepType.MID)
      expected_timesteps.append(mid_ts)
      logger.record_action_and_next_timestep(
          action=specs_utils.valid_value_for_spec(action_spec),
          next_timestep=mid_ts,
          policy_extra={},
      )

    # Batch 1 has been enqueued; flush mid-episode without closing shard0.
    logger.flush()

    mid_ts = self._generate_timestep(timestep_spec, dm_env.StepType.MID)
    expected_timesteps.append(mid_ts)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=mid_ts,
        policy_extra={},
    )
    last_ts = self._generate_timestep(timestep_spec, dm_env.StepType.LAST)
    expected_timesteps.append(last_ts)
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=last_ts,
        policy_extra={},
    )

    logger.write()
    logger.stop()

    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertLen(episode_paths, 1)

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        self._episode_path.full_path,
        constants.TIMESTEP_TOPIC_NAME,
        constants.ACTION_TOPIC_NAME,
        constants.POLICY_EXTRA_TOPIC_NAME,
    )
    self.assertLen(mcap_proto_data.timesteps, len(expected_timesteps))
    timesteps, _, _ = mcap_parser_utils.parse_examples_to_dm_env_types(
        timestep_spec,
        action_spec,
        {},
        mcap_proto_data.timesteps,
        mcap_proto_data.actions,
        mcap_proto_data.policy_extra,
        constants.STEP_TYPE_KEY,
        constants.OBSERVATION_KEY_PREFIX,
        constants.REWARD_KEY,
        constants.DISCOUNT_KEY,
        constants.ACTION_KEY_PREFIX,
        constants.POLICY_EXTRA_PREFIX,
    )
    for idx, expected_ts in enumerate(expected_timesteps):
      self._assert_timestep_is_close(timesteps[idx], expected_ts)

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    labels_by_key = {l.key: l.label_value for l in sessions[0].labels}
    self.assertEqual(
        labels_by_key[
            constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY
        ].string_value,
        "test_feature_group",
    )
    self.assertEqual(labels_by_key["number_of_timesteps"].number_value, 5)

  def test_single_file_episode_overflow_sets_overflow_label(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            single_file_episode_feature_group="test_feature_group",
            single_file_episode_max_bytes=50,
        )
    )

    logger.reset(self._generate_timestep(timestep_spec, dm_env.StepType.FIRST))
    for _ in range(10):
      logger.record_action_and_next_timestep(
          action=specs_utils.valid_value_for_spec(action_spec),
          next_timestep=self._generate_timestep(
              timestep_spec, dm_env.StepType.MID
          ),
          policy_extra={},
      )
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=self._generate_timestep(
            timestep_spec, dm_env.StepType.LAST
        ),
        policy_extra={},
    )
    logger.write()
    logger.stop()

    episode_paths = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertGreater(len(episode_paths), 1)

    sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    labels_by_key = {l.key: l.label_value for l in sessions[0].labels}
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY, labels_by_key
    )
    self.assertIn(
        constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY, labels_by_key
    )
    overflow_val = labels_by_key[
        constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY
    ]
    self.assertEqual(overflow_val.WhichOneof("kind"), "bool_value")
    self.assertTrue(overflow_val.bool_value)

  def test_single_file_episode_callable_alternating_and_orchestrator_priority(
      self,
  ):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )
    single_file_dir = self.create_tempdir()
    state: dict[str, Any] = {
        "feature_group": "very_urgent_evals_v0",
        "priority": "very urgent",
    }

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            single_file_episode_output_directory=single_file_dir.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            single_file_episode_feature_group=lambda: state["feature_group"],
            metadata_config=session_metadata_lib.SessionMetadataConfig(
                orchestrator_info_provider=lambda: (
                    orchestrator_info_pb2.OrchestratorInfo(
                        robot_job_id="job_1",
                        robot_job_priority=state["priority"],
                    )
                )
            ),
        )
    )

    def _record_short_episode():
      logger.reset(
          self._generate_timestep(timestep_spec, dm_env.StepType.FIRST)
      )
      logger.record_action_and_next_timestep(
          action=specs_utils.valid_value_for_spec(action_spec),
          next_timestep=self._generate_timestep(
              timestep_spec, dm_env.StepType.LAST
          ),
          policy_extra={},
      )
      logger.write()

    # Episode 1: single-file episode.
    _record_short_episode()
    # Episode 2: standard episode (callable returns None).
    state["feature_group"] = None
    state["priority"] = "normal"
    _record_short_episode()
    # Episode 3: single-file episode again with whitespace-padded feature group.
    state["feature_group"] = "  urgent_fg_v2  "
    state["priority"] = "very urgent"
    _record_short_episode()
    logger.stop()

    single_file_mcaps = glob.glob(
        os.path.join(single_file_dir.full_path, "*", "*", "*", "*.mcap")
    )
    standard_mcaps = glob.glob(
        os.path.join(self._episode_path.full_path, "*", "*", "*", "*.mcap")
    )
    self.assertLen(single_file_mcaps, 2)
    self.assertLen(standard_mcaps, 1)

    single_file_sessions = mcap_parser_utils.read_session_proto_data(
        single_file_dir.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(single_file_sessions, 2)
    seen_fgs = set()
    for session in single_file_sessions:
      labels = {l.key: l.label_value for l in session.labels}
      seen_fgs.add(
          labels[
              constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY
          ].string_value
      )
      self.assertEqual(
          session.orchestrator_info.robot_job_priority,
          "very urgent",
      )
    self.assertEqual(seen_fgs, {"very_urgent_evals_v0", "urgent_fg_v2"})

    standard_sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(standard_sessions, 1)
    std_labels = {l.key: l.label_value for l in standard_sessions[0].labels}
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY, std_labels
    )
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY, std_labels
    )
    self.assertEqual(
        standard_sessions[0].orchestrator_info.robot_job_priority,
        "normal",
    )

  def test_single_file_episode_callable_exception_falls_back_to_standard(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )
    single_file_dir = self.create_tempdir()

    def _raising_callable() -> str | None:
      raise RuntimeError("transient orchestrator lookup error")

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            single_file_episode_output_directory=single_file_dir.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            single_file_episode_feature_group=_raising_callable,
        )
    )
    logger.reset(self._generate_timestep(timestep_spec, dm_env.StepType.FIRST))
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=self._generate_timestep(
            timestep_spec, dm_env.StepType.LAST
        ),
        policy_extra={},
    )
    logger.write()
    logger.stop()

    self.assertEmpty(
        glob.glob(
            os.path.join(single_file_dir.full_path, "*", "*", "*", "*.mcap")
        )
    )
    standard_sessions = mcap_parser_utils.read_session_proto_data(
        self._episode_path.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(standard_sessions, 1)
    std_labels = {l.key: l.label_value for l in standard_sessions[0].labels}
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY, std_labels
    )

  def test_single_file_episode_callable_overflow_sets_overflow_label(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(5,),
        dtype=np.float32,
        minimum=np.array([-1.0, -2.0, -1.0, -2.0, 0.0], dtype=np.float32),
        maximum=np.array([1.0, 1.0, 2.0, 3.0, 1.0], dtype=np.float32),
    )
    single_file_dir = self.create_tempdir()

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id=_TEST_AGENT_ID,
            task_id=_TEST_TASK_ID,
            output_directory=self._episode_path.full_path,
            single_file_episode_output_directory=single_file_dir.full_path,
            action_spec=action_spec,
            timestep_spec=timestep_spec,
            image_observation_keys=[],
            proprioceptive_observation_keys=[_TEST_PROPRIO_KEY],
            policy_extra_spec={},
            single_file_episode_feature_group=lambda: "test_feature_group",
            single_file_episode_max_bytes=50,
        )
    )
    logger.reset(self._generate_timestep(timestep_spec, dm_env.StepType.FIRST))
    for _ in range(10):
      logger.record_action_and_next_timestep(
          action=specs_utils.valid_value_for_spec(action_spec),
          next_timestep=self._generate_timestep(
              timestep_spec, dm_env.StepType.MID
          ),
          policy_extra={},
      )
    logger.record_action_and_next_timestep(
        action=specs_utils.valid_value_for_spec(action_spec),
        next_timestep=self._generate_timestep(
            timestep_spec, dm_env.StepType.LAST
        ),
        policy_extra={},
    )
    logger.write()
    logger.stop()

    sessions = mcap_parser_utils.read_session_proto_data(
        single_file_dir.full_path, constants.SESSION_TOPIC_NAME
    )
    self.assertLen(sessions, 1)
    labels_by_key = {l.key: l.label_value for l in sessions[0].labels}
    self.assertNotIn(
        constants.SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY, labels_by_key
    )
    self.assertTrue(
        labels_by_key[
            constants.SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY
        ].bool_value
    )


class EpisodicLoggerConfigSanitizationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="strips_whitespace_from_task_id",
          agent_id="clean_agent",
          task_id=" test_task ",
          expected_agent_id="clean_agent",
          expected_task_id="test_task",
      ),
      dict(
          testcase_name="strips_whitespace_from_agent_id",
          agent_id=" test_agent ",
          task_id="clean_task",
          expected_agent_id="test_agent",
          expected_task_id="clean_task",
      ),
      dict(
          testcase_name="no_change_for_clean_ids",
          agent_id="clean_agent",
          task_id="clean_task",
          expected_agent_id="clean_agent",
          expected_task_id="clean_task",
      ),
  )
  def test_config_whitespace_stripping(
      self, agent_id, task_id, expected_agent_id, expected_task_id
  ):
    config = episodic_logger.EpisodicLoggerConfig(
        agent_id=agent_id,
        task_id=task_id,
        output_directory="/tmp/test",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=gdmr_types.TimeStepSpec(
            step_type=gdmr_types.STEP_TYPE_SPEC,
            reward=specs.Array(shape=(), dtype=np.float32),
            discount=specs.Array(shape=(), dtype=np.float32),
            observation={  # pyrefly: ignore[bad-argument-type]
                "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            },
        ),
        action_spec=specs.BoundedArray(
            shape=(1,),
            dtype=np.float32,
            minimum=-1.0,
            maximum=1.0,
        ),
        policy_extra_spec={},
    )
    self.assertEqual(config.agent_id, expected_agent_id)
    self.assertEqual(config.task_id, expected_task_id)

  def test_set_task_id_strips_whitespace(self):
    config = episodic_logger.EpisodicLoggerConfig(
        agent_id="test_agent",
        task_id="initial_task",
        output_directory="/tmp/test",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=gdmr_types.TimeStepSpec(
            step_type=gdmr_types.STEP_TYPE_SPEC,
            reward=specs.Array(shape=(), dtype=np.float32),
            discount=specs.Array(shape=(), dtype=np.float32),
            observation={  # pyrefly: ignore[bad-argument-type]
                "task_instruction": specs.StringArray(shape=(), name="task_instruction"),  # pyrefly: ignore[bad-assignment]
            },
        ),
        action_spec=specs.BoundedArray(
            shape=(1,),
            dtype=np.float32,
            minimum=-1.0,
            maximum=1.0,
        ),
        policy_extra_spec={},
    )
    logger = episodic_logger.EpisodicLogger.create(config)
    logger.set_task_id(" new_task ")
    self.assertEqual(logger._task_id, "new_task")
    logger.stop()

  def test_single_file_episode_config_defaults_and_whitespace(self):
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "task_instruction": specs.StringArray(
                shape=(), name="task_instruction"
            ),  # pyrefly: ignore[bad-assignment]
        },
    )
    action_spec = specs.BoundedArray(
        shape=(1,), dtype=np.float32, minimum=-1.0, maximum=1.0
    )

    regular_config = episodic_logger.EpisodicLoggerConfig(
        agent_id="test_agent",
        task_id="test_task",
        output_directory="/tmp/test",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=timestep_spec,
        action_spec=action_spec,
        policy_extra_spec={},
    )
    self.assertIsNone(regular_config.file_shard_size_limit_bytes)

    single_file_config = episodic_logger.EpisodicLoggerConfig(
        agent_id="test_agent",
        task_id="test_task",
        output_directory="/tmp/test",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=timestep_spec,
        action_spec=action_spec,
        policy_extra_spec={},
        single_file_episode_feature_group="  test_fg  ",
    )
    self.assertEqual(
        single_file_config.single_file_episode_feature_group, "test_fg"
    )
    self.assertIsNone(single_file_config.file_shard_size_limit_bytes)

    callable_config = episodic_logger.EpisodicLoggerConfig(
        agent_id="test_agent",
        task_id="test_task",
        output_directory="/tmp/test",
        single_file_episode_output_directory="  /tmp/single_file  ",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=timestep_spec,
        action_spec=action_spec,
        policy_extra_spec={},
        single_file_episode_feature_group=lambda: "test_fg",
    )
    self.assertEqual(
        callable_config.single_file_episode_output_directory,
        "/tmp/single_file",
    )
    self.assertIsNone(callable_config.file_shard_size_limit_bytes)

  @parameterized.named_parameters(
      dict(
          testcase_name="explicit_shard_limit_custom",
          feature_group="test_fg",
          shard_limit=1024,
          max_bytes=constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
      ),
      dict(
          testcase_name="explicit_shard_limit_equal_to_default",
          feature_group="test_fg",
          shard_limit=constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
          max_bytes=constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
      ),
      dict(
          testcase_name="empty_feature_group",
          feature_group="",
          shard_limit=None,
          max_bytes=constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
      ),
      dict(
          testcase_name="whitespace_only_feature_group",
          feature_group="   ",
          shard_limit=None,
          max_bytes=constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
      ),
      dict(
          testcase_name="non_positive_max_bytes",
          feature_group="test_fg",
          shard_limit=None,
          max_bytes=0,
      ),
      dict(
          testcase_name="explicit_shard_limit_with_callable",
          feature_group=lambda: "test_fg",
          shard_limit=1024,
          max_bytes=constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
      ),
  )
  def test_single_file_episode_invalid_config_raises(
      self, feature_group, shard_limit, max_bytes
  ):
    kwargs: dict[str, Any] = dict(
        agent_id="test_agent",
        task_id="test_task",
        output_directory="/tmp/test",
        image_observation_keys=[],
        proprioceptive_observation_keys=[],
        timestep_spec=gdmr_types.TimeStepSpec(
            step_type=gdmr_types.STEP_TYPE_SPEC,
            reward=specs.Array(shape=(), dtype=np.float32),
            discount=specs.Array(shape=(), dtype=np.float32),
            observation={  # pyrefly: ignore[bad-argument-type]
                "task_instruction": specs.StringArray(
                    shape=(), name="task_instruction"
                ),  # pyrefly: ignore[bad-assignment]
            },
        ),
        action_spec=specs.BoundedArray(
            shape=(1,), dtype=np.float32, minimum=-1.0, maximum=1.0
        ),
        policy_extra_spec={},
        single_file_episode_feature_group=feature_group,
        single_file_episode_max_bytes=max_bytes,
    )
    if shard_limit is not None:
      kwargs["file_shard_size_limit_bytes"] = shard_limit

    config = episodic_logger.EpisodicLoggerConfig(**kwargs)
    with self.assertRaises(ValueError):
      episodic_logger.EpisodicLogger.create(config)


class EpisodicLoggerMockTest(unittest.TestCase):

  @mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
  @mock.patch.object(log_writer, "create_log_writer", autospec=True)
  @mock.patch.object(
      episodic_logger,
      "_validate_metadata",
      autospec=True,
  )
  def test_setup_configs_passed_to_session_manager(
      self,
      mock_validate_metadata,
      mock_create_log_writer,
      mock_session_manager_cls,
  ):
    """Tests if setup_configs are correctly passed to add_setup_config."""
    mock_session_manager = mock_session_manager_cls.return_value
    mock_writer = mock_create_log_writer.return_value

    setup_configs = {
        "robot_config": struct_pb2.Value(string_value="panda_v1"),
        "environment_settings": struct_pb2.Value(number_value=2.5),
        "calibration_data": struct_pb2.Value(bool_value=True),
    }

    dummy_spec = mock.MagicMock()
    mock_timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    mock_action_spec = dummy_spec
    mock_policy_extra_spec = {"extra": dummy_spec}

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=mock_action_spec,
            policy_extra_spec=mock_policy_extra_spec,
            setup_configs=setup_configs,
        )
    )
    logger._episode_uuid = "test-uuid-123"
    logger._last_timestep_publish_time_ns = 987654321
    logger._write_session()

    expected_calls = [
        mock.call("robot_config", struct_pb2.Value(string_value="panda_v1")),
        mock.call("environment_settings", struct_pb2.Value(number_value=2.5)),
        mock.call("calibration_data", struct_pb2.Value(bool_value=True)),
    ]
    mock_session_manager.add_setup_config.assert_has_calls(
        expected_calls, any_order=True
    )
    self.assertEqual(mock_session_manager.add_setup_config.call_count, 3)

    # Verify other interactions within _write_session
    mock_session_manager.stop_session.assert_called_once_with(
        stop_timestamp_nsec=987654321
    )
    mock_writer.enqueue_session_data.assert_called_once()
    mock_validate_metadata.assert_called_once()

  @mock.patch.object(
      episodic_logger,
      "_validate_metadata",
      autospec=True,
  )
  @mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
  @mock.patch.object(log_writer, "create_log_writer", autospec=True)
  @mock.patch.object(
      episodic_logger.EpisodicLogger, "_write_batch", autospec=True
  )
  def test_write_triggers_setup_configs(
      self,
      mock_write_batch,
      mock_create_log_writer,
      mock_session_manager_cls,
      mock_validate_metadata,
  ):
    mock_session_manager = mock_session_manager_cls.return_value
    mock_writer = mock_create_log_writer.return_value
    setup_configs = {"another_config": struct_pb2.Value(bool_value=True)}

    dummy_spec = mock.MagicMock()
    mock_timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
            "feature1": specs.Array(shape=(4,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "feature2": specs.Array(shape=(3,), dtype=np.int32),  # pyrefly: ignore[bad-assignment]
            "feature3": specs.Array(shape=(), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
            _TEST_PROPRIO_KEY: specs.Array(shape=(14,), dtype=np.float64),  # pyrefly: ignore[bad-assignment]
        },
    )
    mock_action_spec = dummy_spec
    mock_policy_extra_spec = {"extra": dummy_spec}

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=mock_action_spec,
            policy_extra_spec=mock_policy_extra_spec,
            setup_configs=setup_configs,
        )
    )

    # Set up logger state so write() calls _write_session
    logger._is_recording = True
    logger._current_episode_step = 2
    logger._episode_uuid = "test-write-uuid"
    logger._last_timestep_publish_time_ns = 999

    logger.write()

    mock_session_manager.add_setup_config.assert_called_once_with(
        "another_config", struct_pb2.Value(bool_value=True)
    )
    mock_validate_metadata.assert_called_once()
    mock_write_batch.assert_called_once_with(logger, last_batch=True)
    mock_writer.finalize_episode.assert_called_once_with("test-write-uuid")

  @mock.patch.object(
      episodic_logger,
      "_validate_metadata",
      autospec=True,
  )
  @mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
  @mock.patch.object(log_writer, "create_log_writer", autospec=True)
  def test_single_file_episode_passes_max_bytes_and_flushes_in_place(
      self,
      mock_create_log_writer,
      mock_session_manager_cls,
      mock_validate_metadata,
  ):
    del mock_session_manager_cls, mock_validate_metadata
    mock_writer = mock_create_log_writer.return_value

    dummy_spec = mock.MagicMock()
    mock_timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
        },
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=dummy_spec,
            policy_extra_spec={},
            single_file_episode_feature_group="test_fg",
            single_file_episode_max_bytes=123456,
        )
    )

    mock_create_log_writer.assert_called_once()
    writer_config = mock_create_log_writer.call_args.kwargs["config"]
    self.assertEqual(
        writer_config.mcap_file_config.file_shard_size_limit_bytes, 123456
    )

    logger.flush()
    mock_writer.flush.assert_called_once_with()
    mock_writer.stop.assert_not_called()
    mock_writer.start.assert_not_called()

  @mock.patch.object(
      episodic_logger,
      "_validate_metadata",
      autospec=True,
  )
  @mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
  @mock.patch.object(log_writer, "create_log_writer", autospec=True)
  def test_file_shard_size_limit_resolved_on_writer_config(
      self,
      mock_create_log_writer,
      mock_session_manager_cls,
      mock_validate_metadata,
  ):
    del mock_session_manager_cls, mock_validate_metadata
    dummy_spec = mock.MagicMock()
    mock_timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
        },
    )

    episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=dummy_spec,
            policy_extra_spec={},
        )
    )
    default_writer_config = mock_create_log_writer.call_args.kwargs["config"]
    self.assertEqual(
        default_writer_config.mcap_file_config.file_shard_size_limit_bytes,
        constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
    )

    episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=dummy_spec,
            policy_extra_spec={},
            file_shard_size_limit_bytes=654321,
        )
    )
    explicit_writer_config = mock_create_log_writer.call_args.kwargs["config"]
    self.assertEqual(
        explicit_writer_config.mcap_file_config.file_shard_size_limit_bytes,
        654321,
    )

    episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/logs",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=dummy_spec,
            policy_extra_spec={},
            single_file_episode_feature_group="test_fg",
        )
    )
    sf_writer_config = mock_create_log_writer.call_args.kwargs["config"]
    self.assertEqual(
        sf_writer_config.mcap_file_config.file_shard_size_limit_bytes,
        constants.DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES,
    )

  @mock.patch.object(
      episodic_logger,
      "_validate_metadata",
      autospec=True,
  )
  @mock.patch.object(session_manager_lib, "SessionManager", autospec=True)
  @mock.patch.object(log_writer, "create_log_writer", autospec=True)
  def test_callable_single_file_episode_flush_and_stop_cover_both_writers(
      self,
      mock_create_log_writer,
      mock_session_manager_cls,
      mock_validate_metadata,
  ):
    del mock_validate_metadata
    mock_session_manager = mock_session_manager_cls.return_value
    mock_session_manager.session_started = False
    standard_writer = mock.create_autospec(log_writer.LogWriter, instance=True)
    single_file_writer = mock.create_autospec(
        log_writer.LogWriter, instance=True
    )
    mock_create_log_writer.side_effect = [standard_writer, single_file_writer]

    dummy_spec = mock.MagicMock()
    mock_timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "instruction": specs.StringArray(shape=(), name="instruction"),  # pyrefly: ignore[bad-assignment]
        },
    )

    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory="/tmp/standard",
            single_file_episode_output_directory="/tmp/single_file",
            image_observation_keys=[],
            proprioceptive_observation_keys=[],
            timestep_spec=mock_timestep_spec,
            action_spec=dummy_spec,
            policy_extra_spec={},
            single_file_episode_feature_group=lambda: "very_urgent_evals_v0",
            single_file_episode_max_bytes=654321,
        )
    )
    self.assertEqual(mock_create_log_writer.call_count, 1)
    std_cfg = mock_create_log_writer.call_args_list[0].kwargs["config"]
    self.assertEqual(std_cfg.mcap_file_config.output_dir, "/tmp/standard")
    self.assertEqual(
        std_cfg.mcap_file_config.file_shard_size_limit_bytes,
        constants.DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES,
    )

    logger.reset(
        dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST,
            reward=np.float32(0.0),
            discount=np.float32(1.0),
            observation={"instruction": np.array("pick up")},
        )
    )
    self.assertEqual(mock_create_log_writer.call_count, 2)
    sf_cfg = mock_create_log_writer.call_args_list[1].kwargs["config"]
    self.assertEqual(sf_cfg.mcap_file_config.output_dir, "/tmp/single_file")
    self.assertEqual(
        sf_cfg.mcap_file_config.file_shard_size_limit_bytes, 654321
    )

    logger.flush()
    single_file_writer.flush.assert_called_once_with()
    standard_writer.stop.assert_called_once_with()
    standard_writer.start.assert_called_once_with()

    logger.stop()
    self.assertEqual(standard_writer.stop.call_count, 2)
    single_file_writer.stop.assert_called_once_with()

if __name__ == "__main__":
  absltest.main()
