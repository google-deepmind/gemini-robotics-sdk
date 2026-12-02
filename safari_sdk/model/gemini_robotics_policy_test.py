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

import threading
import time
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np

from safari_sdk.model import additional_observations_provider
from safari_sdk.model import constants
from safari_sdk.model import gemini_robotics_policy
from safari_sdk.model import model_interface as model_interface_lib
from safari_sdk.model import remote_model_interface

FLAGS = flags.FLAGS
FLAGS.mark_as_parsed()


class GeminiRoboticsPolicyTest(parameterized.TestCase):

  def test_raise_error_if_step_spec_not_called(self):

    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_task_instruction",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    with self.assertRaises(ValueError):
      policy.initial_state()

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_task_instruction_key",
          timestep_spec=gdmr_types.TimeStepSpec(
              step_type=gdmr_types.STEP_TYPE_SPEC,
              reward={},
              discount={},
              observation={  # pyrefly: ignore[bad-argument-type]
                  "test_camera_1": specs.Array(  # pyrefly: ignore[bad-assignment]
                      shape=(100, 100, 3), dtype=np.uint8
                  ),
                  "test_camera_2": specs.Array(  # pyrefly: ignore[bad-assignment]
                      shape=(200, 200, 1), dtype=np.uint8
                  ),
                  "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
                  "test_joint_2": specs.Array(shape=(3,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
              },
          ),
      ),
      dict(
          testcase_name="missing_image_observation_key",
          timestep_spec=gdmr_types.TimeStepSpec(
              step_type=gdmr_types.STEP_TYPE_SPEC,
              reward={},
              discount={},
              observation={  # pyrefly: ignore[bad-argument-type]
                  "test_camera_1": specs.Array(  # pyrefly: ignore[bad-assignment]
                      shape=(100, 100, 3), dtype=np.uint8
                  ),
                  "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
                  "test_joint_2": specs.Array(shape=(3,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
                  "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
              },
          ),
      ),
      dict(
          testcase_name="missing_proprioceptive_observation_key",
          timestep_spec=gdmr_types.TimeStepSpec(
              step_type=gdmr_types.STEP_TYPE_SPEC,
              reward={},
              discount={},
              observation={  # pyrefly: ignore[bad-argument-type]
                  "test_camera_1": specs.Array(  # pyrefly: ignore[bad-assignment]
                      shape=(100, 100, 3), dtype=np.uint8
                  ),
                  "test_camera_2": specs.Array(  # pyrefly: ignore[bad-assignment]
                      shape=(200, 200, 1), dtype=np.uint8
                  ),
                  "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
                  "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
              },
          ),
      ),
  )
  def test_spec_validates_timestep_spec(
      self, timestep_spec: gdmr_types.TimeStepSpec
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1", "test_camera_2"),
        proprioceptive_observation_keys=("test_joint_1", "test_joint_2"),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    # Action is size 2, with chunk of size 3.
    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]
    )

    with self.assertRaises(ValueError):
      policy.step_spec(timestep_spec)

  def test_step_spec(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    # Action is size 2, with chunk of size 3.
    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    step_spec = policy.step_spec(timestep_spec)
    (action_spec, extra_output_spec), policy_state_spec = step_spec
    self.assertEqual(
        action_spec,
        gdmr_types.UnboundedArraySpec(shape=(2,), dtype=np.float32),
    )
    self.assertEqual(
        extra_output_spec,
        {
            "inference_total_ms": specs.Array(shape=(), dtype=np.float32),
            "remote_inference_ms": specs.Array(shape=(), dtype=np.float32),
            "client_wire_transit_ms": specs.Array(shape=(), dtype=np.float32),
            "client_processing_ms": specs.Array(shape=(), dtype=np.float32),
            "client_image_encode_ms": specs.Array(shape=(), dtype=np.float32),
            "server_ping_ms": specs.Array(shape=(), dtype=np.float32),
            "network_overhead_ms": specs.Array(shape=(), dtype=np.float32),
            "inference_sent": specs.Array(shape=(), dtype=np.uint8),
            "actions_left": specs.Array(shape=(), dtype=np.int32),
            "action_chunk": specs.Array(shape=(3, 2), dtype=np.float32),
        },
    )
    self.assertEqual(policy_state_spec, specs.Array(shape=(), dtype=np.float32))

  def test_two_policies_with_different_action_shapes_are_isolated(self):
    model_interface_1 = mock.create_autospec(model_interface_lib.ModelInterface)
    model_interface_2 = mock.create_autospec(model_interface_lib.ModelInterface)

    policy_1 = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id_1",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface_1,
    )

    policy_2 = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id_2",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface_2,
    )

    # Model 1 produces 3x2 actions
    model_interface_1.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32
    )
    # Model 2 produces 5x4 actions
    model_interface_2.query_model.return_value = np.zeros(
        (5, 4), dtype=np.float32
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    (_, extra_spec_1), _ = policy_1.step_spec(timestep_spec)
    (_, extra_spec_2), _ = policy_2.step_spec(timestep_spec)

    # Verify each policy took on the shape of its respective model
    self.assertEqual(extra_spec_1["action_chunk"].shape, (3, 2))  # pyrefly: ignore[bad-index, missing-attribute]
    self.assertEqual(extra_spec_2["action_chunk"].shape, (5, 4))  # pyrefly: ignore[bad-index, missing-attribute]

    # Prove dictionaries are isolated and not leaking into one another
    self.assertNotEqual(
        extra_spec_1["action_chunk"].shape,  # pyrefly: ignore[bad-index]
        extra_spec_2["action_chunk"].shape,  # pyrefly: ignore[bad-index]
    )

  def test_step_spec_with_float64_dtype(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float64
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    step_spec = policy.step_spec(timestep_spec)
    (action_spec, _), _ = step_spec
    self.assertEqual(
        action_spec,
        gdmr_types.UnboundedArraySpec(shape=(2,), dtype=np.float64),
    )

  def test_step_spec_with_additional_observations(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    mock_provider_1 = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider_1.get_additional_observations_spec.return_value = {
        "additional_obs_1": specs.Array(shape=(1,), dtype=np.float32)
    }
    mock_provider_2 = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider_2.get_additional_observations_spec.return_value = {
        "additional_obs_2": specs.StringArray(shape=())
    }

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        additional_observations_providers=[mock_provider_1, mock_provider_2],
        model_interface=model_interface,
    )

    # Action is size 2, with chunk of size 3.
    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)

    timestep_spec_after_call = policy._timestep_spec
    self.assertIsNotNone(timestep_spec_after_call)
    self.assertIn("additional_obs_1", timestep_spec_after_call.observation)  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(
        timestep_spec_after_call.observation["additional_obs_1"],  # pyrefly: ignore[bad-index]
        specs.Array(shape=(1,), dtype=np.float32),
    )
    self.assertIn("additional_obs_2", timestep_spec_after_call.observation)  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(
        timestep_spec_after_call.observation["additional_obs_2"],  # pyrefly: ignore[bad-index]
        specs.StringArray(shape=()),
    )

  def test_step_with_additional_observations_provider(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    mock_provider_1 = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider_1.get_additional_observations_spec.return_value = {
        "additional_obs_1": specs.Array(shape=(1,), dtype=np.float32)
    }
    mock_provider_1.get_additional_observations.return_value = {
        "additional_obs_1": np.array([42.0], dtype=np.float32)
    }
    mock_provider_2 = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider_2.get_additional_observations_spec.return_value = {
        "additional_obs_2": specs.StringArray(shape=())
    }
    mock_provider_2.get_additional_observations.return_value = {
        "additional_obs_2": np.array("hello", dtype=np.str_)
    }

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        additional_observations_providers=[mock_provider_1, mock_provider_2],
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([[1.0], [2.0], [3.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()
    mock_provider_1.reset.assert_called_once()
    mock_provider_2.reset.assert_called_once()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    # Spy on _query_model to check that the observation is updated.
    with mock.patch.object(
        policy, "_query_model", wraps=policy._query_model
    ) as mock_query_model:
      timestep = dm_env.transition(
          reward=0.0, discount=1.0, observation=observation
      )
      # First step, should trigger a query.
      (action, unused_extra), _ = policy.step(
          timestep,
          policy_state,
      )

      mock_provider_1.get_additional_observations.assert_called_once()
      # The first argument to get_additional_observations is the timestep,
      # and the second is should_replan, which is True on the first step.
      called_timestep, should_replan = (
          mock_provider_1.get_additional_observations.call_args[0]
      )
      self.assertEqual(called_timestep, timestep)
      self.assertTrue(should_replan)

      mock_provider_2.get_additional_observations.assert_called_once()
      called_timestep, should_replan = (
          mock_provider_2.get_additional_observations.call_args[0]
      )
      self.assertEqual(called_timestep, timestep)
      self.assertTrue(should_replan)

      mock_query_model.assert_called_once()
      observation_to_model = mock_query_model.call_args[0][0]

      self.assertIn("additional_obs_1", observation_to_model)
      np.testing.assert_array_equal(
          observation_to_model["additional_obs_1"], np.array([42.0])
      )
      self.assertIn("additional_obs_2", observation_to_model)
      np.testing.assert_array_equal(
          observation_to_model["additional_obs_2"],
          np.array("hello", dtype=np.str_),
      )

    self.assertEqual(action, [1.0])

  def test_step_policy(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([[1.0], [2.0], [3.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    # This resets the count of calls to query_model.
    model_interface.query_model.reset_mock()

    # First step, should trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    model_interface.query_model.assert_called_once()
    call_args, _ = model_interface.query_model.call_args
    model_observation = call_args[0]

    np.testing.assert_equal(model_observation, observation)
    np.testing.assert_equal(action, [1.0])
    # Verify extra contains latency data (sentinel values since mock doesn't
    # set them)
    self.assertIn("inference_total_ms", extra)
    self.assertGreaterEqual(extra["inference_total_ms"], 0.0)  # pyrefly: ignore[bad-index, no-matching-overload]
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(2, dtype=np.int32))  # pyrefly: ignore[bad-index]

    model_interface.query_model.reset_mock()

    # Second step, should not trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [2.0])
    model_interface.query_model.assert_not_called()
    # Verify extra contains sentinel values on non-inference step
    np.testing.assert_equal(
        extra["inference_total_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(1, dtype=np.int32))  # pyrefly: ignore[bad-index]

    # Third step, should not trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [3.0])
    model_interface.query_model.assert_not_called()
    # Verify extra contains sentinel values on non-inference step
    np.testing.assert_equal(
        extra["inference_total_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(0, dtype=np.int32))  # pyrefly: ignore[bad-index]

    # Fourth step, should trigger a query.
    (action, extra), unused_policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [1.0])
    model_interface.query_model.assert_called_once()
    self.assertGreaterEqual(extra["inference_total_ms"], 0.0)  # pyrefly: ignore[bad-index, no-matching-overload]
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(2, dtype=np.int32))  # pyrefly: ignore[bad-index]

  def test_step_async_policy(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        model_interface=model_interface,
    )

    # Action is size 2, with chunk of size 3.
    model_interface.query_model.return_value = np.array([[1.0], [2.0], [3.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    model_interface.query_model.reset_mock()

    # First step, should trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    model_interface.query_model.assert_called_once()
    call_args, _ = model_interface.query_model.call_args
    model_observation = call_args[0]

    np.testing.assert_equal(model_observation, observation)

    np.testing.assert_equal(action, [1.0])
    # Verify extra contains latency data
    self.assertIn("inference_total_ms", extra)
    self.assertGreaterEqual(extra["inference_total_ms"], 0.0)  # pyrefly: ignore[bad-index, no-matching-overload]
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(2, dtype=np.int32))  # pyrefly: ignore[bad-index]
    model_interface.query_model.reset_mock()

    # Second step, should not trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [2.0])
    model_interface.query_model.assert_not_called()
    # Verify extra contains sentinel values on non-inference step
    np.testing.assert_equal(
        extra["inference_total_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(1, dtype=np.int32))  # pyrefly: ignore[bad-index]

    # Third step, should not trigger a query.
    (action, extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [3.0])
    model_interface.query_model.assert_not_called()
    np.testing.assert_equal(
        extra["inference_total_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(0, dtype=np.int32))  # pyrefly: ignore[bad-index]

    # Fourth step, should trigger a query.
    (action, extra), unused_policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [1.0])
    model_interface.query_model.assert_called_once()
    self.assertGreaterEqual(extra["inference_total_ms"], 0.0)  # pyrefly: ignore[bad-index, no-matching-overload]
    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(-1.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(2, dtype=np.int32))  # pyrefly: ignore[bad-index]

  def test_async_policy_increases_action_stall_count(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=1,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        model_interface=model_interface,
    )

    # Action is size 1, with chunk of size 1.
    model_interface.query_model.return_value = np.array([[1.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    model_interface.query_model.reset_mock()

    # First step, should trigger a query, not increase action_stall_count.
    policy.step(
        dm_env.restart(observation=observation),
        policy_state,
    )
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)

    # Second step, should trigger a query and increase action_stall_count.
    policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(policy.episode_statistics.action_stall_count, 1)

  def test_step_async_future_done(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array(
        [[1.0], [2.0], [3.0], [4.0], [5.0]]
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    model_interface.query_model.reset_mock()

    # Step 1: Triggers initial query and consumes one action.
    policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    # Step 2: actions_left = 4. 5 - 4 = 1 < 2. No replan. Consumes 1 action.
    policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    # Step 3: actions_left = 3. 5 - 3 = 2 >= 2. Triggers replan (async).
    # Consumes 1 action.
    policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    self.assertIsNotNone(policy._future)
    assert policy._future is not None
    # Wait for the future to complete.
    policy._future.result()

    # Step 4: Now self._future is done. Should hit line 436.
    policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    self.assertIsNone(policy._future)

  def test_step_async_hold_last_conditioning_action(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=1,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        hold_last_conditioning_action=True,
        model_interface=model_interface,
    )

    # Action chunk is size 5.
    actions_1 = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    # actions_2 starts with the conditioning actions from actions_1:
    # [2.0], [3.0]
    actions_2 = np.array([[2.0], [3.0], [30.0], [40.0], [50.0]])

    query_called_event = threading.Event()
    query_proceed_event = threading.Event()

    call_count = 0

    def query_model_side_effect(_):
      nonlocal call_count
      call_count += 1
      if call_count <= 2:
        return actions_1
      else:
        query_called_event.set()
        query_proceed_event.wait()
        return actions_2

    model_interface.query_model.side_effect = query_model_side_effect

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    # Step 1: Initial query. Consumes [1.0].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [1.0])

    # Step 2: Triggers async query. Consumes [2.0].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [2.0])

    # Verify query was called and is pending.
    self.assertTrue(query_called_event.wait(timeout=5))
    future = policy._future
    self.assertIsNotNone(future)
    assert future is not None
    self.assertFalse(future.done())

    # Step 3: Future still pending. 1 < L (2). Consumes [3.0].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [3.0])

    # Step 4: Future still pending. 2 >= L (2). Quasi-async triggers. Returns
    # [3.0].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [3.0])

    # Step 5: Future still pending. 3 >= L (2). Quasi-async triggers. Returns
    # [3.0].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [3.0])

    # Allow query to proceed.
    query_proceed_event.set()
    future = policy._future
    self.assertIsNotNone(future)
    assert future is not None
    future.result()

    # Step 6: Future is done. Transition to new chunk.
    # We executed 2 conditioning actions [2.0], [3.0] before holding.
    # The hold steps should not increment the count of executed actions.
    # Therefore, we should transition to the new chunk at index 2 (after the
    # conditioning actions).
    # Returns actions_2[2] = [30.0].
    (action, _), _ = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    self.assertEqual(action, [30.0])

  def test_get_latency_statistics_with_valid_metrics(self):
    model_interface = mock.create_autospec(
        remote_model_interface.RemoteModelInterface
    )
    model_interface.last_remote_inference_time_ms = 100.0
    model_interface.last_network_overhead_ms = 50.0
    model_interface.last_wire_transit_ms = 15.0
    model_interface.last_client_processing_ms = 35.0
    model_interface.last_client_image_encode_ms = 20.0
    model_interface.server_ping_ms = 8.0

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([[1.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)

    policy_state = policy.initial_state()
    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array("test", dtype=np.object_),
    }

    (_, extra), _ = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )

    np.testing.assert_equal(
        extra["remote_inference_ms"], np.array(100.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["network_overhead_ms"], np.array(50.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["client_wire_transit_ms"], np.array(15.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["client_processing_ms"], np.array(35.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["client_image_encode_ms"], np.array(20.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(
        extra["server_ping_ms"], np.array(8.0, dtype=np.float32)  # pyrefly: ignore[bad-index]
    )

  def test_model_action_not_2d_raises_error(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([1.0, 2.0])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    with self.assertRaisesRegex(
        ValueError,
        "Action returned by the model must be a 2D array",
    ):
      policy.step_spec(timestep_spec)

  @parameterized.named_parameters(
      (
          "action_conditioning_chunk_length_none",
          None,
          [[2.0], [3.0], [4.0], [5.0]],
      ),
      (
          "action_conditioning_chunk_length_smaller_than_actions_left",
          1,
          [[2.0]],
      ),
  )
  def test_step_async_policy_with_action_conditioning_chunk_length(
      self, action_conditioning_chunk_length, expected_conditioning_chunk
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=1,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=action_conditioning_chunk_length,
        model_interface=model_interface,
    )

    # Action chunk is size 5.
    actions = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    model_interface.query_model.return_value = actions

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    model_interface.query_model.reset_mock()

    # First step.
    # Buffer is empty.
    # Should call query_model.
    # Returns [1, 2, 3, 4, 5].
    # Consumes [1]. Buffer: [2, 3, 4, 5].
    (action, unused_extra), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    model_interface.query_model.assert_called_once()
    call_args, _ = model_interface.query_model.call_args
    model_observation = call_args[0]
    np.testing.assert_equal(model_observation, observation)
    np.testing.assert_equal(action, [1.0])
    model_interface.query_model.reset_mock()

    # Second step.
    # Buffer: [2, 3, 4, 5].
    # actions_left = 4.
    # min_replan = 1.
    # num_per_req = 5.
    # actions_executed_during_inference = 1
    # _should_replan logic:
    #  actions_left = self._model_output.shape[0] -> 4.
    #  5 - 4 = 1.
    #  1 >= 1. True.
    # Triggers new query (async).
    (action, extra), _ = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    # Action is the first element of the buffer: [2].
    np.testing.assert_equal(action, [2.0])
    np.testing.assert_equal(
        extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
    )
    np.testing.assert_equal(extra["actions_left"], np.array(3, dtype=np.int32))  # pyrefly: ignore[bad-index]
    # Wait for async execution by checking the future.
    # The policy should have submitted a future.
    self.assertIsNotNone(policy._future)
    policy._future.result()  # pyrefly: ignore[missing-attribute]

    model_interface.query_model.assert_called_once()
    call_args_2 = model_interface.query_model.call_args_list[0]
    obs_2 = call_args_2[0][0]

    conditioning = obs_2.get(constants.CONDITIONING_ENCODED_OBS_KEY)
    self.assertIsNotNone(conditioning)

    # Conditioning should match expected.
    np.testing.assert_allclose(conditioning, expected_conditioning_chunk)

  @parameterized.named_parameters(
      dict(
          testcase_name="without_resampling",
          resample_factor=None,
          actions_size=3,
      ),
      dict(
          testcase_name="with_resampling",
          resample_factor=2.0,
          actions_size=4,
      ),
  )
  def test_action_conditioning_chunk_length_validation(
      self, resample_factor, actions_size
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    # min_replan_interval=2, chunk_length=2.
    # Without resampling: required size = 2 + 2 = 4. Size 3 -> error.
    # With resampling (2.0): required size =
    # resampled_to_min_source_length(2, 2.0) + 2 = 3 + 2 = 5. Size 4 -> error.
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        action_conditioning_resample_factor=resample_factor,
        model_interface=model_interface,
    )

    # Action has parameterized size.
    actions = np.zeros((actions_size, 1))
    model_interface.query_model.return_value = actions

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    with self.assertRaisesRegex(ValueError, "must be at least"):
      policy.step_spec(timestep_spec)
    policy.close()

  @parameterized.named_parameters(
      dict(
          testcase_name="without_resampling",
          resample_factor=None,
          actions_size=4,
      ),
      dict(
          testcase_name="with_resampling",
          resample_factor=2.0,
          actions_size=5,
      ),
  )
  def test_action_conditioning_chunk_length_allows_exact_minimum(
      self, resample_factor, actions_size
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        action_conditioning_resample_factor=resample_factor,
        model_interface=model_interface,
    )
    model_interface.query_model.return_value = np.zeros((actions_size, 1))

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    (action_spec, _), _ = policy.step_spec(timestep_spec)
    self.assertEqual(action_spec.shape, (1,))  # pyrefly: ignore[missing-attribute]
    policy.close()

  def test_step_async_stall_replans_immediately_with_full_conditioning(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    # Exact-fit horizon: min_replan_interval (2) + conditioning_length (2) = 4.
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        model_interface=model_interface,
    )

    chunk_warmup = np.zeros((4, 1), dtype=np.float32)
    chunk_1 = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    chunk_2 = np.array([[3.0], [4.0], [5.0], [6.0]], dtype=np.float32)
    chunk_3 = np.array([[5.0], [6.0], [7.0], [8.0]], dtype=np.float32)
    chunk_4 = np.array([[7.0], [8.0], [9.0], [10.0]], dtype=np.float32)

    rpc2_started = threading.Event()
    rpc2_release = threading.Event()
    rpc3_started = threading.Event()
    rpc3_release = threading.Event()
    recorded_observations = []
    call_count = 0

    def query_model_side_effect(obs):
      nonlocal call_count
      call_count += 1
      recorded_observations.append(dict(obs))
      if call_count == 1:
        return chunk_warmup
      if call_count == 2:
        return chunk_1
      if call_count == 3:
        rpc2_started.set()
        self.assertTrue(rpc2_release.wait(timeout=5.0))
        return chunk_2
      if call_count == 4:
        rpc3_started.set()
        self.assertTrue(rpc3_release.wait(timeout=5.0))
        return chunk_3
      return chunk_4

    model_interface.query_model.side_effect = query_model_side_effect

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(10, 10, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    try:
      # Steps 1 and 2 execute the unconditioned prefix [1.0], [2.0] of chunk_1.
      (action, _), policy_state = policy.step(
          dm_env.restart(observation=observation), policy_state
      )
      np.testing.assert_equal(action, [1.0])
      (action, _), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [2.0])

      # Step 3 triggers overlapped RPC #2 (conditioned on [[3.0], [4.0]]) and
      # consumes [3.0].
      (action, extra), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [3.0])
      np.testing.assert_equal(
          extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
      self.assertTrue(rpc2_started.wait(timeout=5.0))
      np.testing.assert_allclose(
          recorded_observations[2][constants.CONDITIONING_ENCODED_OBS_KEY],
          [[3.0], [4.0]],
      )

      # Step 4 consumes the final action [4.0] of chunk_1 while RPC #2 is still
      # in flight.
      (action, extra), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [4.0])
      np.testing.assert_equal(
          extra["actions_left"], np.array(0, dtype=np.int32)  # pyrefly: ignore[bad-index]
      )

      # Step 5 enters _step_async with actions_left == 0 while RPC #2 is still
      # running. Wrap future.result so we deterministically release RPC #2 only
      # after Step 5 has entered the blocking stall wait.
      in_flight_future = policy._future
      self.assertIsNotNone(in_flight_future)
      assert in_flight_future is not None
      self.assertFalse(in_flight_future.done())

      entered_blocking_wait = threading.Event()
      original_result = in_flight_future.result

      def notify_and_wait(*args, **kwargs):
        entered_blocking_wait.set()
        return original_result(*args, **kwargs)

      step5_results = []

      def run_step5():
        with mock.patch.object(
            in_flight_future, "result", side_effect=notify_and_wait
        ):
          step5_results.append(
              policy.step(
                  dm_env.transition(
                      reward=0.0, discount=1.0, observation=observation
                  ),
                  policy_state,
              )
          )

      step5_thread = threading.Thread(target=run_step5)
      step5_thread.start()
      self.assertTrue(entered_blocking_wait.wait(timeout=5.0))
      rpc2_release.set()
      step5_thread.join(timeout=5.0)
      self.assertFalse(step5_thread.is_alive())

      (action, extra), policy_state = step5_results[0]
      # Step 5 must record the stall, immediately dispatch RPC #3 with both
      # conditioning actions [[5.0], [6.0]] BEFORE consuming [5.0], and then
      # return [5.0] with 1 action left.
      self.assertEqual(policy.episode_statistics.action_stall_count, 1)
      np.testing.assert_equal(action, [5.0])
      np.testing.assert_equal(
          extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
      np.testing.assert_equal(
          extra["actions_left"], np.array(1, dtype=np.int32)  # pyrefly: ignore[bad-index]
      )
      self.assertTrue(rpc3_started.wait(timeout=5.0))
      np.testing.assert_allclose(
          recorded_observations[3][constants.CONDITIONING_ENCODED_OBS_KEY],
          [[5.0], [6.0]],
      )

      # Step 6 executes [6.0] overlapped with RPC #3 without sending another
      # inference request.
      (action, extra), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [6.0])
      np.testing.assert_equal(
          extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
      np.testing.assert_equal(
          extra["actions_left"], np.array(0, dtype=np.int32)  # pyrefly: ignore[bad-index]
      )

      # Finish RPC #3 before Step 7 so Step 7 transitions cleanly to chunk_3[2]
      # ([7.0]) without another stall.
      rpc3_future = policy._future
      self.assertIsNotNone(rpc3_future)
      assert rpc3_future is not None
      rpc3_release.set()
      rpc3_future.result(timeout=5.0)

      (action, extra), _ = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [7.0])
      self.assertEqual(policy.episode_statistics.action_stall_count, 1)
      np.testing.assert_equal(
          extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
    finally:
      rpc2_release.set()
      rpc3_release.set()
      policy.close()

  def test_step_async_stall_waits_for_min_replan_interval_when_actions_remain(
      self,
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    # With horizon 5 = min_replan_interval (3) + conditioning_length (2), only 2
    # actions execute while RPC #2 is in flight, so _current_action_index
    # becomes 2 < min_replan_interval (3) on the stall step.
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        model_interface=model_interface,
    )

    chunk_warmup = np.zeros((5, 1), dtype=np.float32)
    chunk_1 = np.array(
        [[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float32
    )
    chunk_2 = np.array(
        [[4.0], [5.0], [6.0], [7.0], [8.0]], dtype=np.float32
    )
    chunk_3 = np.array(
        [[7.0], [8.0], [9.0], [10.0], [11.0]], dtype=np.float32
    )

    rpc2_started = threading.Event()
    rpc2_release = threading.Event()
    recorded_observations = []
    call_count = 0

    def query_model_side_effect(obs):
      nonlocal call_count
      call_count += 1
      recorded_observations.append(dict(obs))
      if call_count == 1:
        return chunk_warmup
      if call_count == 2:
        return chunk_1
      if call_count == 3:
        rpc2_started.set()
        self.assertTrue(rpc2_release.wait(timeout=5.0))
        return chunk_2
      return chunk_3

    model_interface.query_model.side_effect = query_model_side_effect

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(10, 10, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    try:
      # Steps 1..3 execute [1.0], [2.0], [3.0].
      (action, _), policy_state = policy.step(
          dm_env.restart(observation=observation), policy_state
      )
      np.testing.assert_equal(action, [1.0])
      for expected in ([2.0], [3.0]):
        (action, _), policy_state = policy.step(
            dm_env.transition(
                reward=0.0, discount=1.0, observation=observation
            ),
            policy_state,
        )
        np.testing.assert_equal(action, expected)

      # Step 4 triggers RPC #2 (conditioned on [[4.0], [5.0]]) and consumes
      # [4.0]; Step 5 consumes [5.0] leaving actions_left == 0 after 2 actions
      # executed during RPC #2.
      (action, _), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [4.0])
      self.assertTrue(rpc2_started.wait(timeout=5.0))
      (action, _), policy_state = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [5.0])

      in_flight_future = policy._future
      self.assertIsNotNone(in_flight_future)
      assert in_flight_future is not None
      entered_blocking_wait = threading.Event()
      original_result = in_flight_future.result

      def notify_and_wait(*args, **kwargs):
        entered_blocking_wait.set()
        return original_result(*args, **kwargs)

      step6_results = []

      def run_step6():
        with mock.patch.object(
            in_flight_future, "result", side_effect=notify_and_wait
        ):
          step6_results.append(
              policy.step(
                  dm_env.transition(
                      reward=0.0, discount=1.0, observation=observation
                  ),
                  policy_state,
              )
          )

      step6_thread = threading.Thread(target=run_step6)
      step6_thread.start()
      self.assertTrue(entered_blocking_wait.wait(timeout=5.0))
      rpc2_release.set()
      step6_thread.join(timeout=5.0)
      self.assertFalse(step6_thread.is_alive())

      (action, extra), policy_state = step6_results[0]
      # After RPC #2 completes, _current_action_index == 2 < min_replan_interval
      # (3), so Step 6 should NOT replan yet; it consumes chunk_2[2] ([6.0]).
      self.assertEqual(policy.episode_statistics.action_stall_count, 1)
      np.testing.assert_equal(action, [6.0])
      np.testing.assert_equal(
          extra["inference_sent"], np.array(0, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
      np.testing.assert_equal(
          extra["actions_left"], np.array(2, dtype=np.int32)  # pyrefly: ignore[bad-index]
      )
      self.assertIsNone(policy._future)

      # Step 7 reaches _current_action_index == 3 >= 3 and replans with full
      # conditioning [[7.0], [8.0]].
      (action, extra), _ = policy.step(
          dm_env.transition(reward=0.0, discount=1.0, observation=observation),
          policy_state,
      )
      np.testing.assert_equal(action, [7.0])
      np.testing.assert_equal(
          extra["inference_sent"], np.array(1, dtype=np.uint8)  # pyrefly: ignore[bad-index]
      )
      self.assertIsNotNone(policy._future)
      assert policy._future is not None
      policy._future.result(timeout=5.0)
      np.testing.assert_allclose(
          recorded_observations[3][constants.CONDITIONING_ENCODED_OBS_KEY],
          [[7.0], [8.0]],
      )
    finally:
      rpc2_release.set()
      policy.close()

  def test_default_model_interface_object(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      policy = gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=3,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      )
      self.assertIsInstance(
          policy._model, remote_model_interface.RemoteModelInterface
      )

  def test_step_does_not_mutate_original_observation(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    mock_provider = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider.get_additional_observations_spec.return_value = {
        "injected_key": specs.Array(shape=(1,), dtype=np.float32)
    }
    mock_provider.get_additional_observations.return_value = {
        "injected_key": np.array([99.0], dtype=np.float32)
    }

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        additional_observations_providers=[mock_provider],
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([[1.0], [2.0], [3.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }
    original_keys = set(observation.keys())

    timestep = dm_env.transition(
        reward=0.0, discount=1.0, observation=observation
    )
    policy.step(timestep, policy_state)

    self.assertEqual(set(observation.keys()), original_keys)
    self.assertNotIn("injected_key", observation)

  def test_step_loop_does_not_accumulate_observations(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)

    mock_provider = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider.get_additional_observations_spec.return_value = {
        "injected_key": specs.Array(shape=(1,), dtype=np.float32)
    }
    mock_provider.get_additional_observations.return_value = {
        "injected_key": np.array([99.0], dtype=np.float32)
    }

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        additional_observations_providers=[mock_provider],
        model_interface=model_interface,
    )

    model_interface.query_model.return_value = np.array([[1.0], [2.0], [3.0]])

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }
    original_keys = set(observation.keys())

    for _ in range(5):
      timestep = dm_env.transition(
          reward=0.0, discount=1.0, observation=observation
      )
      (_, _), policy_state = policy.step(timestep, policy_state)

      self.assertEqual(set(observation.keys()), original_keys)
      self.assertNotIn("injected_key", observation)

  def test_setup_replaces_all_string_observations_with_non_empty(self):
    """Tests that _setup warmup query sends non-empty strings.

    During _setup, the policy sends a warmup query to the model with
    generated empty observations. String observations must be replaced with
    non-empty strings, otherwise the model may reject the request. This test
    ensures that all StringArray specs in the observation are handled.
    """
    with mock.patch.object(
        remote_model_interface, "RemoteModelInterface", autospec=True
    ) as remote_model_mock_class:
      remote_model_mock = remote_model_mock_class.return_value

      policy = gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=3,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      )

      remote_model_mock.query_model.return_value = np.array(
          [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32
      )

      timestep_spec = gdmr_types.TimeStepSpec(
          step_type=gdmr_types.STEP_TYPE_SPEC,
          reward={},
          discount={},
          observation={  # pyrefly: ignore[bad-argument-type]
              "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
              "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
              "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
              "second_string_obs": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
          },
      )
      policy.step_spec(timestep_spec)

      remote_model_mock.query_model.assert_called_once()
      setup_observation = remote_model_mock.query_model.call_args[0][0]

      self.assertNotEqual(str(setup_observation["test_instruction_key"]), "")
      self.assertNotEqual(str(setup_observation["second_string_obs"]), "")

  def test_prepare_model_input_with_action_conditioning_resampling(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=1,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_resample_factor=2.0,
        model_interface=model_interface,
    )

    # Action chunk is size 7. The first action is consumed on step 1,
    # leaving 6 actions
    # for the next resampled conditioning chunk.
    actions = np.array([[-1.0], [0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    model_interface.query_model.return_value = actions

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    model_interface.query_model.reset_mock()

    # First step.
    # Buffer is empty and queries model. Returns actions.
    # Consumes [-1.0]. Buffer has remaining elements: [0, 1, 2, 3, 4, 5].
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    model_interface.query_model.assert_called_once()
    np.testing.assert_equal(action, [-1.0])
    model_interface.query_model.reset_mock()

    # Second step.
    # Buffer has remaining actions.
    # Since min_replan_interval=1 and self._current_action_index = 1 >= 1,
    # a query is sent.
    (action, _), _ = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation),
        policy_state,
    )
    np.testing.assert_equal(action, [0.0])

    # Wait for the future to finish to ensure the async query completes.
    self.assertIsNotNone(policy._future)
    policy._future.result()  # pyrefly: ignore[missing-attribute]

    # Verify model was queried with the correct resampled conditioning chunk.
    model_interface.query_model.assert_called_once()
    call_args = model_interface.query_model.call_args[0][0]
    self.assertIn(constants.CONDITIONING_ENCODED_OBS_KEY, call_args)
    self.assertEqual(
        call_args[constants.CONDITIONING_ENCODED_OBS_KEY],
        [[0.0], [2.5], [5.0]],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="default_base_url_sync",
          serve_id="models/gemini-robotics",
          genai_base_url=None,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      ),
      dict(
          testcase_name="default_base_url_async",
          serve_id="models/gemini-robotics",
          genai_base_url=None,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      ),
      dict(
          testcase_name="custom_base_url_sync",
          serve_id="models/robotics",
          genai_base_url="https://localhost:8301",
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      ),
      dict(
          testcase_name="custom_base_url_async",
          serve_id="models/robotics",
          genai_base_url="https://localhost:8301",
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      ),
  )
  def test_cloud_genai_live_policy(
      self, serve_id, genai_base_url, inference_mode
  ):
    mock_model = mock.create_autospec(
        remote_model_interface.RemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    mock_model.query_model.return_value = np.array(
        [[1.0, 2.0], [3.0, 4.0]], dtype=np.float32
    )
    with mock.patch.object(
        remote_model_interface,
        "RemoteModelInterface",
        return_value=mock_model,
    ) as mock_cls:
      policy = gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id=serve_id,
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=inference_mode,
          robotics_api_connection=(
              constants.RoboticsApiConnectionType.CLOUD_GENAI_LIVE
          ),
          genai_base_url=genai_base_url,
      )
      _, call_kwargs = mock_cls.call_args
      self.assertEqual(call_kwargs["serve_id"], serve_id)
      self.assertEqual(
          call_kwargs["robotics_api_connection"],
          constants.RoboticsApiConnectionType.CLOUD_GENAI_LIVE,
      )
      self.assertEqual(call_kwargs.get("genai_base_url"), genai_base_url)

    observation_spec: dict[str, specs.Array] = {
        "test_camera_1": specs.Array(shape=(10, 10, 3), dtype=np.uint8),
        "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),
        "test_instruction_key": specs.StringArray(()),
    }
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation=observation_spec,
    )
    policy.step_spec(timestep_spec)
    state = policy.initial_state()
    obs = {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array("pick", dtype=np.dtypes.StringDType()),
    }
    (action, _), state = policy.step(dm_env.restart(obs), state)
    np.testing.assert_array_equal(
        action, np.array([1.0, 2.0], dtype=np.float32)
    )
    policy.close()
    mock_model.close.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name="sync_reset_enabled",
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
          reset_on_instruction_change=True,
      ),
      dict(
          testcase_name="async_reset_enabled",
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          reset_on_instruction_change=True,
      ),
      dict(
          testcase_name="sync_reset_disabled",
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
          reset_on_instruction_change=False,
      ),
      dict(
          testcase_name="async_reset_disabled",
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          reset_on_instruction_change=False,
      ),
  )
  def test_reset_policy_on_task_instruction_change(
      self,
      inference_mode: constants.InferenceMode,
      reset_on_instruction_change: bool,
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    mock_provider = mock.create_autospec(
        additional_observations_provider.AdditionalObservationsProvider
    )
    mock_provider.get_additional_observations_spec.return_value = {
        "extra_obs": specs.Array(shape=(1,), dtype=np.float32)
    }
    mock_provider.get_additional_observations.return_value = {
        "extra_obs": np.array([1.0], dtype=np.float32)
    }

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=inference_mode,
        additional_observations_providers=[mock_provider],
        model_interface=model_interface,
        reset_policy_on_task_instruction_change=reset_on_instruction_change,
    )

    model_interface.query_model.side_effect = [
        # Warmup query during step_spec.
        np.array([[1.0], [2.0], [3.0]]),
        # First chunk for instruction 1.
        np.array([[1.0], [2.0], [3.0]]),
        # Second chunk after instruction change.
        np.array([[10.0], [20.0], [30.0]]),
    ]

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(100, 100, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    policy_state = policy.initial_state()
    mock_provider.reset.assert_called_once()

    model_interface.query_model.reset_mock()
    mock_provider.reset.reset_mock()
    mock_provider.get_additional_observations.reset_mock()

    observation_1 = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array("instruction_1", dtype=np.object_),
    }
    observation_2 = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array("instruction_2", dtype=np.object_),
    }

    # Step 1: Initial step with instruction_1 queries model without redundant
    # reset.
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation_1),
        policy_state,
    )
    np.testing.assert_equal(action, [1.0])
    model_interface.query_model.assert_called_once()
    mock_provider.reset.assert_not_called()
    self.assertTrue(mock_provider.get_additional_observations.call_args[0][1])

    # Step 2: Same instruction_1 consumes buffered action [2.0] without replan.
    (action, _), policy_state = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation_1),
        policy_state,
    )
    np.testing.assert_equal(action, [2.0])
    model_interface.query_model.assert_called_once()
    mock_provider.reset.assert_not_called()
    self.assertFalse(mock_provider.get_additional_observations.call_args[0][1])

    # Step 3: Instruction changes mid-chunk to instruction_2.
    (action, _), _ = policy.step(
        dm_env.transition(reward=0.0, discount=1.0, observation=observation_2),
        policy_state,
    )
    if reset_on_instruction_change:
      mock_provider.reset.assert_called_once()
      self.assertTrue(mock_provider.get_additional_observations.call_args[0][1])
      self.assertEqual(model_interface.query_model.call_count, 2)
      np.testing.assert_equal(action, [10.0])
    else:
      mock_provider.reset.assert_not_called()
      self.assertFalse(
          mock_provider.get_additional_observations.call_args[0][1]
      )
      self.assertEqual(model_interface.query_model.call_count, 1)
      np.testing.assert_equal(action, [3.0])

  def test_genai_base_url_forwarded_and_close(self):
    mock_model = mock.create_autospec(
        remote_model_interface.RemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    with mock.patch.object(
        remote_model_interface,
        "RemoteModelInterface",
        return_value=mock_model,
    ) as mock_cls:
      policy = gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="models/robotics",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
          robotics_api_connection=(
              constants.RoboticsApiConnectionType.CLOUD_GENAI
          ),
          genai_base_url="https://localhost:8301",
      )
      _, call_kwargs = mock_cls.call_args
      self.assertEqual(
          call_kwargs.get("genai_base_url"), "https://localhost:8301"
      )

    policy.close()
    mock_model.close.assert_called_once()

  def test_verify_endpoint_equivalence_defaults_to_true(self):
    with mock.patch.object(
        remote_model_interface, "RemoteModelInterface", autospec=True
    ) as mock_cls:
      gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="grpc://localhost:10100,grpc://localhost:10101",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
          robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
      )
    _, call_kwargs = mock_cls.call_args
    self.assertIs(call_kwargs["verify_endpoint_equivalence"], True)

  def test_verify_endpoint_equivalence_false_is_forwarded(self):
    with mock.patch.object(
        remote_model_interface, "RemoteModelInterface", autospec=True
    ) as mock_cls:
      gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="grpc://localhost:10100,grpc://localhost:10101",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
          robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
          verify_endpoint_equivalence=False,
      )
    _, call_kwargs = mock_cls.call_args
    self.assertIs(call_kwargs["verify_endpoint_equivalence"], False)

  def _make_warmup_test_policy(
      self, model_interface, idle_rewarm_threshold_s, inference_mode
  ):
    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32
    )
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=3,
        inference_mode=inference_mode,
        model_interface=model_interface,
        idle_rewarm_threshold_s=idle_rewarm_threshold_s,
    )
    policy.step_spec(
        gdmr_types.TimeStepSpec(
            step_type=gdmr_types.STEP_TYPE_SPEC,
            reward={},
            discount={},
            observation={  # pyrefly: ignore[bad-argument-type]
                "test_camera_1": specs.Array(shape=(10, 10, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
                "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
                "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
            },
        )
    )
    return policy

  @parameterized.parameters(
      constants.InferenceMode.SYNCHRONOUS,
      constants.InferenceMode.ASYNCHRONOUS,
  )
  def test_initial_state_rewarms_after_idle(self, inference_mode):
    model_interface = mock.MagicMock()
    policy = self._make_warmup_test_policy(
        model_interface,
        idle_rewarm_threshold_s=60.0,
        inference_mode=inference_mode,
    )
    # step_spec performs the initial setup query.
    self.assertEqual(model_interface.query_model.call_count, 1)

    with mock.patch.object(
        gemini_robotics_policy.time,
        "monotonic",
        return_value=time.monotonic() + 3600.0,
    ):
      policy.initial_state()

    model_interface.refresh_connection.assert_called_once()
    self.assertEqual(model_interface.query_model.call_count, 2)
    self.assertTrue(policy.readiness["last_warmup_ok"])
    policy.close()

  def test_initial_state_does_not_rewarm_when_recently_used(self):
    model_interface = mock.MagicMock()
    policy = self._make_warmup_test_policy(
        model_interface,
        idle_rewarm_threshold_s=60.0,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
    )

    policy.initial_state()

    model_interface.refresh_connection.assert_not_called()
    self.assertEqual(model_interface.query_model.call_count, 1)
    self.assertIsNone(policy.readiness["last_warmup_ok"])

  def test_initial_state_does_not_rewarm_when_disabled(self):
    model_interface = mock.MagicMock()
    policy = self._make_warmup_test_policy(
        model_interface,
        idle_rewarm_threshold_s=None,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
    )

    with mock.patch.object(
        gemini_robotics_policy.time,
        "monotonic",
        return_value=time.monotonic() + 3600.0,
    ):
      policy.initial_state()

    model_interface.refresh_connection.assert_not_called()
    self.assertEqual(model_interface.query_model.call_count, 1)

  def test_warmup_failure_is_recorded_and_not_raised(self):
    model_interface = mock.MagicMock()
    policy = self._make_warmup_test_policy(
        model_interface,
        idle_rewarm_threshold_s=0.0,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
    )
    model_interface.query_model.side_effect = TimeoutError("timed out")

    policy.initial_state()  # Must not raise.

    readiness = policy.readiness
    self.assertFalse(readiness["last_warmup_ok"])
    self.assertIn("timed out", readiness["last_warmup_error"])

  def test_negative_idle_rewarm_threshold_raises(self):
    with self.assertRaises(ValueError):
      gemini_robotics_policy.GeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          model_interface=mock.MagicMock(),
          idle_rewarm_threshold_s=-1.0,
      )

  def test_step_spec_with_compressed_image_object_dtype_spec(self):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    model_interface.query_model.return_value = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float32
    )
    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=1,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
        model_interface=model_interface,
    )
    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(600, 960, 3), dtype=object),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )
    policy.step_spec(timestep_spec)
    warmup_obs = model_interface.query_model.call_args.args[0]
    self.assertEqual(warmup_obs["test_camera_1"].dtype, np.uint8)
    self.assertEqual(warmup_obs["test_camera_1"].shape, (600, 960, 3))


if __name__ == "__main__":
  absltest.main()
