# Copyright 2026 Google LLC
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

"""Integration tests for GeminiRoboticsPolicy with EpisodicLogger."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np

from safari_sdk.logging.python import constants as logging_constants
from safari_sdk.logging.python import episodic_logger
from safari_sdk.logging.python import mcap_parser_utils
from safari_sdk.model import constants
from safari_sdk.model import gemini_robotics_policy
from safari_sdk.model import model_interface as model_interface_lib


class GeminiRoboticsPolicyIntegrationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="synchronous",
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      ),
      dict(
          testcase_name="asynchronous",
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      ),
  )
  def test_step_output_matches_step_spec_and_logs_with_episodic_logger(
      self,
      inference_mode: constants.InferenceMode,
  ):
    model_interface = mock.create_autospec(model_interface_lib.ModelInterface)
    model_interface.query_model.return_value = np.array(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32
    )

    policy = gemini_robotics_policy.GeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="task_instruction",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=inference_mode,
        model_interface=model_interface,
    )

    timestep_spec = gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward=specs.Array(shape=(), dtype=np.float32),
        discount=specs.Array(shape=(), dtype=np.float32),
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(16, 16, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "task_instruction": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

    (action_spec, extra_output_spec), _ = policy.step_spec(
        timestep_spec
    )
    policy_state = policy.initial_state()

    bounded_action_spec = specs.BoundedArray(
        shape=action_spec.shape,  # pyrefly: ignore[missing-attribute]
        dtype=action_spec.dtype,  # pyrefly: ignore[missing-attribute]
        minimum=-1.0,
        maximum=1.0,
    )
    output_dir = self.create_tempdir().full_path
    logger = episodic_logger.EpisodicLogger.create(
        episodic_logger.EpisodicLoggerConfig(
            agent_id="test_agent",
            task_id="test_task",
            output_directory=output_dir,
            image_observation_keys=["test_camera_1"],
            proprioceptive_observation_keys=["test_joint_1"],
            timestep_spec=timestep_spec,
            action_spec=bounded_action_spec,
            policy_extra_spec=extra_output_spec,
            validate_data_with_spec=True,
        )
    )

    def _make_timestep(step_type: dm_env.StepType) -> dm_env.TimeStep:
      return dm_env.TimeStep(
          step_type=np.asarray(step_type, dtype=np.uint8),
          reward=np.array(0.0, dtype=np.float32),
          discount=np.array(1.0, dtype=np.float32),
          observation={
              "test_camera_1": np.zeros((16, 16, 3), dtype=np.uint8),
              "test_joint_1": np.array([0.0], dtype=np.float32),
              "task_instruction": np.array("test_instruction", dtype=object),
          },
      )

    current_timestep = _make_timestep(dm_env.StepType.FIRST)
    logger.reset(current_timestep)

    inference_sent_flags = []
    # Run 3 steps (replan on step 1, non-replan on step 2, replan on step 3)
    # to cover both _query_model and _get_empty_query_stats_dict outputs.
    for next_step_type in (
        dm_env.StepType.MID,
        dm_env.StepType.MID,
        dm_env.StepType.LAST,
    ):
      (action, extra), policy_state = policy.step(
          current_timestep, policy_state
      )
      inference_sent_flags.append(
          int(np.asarray(extra["inference_sent"]).item())  # pyrefly: ignore[bad-index]
      )

      next_timestep = _make_timestep(next_step_type)
      logger.record_action_and_next_timestep(
          action=action,
          next_timestep=next_timestep,
          policy_extra=extra,  # pyrefly: ignore[bad-argument-type]
      )
      current_timestep = next_timestep

    self.assertIn(1, inference_sent_flags)
    self.assertIn(0, inference_sent_flags)

    logger.write()
    logger.stop()

    mcap_proto_data = mcap_parser_utils.read_proto_data(
        output_dir,
        logging_constants.TIMESTEP_TOPIC_NAME,
        logging_constants.ACTION_TOPIC_NAME,
        logging_constants.POLICY_EXTRA_TOPIC_NAME,
    )
    # 3 transitions + 1 padded terminal step = 4 policy_extra examples.
    self.assertLen(mcap_proto_data.policy_extra, 4)
    expected_feature_keys = {
        logging_constants.POLICY_EXTRA_KEY_TEMPLATE.format(key)
        for key in extra_output_spec.keys()  # pyrefly: ignore[missing-attribute]
    }
    for example in mcap_proto_data.policy_extra:
      self.assertSameElements(
          example.features.feature.keys(), expected_feature_keys
      )


if __name__ == "__main__":
  absltest.main()
