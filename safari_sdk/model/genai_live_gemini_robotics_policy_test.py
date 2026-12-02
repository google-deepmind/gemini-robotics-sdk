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

from collections.abc import Sequence
import datetime
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np

from safari_sdk.model import constants
from safari_sdk.model import genai_live_gemini_robotics_policy
from safari_sdk.model import genai_live_model_interface


def _make_horizon(
    chunks: Sequence[tuple[Any, bool]],
    telemetry: genai_live_model_interface.GenaiLiveModelTelemetry | None = None,
) -> genai_live_model_interface.ActionHorizon:
  queue = list(chunks)

  def read_chunk(
      blocking: bool = True,
  ) -> genai_live_model_interface.ActionChunk:
    del blocking
    if not queue:
      raise TimeoutError("no chunk available")
    actions, is_final = queue.pop(0)
    return genai_live_model_interface.ActionChunk(
        actions=np.asarray(actions, dtype=np.float32), is_final=is_final
    )

  return genai_live_model_interface.ActionHorizon(
      read_chunk=read_chunk, telemetry=telemetry
  )


def _make_timestep_spec() -> gdmr_types.TimeStepSpec:
  return gdmr_types.TimeStepSpec(
      step_type=gdmr_types.STEP_TYPE_SPEC,
      reward={},
      discount={},
      observation={
          "test_instruction": specs.StringArray(shape=()),
          "test_camera_1": specs.BoundedArray(
              shape=(4, 4, 3), dtype=np.uint8, minimum=0, maximum=255
          ),
          "test_joint_1": specs.BoundedArray(
              shape=(2,), dtype=np.float32, minimum=-1.0, maximum=1.0
          ),
      },
  )


def _make_timestep(step_type: dm_env.StepType) -> dm_env.TimeStep:
  return dm_env.TimeStep(
      step_type=step_type,
      reward=0.0,
      discount=1.0,
      observation={
          "test_instruction": np.array(
              "pick cube", dtype=np.dtypes.StringDType()
          ),
          "test_camera_1": np.zeros((4, 4, 3), dtype=np.uint8),
          "test_joint_1": np.zeros((2,), dtype=np.float32),
      },
  )


class GenaiLiveGeminiRoboticsPolicyTest(parameterized.TestCase):
  """Unit tests for GenaiLiveGeminiRoboticsPolicy."""

  def test_unsupported_connection_raises(self):
    with self.assertRaisesRegex(ValueError, "only supports"):
      genai_live_gemini_robotics_policy.GenaiLiveGeminiRoboticsPolicy(
          serve_id="models/gemini-robotics",
          task_instruction_key="test_instruction",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
      )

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
  @mock.patch.object(
      genai_live_model_interface,
      "GenaiLiveRemoteModelInterface",
      autospec=True,
  )
  def test_policy_rollout_and_genai_base_url(
      self, mock_model_cls, inference_mode
  ):
    mock_model = mock_model_cls.return_value
    telemetry = genai_live_model_interface.GenaiLiveModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 1, 1, 0, 0, 0, 12000, tzinfo=datetime.timezone.utc
            )
        ],
        client_start_time_sec=10.0,
        client_send_time_sec=10.001,
        client_recv_times_sec=[10.015],
        client_decode_start_times_sec=[10.015],
        client_decode_end_times_sec=[10.016],
    )
    mock_model.query_model.side_effect = [
        _make_horizon([([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], True)]),
        _make_horizon(
            [([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], True)],
            telemetry=telemetry,
        ),
        _make_horizon(
            [([[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]], True)],
            telemetry=telemetry,
        ),
    ]

    policy = genai_live_gemini_robotics_policy.GenaiLiveGeminiRoboticsPolicy(
        serve_id="models/gemini-robotics",
        task_instruction_key="test_instruction",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=inference_mode,
        genai_base_url="https://localhost:8301",
    )
    mock_model_cls.assert_called_once()
    _, model_kwargs = mock_model_cls.call_args
    self.assertEqual(model_kwargs["genai_base_url"], "https://localhost:8301")

    policy.step_spec(_make_timestep_spec())
    state = policy.initial_state()

    step_out0, state = policy.step(
        _make_timestep(dm_env.StepType.FIRST), state
    )
    a0, extra0 = cast(tuple[np.ndarray, dict[str, np.ndarray]], step_out0)
    np.testing.assert_allclose(a0, [1.0, 10.0])
    self.assertEqual(int(extra0["inference_sent"]), 1)

    step_out1, state = policy.step(_make_timestep(dm_env.StepType.MID), state)
    a1, _ = cast(tuple[np.ndarray, dict[str, np.ndarray]], step_out1)
    np.testing.assert_allclose(a1, [2.0, 20.0])

    step_out2, state = policy.step(_make_timestep(dm_env.StepType.MID), state)
    a2, _ = cast(tuple[np.ndarray, dict[str, np.ndarray]], step_out2)
    np.testing.assert_allclose(a2, [4.0, 40.0])

    policy.close()
    mock_model.close.assert_called_once()


if __name__ == "__main__":
  absltest.main()
