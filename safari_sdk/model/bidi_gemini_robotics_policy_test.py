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

"""Unit tests for bidi_gemini_robotics_policy."""

import collections
import datetime
import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import dm_env
from dm_env import specs
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np

from safari_sdk.model import bidi_gemini_robotics_policy
from safari_sdk.model import bidi_remote_model_interface
from safari_sdk.model import bidi_session
from safari_sdk.model import constants
from safari_sdk.protos import modelserving_pb2

# Value the policy reports for a latency metric it has no measurement for.
_LATENCY_SENTINEL = np.float32(-1.0)


def _timed_telemetry() -> bidi_remote_model_interface.BidiModelTelemetry:
  """Returns a telemetry carrying the client timestamps of a 1-chunk query."""
  return bidi_remote_model_interface.BidiModelTelemetry(
      client_start_time_sec=10.0,
      client_send_time_sec=10.001,
      client_recv_times_sec=[10.020],
      client_decode_start_times_sec=[10.020],
      client_decode_end_times_sec=[10.021],
  )


def _chunk_stream(
    *actions: np.ndarray,
    telemetry: bidi_remote_model_interface.BidiModelTelemetry | None = None,
) -> bidi_remote_model_interface.ActionHorizon:
  """Returns an ActionHorizon for a whole response, with its last chunk flagged final.

  Args:
    *actions: The actions each chunk of the response carries, in order.
    telemetry: Optional telemetry attached to the returned ActionHorizon.
  """
  stream = _FakeStream(telemetry=telemetry)
  last = len(actions) - 1
  for i, chunk in enumerate(actions):
    stream.deliver(chunk, final=i == last)
  return stream


class _FakeStream(bidi_remote_model_interface.ActionHorizon):
  """Stands in for the `ActionHorizon` `query_model()` returns.

  Reports emptiness by raising `TimeoutError` when no chunk has been delivered,
  so a step that waits for a chunk it should not have needed fails the test.
  """

  def __init__(
      self,
      telemetry: bidi_remote_model_interface.BidiModelTelemetry | None = None,
  ):
    self._pending = collections.deque()
    super().__init__(
        read_chunk=self._read_chunk,
        telemetry=telemetry or bidi_remote_model_interface.BidiModelTelemetry(),
    )

  def _read_chunk(
      self, blocking: bool = True
  ) -> bidi_remote_model_interface.ActionChunk:
    del blocking
    if not self._pending:
      raise TimeoutError("No ready chunk in _FakeStream.")
    return self._pending.popleft()

  def deliver(self, chunk: np.ndarray, final: bool = False) -> None:
    """Makes `chunk` available to the horizon.

    Args:
      chunk: The actions the chunk carries.
      final: Whether the server marked this the last chunk of its response.
    """
    self._pending.append(
        bidi_remote_model_interface.ActionChunk(actions=chunk, is_final=final)
    )


class _LateStream(_FakeStream):
  """A `_FakeStream` whose held-back chunks arrive only on a blocking read.

  Stands in for a response that has not arrived when the policy checks for it
  without blocking, and that arrives while the policy waits for it.
  """

  def __init__(self):
    self._late = collections.deque()
    super().__init__()

  def deliver_when_waited_for(
      self, chunk: np.ndarray, final: bool = False
  ) -> None:
    """Makes `chunk` available only to a blocking read.

    Args:
      chunk: The actions the chunk carries.
      final: Whether the server marked this the last chunk of its response.
    """
    self._late.append(
        bidi_remote_model_interface.ActionChunk(actions=chunk, is_final=final)
    )

  def _read_chunk(
      self, blocking: bool = True
  ) -> bidi_remote_model_interface.ActionChunk:
    if self._pending:
      return self._pending.popleft()
    if blocking and self._late:
      return self._late.popleft()
    raise TimeoutError("No ready chunk in _LateStream.")


class BidiGeminiRoboticsPolicyTest(parameterized.TestCase):

  def test_bidi_remote_model_interface_instantiation(self):
    """Verifies that BidiGeminiRoboticsPolicy instantiates BidiRemoteModelInterface."""
    policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.SYNCHRONOUS,
    )
    self.assertIsInstance(
        policy._model, bidi_remote_model_interface.BidiRemoteModelInterface
    )

  def test_bidi_unsupported_connection_type(self):
    """Verifies that BidiGeminiRoboticsPolicy rejects non-CLOUD connection types."""
    with self.assertRaisesRegex(ValueError, "only supports.*CLOUD"):
      bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="zero_min_replan_interval",
          kwargs=dict(min_replan_interval=0),
          expected_error="min_replan_interval must be positive",
      ),
      dict(
          testcase_name="negative_min_replan_interval",
          kwargs=dict(min_replan_interval=-1),
          expected_error="min_replan_interval must be positive",
      ),
      dict(
          testcase_name="zero_resample_factor",
          kwargs=dict(action_conditioning_resample_factor=0.0),
          expected_error="deprecated and must be None or 1.0",
      ),
      dict(
          testcase_name="sub_unit_resample_factor",
          kwargs=dict(action_conditioning_resample_factor=0.5),
          expected_error="deprecated and must be None or 1.0",
      ),
      dict(
          testcase_name="sync_mode_with_resample_factor",
          kwargs=dict(
              inference_mode=constants.InferenceMode.SYNCHRONOUS,
              action_conditioning_resample_factor=2.0,
          ),
          expected_error="deprecated and must be None or 1.0",
      ),
      dict(
          testcase_name="async_inference_with_sync_mode",
          kwargs=dict(
              asynchronous_inference=True,
              inference_mode=constants.InferenceMode.SYNCHRONOUS,
              action_conditioning_chunk_length=2,
          ),
          expected_error="requires inference_mode=InferenceMode.ASYNCHRONOUS",
      ),
      dict(
          testcase_name="async_inference_missing_conditioning_length",
          kwargs=dict(
              asynchronous_inference=True,
              inference_mode=constants.InferenceMode.ASYNCHRONOUS,
              action_conditioning_chunk_length=None,
          ),
          expected_error="action_conditioning_chunk_length must be positive",
      ),
      dict(
          testcase_name="async_inference_zero_conditioning_length",
          kwargs=dict(
              asynchronous_inference=True,
              inference_mode=constants.InferenceMode.ASYNCHRONOUS,
              action_conditioning_chunk_length=0,
          ),
          expected_error="action_conditioning_chunk_length must be positive",
      ),
      dict(
          testcase_name="disabled_async_inference_with_conditioning_length",
          kwargs=dict(
              asynchronous_inference=False,
              inference_mode=constants.InferenceMode.ASYNCHRONOUS,
              action_conditioning_chunk_length=2,
          ),
          expected_error=(
              "action_conditioning_chunk_length must be None when"
              " asynchronous_inference=False"
          ),
      ),
      dict(
          testcase_name="inferred_async_inference_with_sync_mode",
          kwargs=dict(
              inference_mode=constants.InferenceMode.SYNCHRONOUS,
              action_conditioning_chunk_length=2,
          ),
          expected_error="requires inference_mode=InferenceMode.ASYNCHRONOUS",
      ),
      dict(
          testcase_name="inferred_async_inference_zero_conditioning_length",
          kwargs=dict(
              inference_mode=constants.InferenceMode.ASYNCHRONOUS,
              action_conditioning_chunk_length=0,
          ),
          expected_error="action_conditioning_chunk_length must be positive",
      ),
      dict(
          testcase_name="async_inference_with_resample_factor",
          kwargs=dict(
              inference_mode=constants.InferenceMode.ASYNCHRONOUS,
              action_conditioning_chunk_length=2,
              action_conditioning_resample_factor=2.0,
          ),
          expected_error="deprecated and must be None or 1.0",
      ),
  )
  def test_constructor_validates_arguments(self, kwargs, expected_error):
    with self.assertRaisesRegex(ValueError, expected_error):
      bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          **kwargs,
      )

  @parameterized.named_parameters(
      dict(testcase_name="none", resample_factor=None),
      dict(testcase_name="one", resample_factor=1.0),
  )
  def test_constructor_accepts_deprecated_resample_factor(
      self, resample_factor
  ):
    # The atari policy registry and the omega_star bidi agent still pass the
    # deprecated argument, so None and 1.0 must keep working.
    policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
        action_conditioning_resample_factor=resample_factor,
    )
    self.assertTrue(policy._asynchronous_inference)

  def test_asynchronous_inference_inferred_when_none(self):
    default_policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
    )
    self.assertFalse(default_policy._asynchronous_inference)

    conditioned_policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
        serve_id="test_serve_id",
        task_instruction_key="test_instruction_key",
        image_observation_keys=("test_camera_1",),
        proprioceptive_observation_keys=("test_joint_1",),
        min_replan_interval=2,
        inference_mode=constants.InferenceMode.ASYNCHRONOUS,
        action_conditioning_chunk_length=2,
    )
    self.assertTrue(conditioned_policy._asynchronous_inference)

  def test_setup_rejects_horizon_smaller_than_required_async_buffer(self):
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    mock_model.query_model.return_value = _chunk_stream(np.zeros((6, 2)))

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=4,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=3,
      )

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
    with self.assertRaisesRegex(ValueError, "min replan interval: 4"):
      policy.step_spec(timestep_spec)

  def test_bidi_streaming_policy_execution_sync(self):
    """Verifies synchronous execution with BidiRemoteModelInterface returning an iterator."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    telemetry = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 0, 42000, tzinfo=datetime.timezone.utc
            )
        ],
        client_start_time_sec=10.0,
        client_send_time_sec=10.003,
        client_recv_times_sec=[10.048],
        client_decode_start_times_sec=[10.048],
        client_decode_end_times_sec=[10.050],
        client_image_encode_duration=datetime.timedelta(milliseconds=5.0),
        server_ping_duration=datetime.timedelta(milliseconds=2.5),
        rng_key=[1, 2, 3],
    )

    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((3, 2))),
        _chunk_stream(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            telemetry=telemetry,
        ),
        _chunk_stream(
            np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            telemetry=telemetry,
        ),
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      )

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
    mock_model.reset.assert_called_once()

    obs = {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array("task", dtype=np.dtypes.StringDType()),
    }
    policy_state = policy.initial_state()
    (action_1, extra_1), policy_state = policy.step(
        dm_env.restart(obs), policy_state
    )

    np.testing.assert_array_equal(action_1, np.array([1.0, 2.0]))
    self.assertEqual(extra_1["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["remote_inference_ms"], 42.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["network_overhead_ms"], 8.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["client_image_encode_ms"], 5.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["client_wire_transit_ms"], 3.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["client_processing_ms"], 5.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["server_ping_ms"], 2.5)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_1["inference_total_ms"], 50.0)  # pyrefly: ignore[bad-index]

    # Step 2: consumes second action without querying model
    (action_2, extra_2), policy_state = policy.step(
        dm_env.transition(reward=0.0, observation=obs), policy_state
    )
    np.testing.assert_array_equal(action_2, np.array([3.0, 4.0]))
    self.assertEqual(extra_2["inference_sent"], 0)  # pyrefly: ignore[bad-index]

    # Step 3: replans on min_replan_interval=2 even though 1 action remained.
    (action_3, extra_3), policy_state = policy.step(
        dm_env.transition(reward=0.0, observation=obs), policy_state
    )
    np.testing.assert_array_equal(action_3, np.array([7.0, 8.0]))
    self.assertEqual(extra_3["inference_sent"], 1)  # pyrefly: ignore[bad-index]

  def test_bidi_streaming_policy_execution_async(self):
    """Verifies asynchronous execution with BidiRemoteModelInterface returning an iterator."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    telemetry = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 0, 40000, tzinfo=datetime.timezone.utc
            )
        ],
        client_start_time_sec=10.0,
        client_send_time_sec=10.002,
        client_recv_times_sec=[10.048],
        client_decode_start_times_sec=[10.048],
        client_decode_end_times_sec=[10.050],
        client_image_encode_duration=datetime.timedelta(milliseconds=2.0),
    )

    actions_chunk = _FakeStream(telemetry=telemetry)
    actions_chunk.deliver(np.ones((10, 2), dtype=np.float32), final=True)
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((10, 2), dtype=np.float32)),
        actions_chunk,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=5,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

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

    obs = {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array("task", dtype=np.dtypes.StringDType()),
    }
    policy_state = policy.initial_state()
    (action_1, extra_1), policy_state = policy.step(
        dm_env.restart(obs), policy_state
    )

    np.testing.assert_array_equal(action_1, np.ones((2,), dtype=np.float32))
    self.assertEqual(extra_1["inference_sent"], 1)  # pyrefly: ignore[bad-index]

  def test_multi_episode_execution(self):
    """Verifies that BidiGeminiRoboticsPolicy resets the model across episode boundaries."""

    def make_session() -> mock.Mock:
      session = mock.create_autospec(
          bidi_session.BidiSession, instance=True, spec_set=True
      )
      session.use_msgpack = False
      session.ping.return_value = datetime.timedelta(milliseconds=1.0)
      session.get_request_send_time.return_value = 0.0
      session.get_chunk_arrive_time.return_value = 0.0
      return session

    def make_response(
        action_chunk: list[list[float]],
    ) -> modelserving_pb2.CmCustomBidiResponse:
      return modelserving_pb2.CmCustomBidiResponse(
          response_type=modelserving_pb2.CmCustomBidiResponse.ACTION_CHUNK,
          output_bytes=json.dumps({"action_chunk": action_chunk}).encode(
              "utf-8"
          ),
          final_chunk=True,
      )

    mock_session_1 = make_session()
    mock_session_1.send_observation.side_effect = [1, 2]
    mock_session_1.get_response.side_effect = [
        make_response([[0.0, 0.0], [0.0, 0.0]]),
        make_response([[1.0, 2.0], [3.0, 4.0]]),
    ]

    mock_session_2 = make_session()
    mock_session_2.send_observation.side_effect = [1]
    mock_session_2.get_response.side_effect = [
        make_response([[10.0, 20.0], [30.0, 40.0]]),
    ]

    with mock.patch.object(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        "_open_bidi_session",
        side_effect=[mock_session_1, mock_session_2],
    ) as mock_open_session:
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      )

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
      # step_spec triggers _setup() which initializes session 1
      policy.step_spec(timestep_spec)
      mock_session_1.start.assert_called_once()
      self.assertEqual(mock_open_session.call_count, 1)

      observation = {
          "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0], dtype=np.float32),
          "test_instruction_key": np.array(
              "test_instruction", dtype=np.dtypes.StringDType()
          ),
      }

      # Episode 1 initialization: does NOT close stream (reuses session 1)
      policy_state = policy.initial_state()
      mock_session_1.close.assert_not_called()
      self.assertEqual(policy._model._bidi_session, mock_session_1)

      # Episode 1 execution: streams over session 1
      (action_ep1, _), policy_state = policy.step(
          dm_env.restart(observation),
          policy_state,
      )
      np.testing.assert_array_equal(action_ep1, np.array([1.0, 2.0]))

      # Episode boundary: 2nd call to initial_state resets session 1 and starts
      # session 2.
      policy_state = policy.initial_state()
      mock_session_1.close.assert_called_once()
      mock_session_2.start.assert_called_once()
      self.assertEqual(policy._model._bidi_session, mock_session_2)
      self.assertEqual(mock_open_session.call_count, 2)

      # Episode 2: streams over already active session 2
      (action_ep2, _), policy_state = policy.step(
          dm_env.restart(observation),
          policy_state,
      )
      np.testing.assert_array_equal(action_ep2, np.array([10.0, 20.0]))
      self.assertEqual(mock_open_session.call_count, 2)

      # Close policy explicitly
      policy.close()
      mock_session_2.close.assert_called_once()

  def test_bidi_policy_destructor_does_not_close_model(self):
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )
      policy.__del__()
      mock_model.close.assert_not_called()


class BidiPolicyStreamingTest(absltest.TestCase):
  """Verifies the policy consumes streamed chunks incrementally."""

  def _make_timestep_spec(self):
    return gdmr_types.TimeStepSpec(
        step_type=gdmr_types.STEP_TYPE_SPEC,
        reward={},
        discount={},
        observation={  # pyrefly: ignore[bad-argument-type]
            "test_camera_1": specs.Array(shape=(10, 10, 3), dtype=np.uint8),  # pyrefly: ignore[bad-assignment]
            "test_joint_1": specs.Array(shape=(1,), dtype=np.float32),  # pyrefly: ignore[bad-assignment]
            "test_instruction_key": specs.StringArray(()),  # pyrefly: ignore[bad-assignment]
        },
    )

  def _make_observation(self):
    return {
        "test_camera_1": np.zeros((10, 10, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0], dtype=np.float32),
        "test_instruction_key": np.array("task", dtype=np.dtypes.StringDType()),
    }

  def test_policy_accumulates_multiple_chunks_of_one_query(self):
    """A multi-chunk response must extend the action horizon."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )

    mock_model.query_model.side_effect = [
        # The setup query returns a 4-action horizon in a single chunk.
        _chunk_stream(np.zeros((4, 2))),
        # The real query streams two chunks of 2 actions each.
        _chunk_stream(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[5.0, 6.0], [7.0, 8.0]]),
        ),
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.SYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()

    (action, extra), _ = policy.step(
        dm_env.restart(self._make_observation()), policy_state
    )

    # Both chunks belong to the same query, so the horizon is their
    # concatenation and execution starts at the very first action.
    np.testing.assert_array_equal(action, np.array([1.0, 2.0]))
    np.testing.assert_array_equal(
        extra["action_chunk"],  # pyrefly: ignore[bad-index]
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
    )

  def test_a_response_still_arriving_cannot_leak_into_the_next_episode(self):
    """A response outliving its episode must not be executed by the next one.

    The model keeps answering a query the episode boundary has made
    irrelevant, so the policy has to let go of that response rather than fold
    what is left of it into the horizon of the episode that followed.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )

    first_episode = _FakeStream()
    # Answered, but the response is not complete when the episode ends.
    first_episode.deliver(
        np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    )
    second_episode = _FakeStream()
    second_episode.deliver(np.array([[7.0, 7.0], [8.0, 8.0]]), final=True)

    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((4, 2))),
        first_episode,
        second_episode,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())

    policy_state = policy.initial_state()
    policy.step(dm_env.restart(self._make_observation()), policy_state)

    # The episode ends while its response is still arriving.
    policy_state = policy.initial_state()
    self.assertEqual(mock_model.reset.call_count, 2)

    # The rest of that response lands after the boundary.
    first_episode.deliver(np.array([[99.0, 99.0]]), final=True)

    (action, _), _ = policy.step(
        dm_env.restart(self._make_observation()), policy_state
    )

    np.testing.assert_array_equal(action, np.array([7.0, 7.0]))
    policy.close()

  def test_step_does_not_wait_for_a_response_while_actions_remain(self):
    """A query in flight must not stall a step the horizon can still serve.

    This is the whole point of issuing the query without waiting for it: the
    robot keeps executing the actions it holds while the next ones are
    computed. `_FakeStream` reports emptiness rather than blocking, so a step
    that waits when it should not fails here instead of hanging.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    answered = _FakeStream()
    answered.deliver(
        np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]), final=False
    )
    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((5, 1))),
        answered,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=1,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    (action, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0]))

    # Even after passing `min_replan_interval`, no new query is issued and no
    # step blocks while buffered actions remain in the active horizon.
    for expected in ([2.0], [3.0], [4.0], [5.0]):
      (action, extra), policy_state = policy.step(
          dm_env.transition(0.0, observation), policy_state
      )
      np.testing.assert_array_equal(action, np.array(expected))
      self.assertEqual(extra["inference_sent"], 0)  # pyrefly: ignore[bad-index]

    # 1 spec probe + 1 policy query (no concurrent replan while actions remain).
    self.assertEqual(mock_model.query_model.call_count, 2)
    policy.close()

  def test_overlapped_async_inference_does_not_wait_while_actions_remain(self):
    """An overlapped replan query in flight must not stall buffered steps."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    answered = _FakeStream()
    answered.deliver(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]), final=True)
    unanswered = _FakeStream()
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((5, 1))),
        answered,
        unanswered,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=1,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=2,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    (action, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0]))

    # Step 2 crosses `min_replan_interval` with 4 arrived actions >= 2 and sends
    # `unanswered`, while still returning [2.0] from `answered` without waiting.
    (action, extra), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([2.0]))
    self.assertEqual(extra["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 3)

    # Step 3 keeps draining `answered` without issuing a third query or waiting.
    (action, extra), _ = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([3.0]))
    self.assertEqual(extra["inference_sent"], 0)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 3)
    policy.close()

  def test_chunks_of_one_response_are_collected_as_they_arrive(self):
    """A response must extend the horizon chunk by chunk, not in one go."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    stream = _FakeStream()
    stream.deliver(np.array([[1.0, 2.0], [3.0, 4.0]]))
    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((4, 2))),
        stream,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=10,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Only the head of the response has arrived, and it is enough to act on.
    (action, extra), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0, 2.0]))
    np.testing.assert_array_equal(
        extra["action_chunk"],  # pyrefly: ignore[bad-index]
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )

    # The tail lands while actions from the first chunk are being executed.
    stream.deliver(np.array([[5.0, 6.0], [7.0, 8.0]]), final=True)

    # Step 2 immediately folds the arrived tail into the horizon without
    # stalling while executing the second action from chunk 1.
    (action, extra), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([3.0, 4.0]))
    np.testing.assert_array_equal(
        extra["action_chunk"],  # pyrefly: ignore[bad-index]
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
    )

    # Step 3 seamlessly continues into chunk 2 with zero action stalls.
    (action, extra), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([5.0, 6.0]))
    np.testing.assert_array_equal(
        extra["action_chunk"],  # pyrefly: ignore[bad-index]
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
    )
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)
    policy.close()

  def test_multi_chunk_async_response_triggers_replan_and_adopts_new_horizon(
      self,
  ):
    """Async mode replans only after the multi-chunk horizon is completely exhausted."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )

    telemetry_1 = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 0, 25000, tzinfo=datetime.timezone.utc
            )
        ],
    )
    telemetry_2 = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 1, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 1, 75000, tzinfo=datetime.timezone.utc
            )
        ],
    )
    query_1 = _FakeStream(telemetry=telemetry_1)
    # Query 1 streams two chunks of 3 actions each (6 total).
    query_1.deliver(np.array([[1.0], [2.0], [3.0]]), final=False)
    query_1.deliver(np.array([[4.0], [5.0], [6.0]]), final=True)

    query_2 = _FakeStream(telemetry=telemetry_2)
    query_2.deliver(np.array([[10.0], [20.0], [30.0]]), final=True)
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((6, 1))),
        query_1,
        query_2,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Step 1 issues query_1 and executes its first action [1.0].
    (action_1, extra_1), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action_1, np.array([1.0]))
    self.assertEqual(extra_1["remote_inference_ms"], 25.0)  # pyrefly: ignore[bad-index]

    # Steps 2..6 consume the remaining actions [2.0]..[6.0] from query_1
    # without replanning early or re-reporting query_1 telemetry.
    for expected in ([2.0], [3.0], [4.0], [5.0], [6.0]):
      (action, extra), policy_state = policy.step(
          dm_env.transition(0.0, observation), policy_state
      )
      np.testing.assert_array_equal(action, np.array(expected))
      self.assertEqual(extra["inference_sent"], 0)  # pyrefly: ignore[bad-index]
      self.assertEqual(extra["remote_inference_ms"], _LATENCY_SENTINEL)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 2)

    # Step 7: query_1 is now completely exhausted, so query_2 is dispatched and
    # its first action [10.0] is executed.
    (action_7, extra_7), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    self.assertEqual(extra_7["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    np.testing.assert_array_equal(action_7, np.array([10.0]))
    self.assertEqual(extra_7["remote_inference_ms"], 75.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 3)
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)
    policy.close()

  def test_overlapped_multi_chunk_async_replan_adopts_new_horizon(self):
    """Overlapped async inference replans once conditioning arrives and promotes when ready."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )

    telemetry_1 = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 0, 25000, tzinfo=datetime.timezone.utc
            )
        ],
    )
    telemetry_2 = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 1, tzinfo=datetime.timezone.utc
        ),
        server_response_times=[
            datetime.datetime(
                2026, 5, 15, 1, 0, 1, 75000, tzinfo=datetime.timezone.utc
            )
        ],
    )
    query_1 = _FakeStream(telemetry=telemetry_1)
    query_1.deliver(np.array([[1.0], [2.0]]), final=False)

    query_2 = _FakeStream(telemetry=telemetry_2)
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((6, 1))),
        query_1,
        query_2,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=1,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Step 1: issues query_1, executes [1.0].
    (action_1, extra_1), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action_1, np.array([1.0]))
    self.assertEqual(extra_1["remote_inference_ms"], 25.0)  # pyrefly: ignore[bad-index]

    # Step 2: actions_consumed is 1 < min_replan_interval (2), executes [2.0].
    (action_2, extra_2), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_2, np.array([2.0]))
    self.assertEqual(extra_2["inference_sent"], 0)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_2["remote_inference_ms"], _LATENCY_SENTINEL)  # pyrefly: ignore[bad-index]

    # Chunk 2 of query_1 arrives before Step 3.
    query_1.deliver(np.array([[3.0], [4.0], [5.0]]), final=True)

    # Step 3: actions_consumed == 2 >= min_replan_interval and 3 arrived actions
    # remain, so query_2 is dispatched with [[3.0]] as conditioning while [3.0]
    # is executed from query_1.
    (action_3, extra_3), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_3, np.array([3.0]))
    self.assertEqual(extra_3["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    self.assertEqual(extra_3["remote_inference_ms"], _LATENCY_SENTINEL)  # pyrefly: ignore[bad-index]

    # Query 2 delivers its chunk; cursor is at index 1 after Step 3 executed.
    query_2.deliver(np.array([[10.0], [20.0], [30.0]]), final=True)

    # Step 4: query_2 promotes to active, executes [20.0], and reports its
    # telemetry once.
    (action_4, extra_4), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_4, np.array([20.0]))
    self.assertEqual(extra_4["remote_inference_ms"], 75.0)  # pyrefly: ignore[bad-index]
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)
    policy.close()

  def test_async_replan_includes_past_action_conditioning(self):
    """Overlapped async replan slices arrived unused actions for conditioning."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    query_1 = _FakeStream()
    query_1.deliver(
        np.array([[1.0, 1.5], [2.0, 2.5], [3.0, 3.5], [4.0, 4.5], [5.0, 5.5]]),
        final=True,
    )
    query_2 = _FakeStream()
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((5, 2))),
        query_1,
        query_2,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=2,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Step 1: initial query has no active horizon, so no conditioning key.
    (action_1, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action_1, np.array([1.0, 1.5]))
    first_query_obs = mock_model.query_model.call_args_list[1].args[0]
    self.assertNotIn(constants.CONDITIONING_ENCODED_OBS_KEY, first_query_obs)

    # Step 2: consumes [2.0, 2.5] (actions_consumed becomes 2).
    (action_2, extra_2), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_2, np.array([2.0, 2.5]))
    self.assertEqual(extra_2["inference_sent"], 0)  # pyrefly: ignore[bad-index]

    # Step 3: actions_consumed == 2 >= min_replan_interval (2), so query_2 is
    # sent with the next 2 arrived unused actions [[3.0, 3.5], [4.0, 4.5]] as
    # conditioning, and [3.0, 3.5] is executed from query_1.
    (action_3, extra_3), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_3, np.array([3.0, 3.5]))
    self.assertEqual(extra_3["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    second_query_obs = mock_model.query_model.call_args_list[2].args[0]
    self.assertIn(constants.CONDITIONING_ENCODED_OBS_KEY, second_query_obs)
    self.assertEqual(
        second_query_obs[constants.CONDITIONING_ENCODED_OBS_KEY],
        [[3.0, 3.5], [4.0, 4.5]],
    )
    policy.close()

  def test_async_replan_waits_for_required_conditioning_actions_and_promotes_after_window(
      self,
  ):
    """Replan waits until conditioning actions arrive and promotes after window."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    query_1 = _FakeStream()
    # Chunk 1 of query_1 only has 2 actions: after Step 1 consumes 1 action,
    # only 1 action remains, which is < action_conditioning_chunk_length=2.
    query_1.deliver(np.array([[1.0], [2.0]]), final=False)

    query_2 = _FakeStream()
    query_3 = _FakeStream()
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((6, 1))),
        query_1,
        query_2,
        query_3,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=1,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=2,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Step 1: consumes [1.0]. 1 action ([2.0]) remains in query_1.
    (action_1, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action_1, np.array([1.0]))

    # Step 2: min_replan_interval=1 is satisfied, but available_actions_count=1
    # < required_cond_actions=2 and query_1 is not complete. Does not replan
    # yet!
    (action_2, extra_2), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_2, np.array([2.0]))
    self.assertEqual(extra_2["inference_sent"], 0)  # pyrefly: ignore[bad-index]

    # Chunk 2 of query_1 arrives with 4 more actions (non-final).
    query_1.deliver(np.array([[3.0], [4.0], [5.0], [6.0]]), final=False)

    # Step 3: available_actions_count is now 4 >= 2, so query_2 is dispatched
    # even before query_1's final chunk arrives!
    # Suppose query_2 responds immediately on the same step with 4 actions.
    # Because action_conditioning_chunk_length=2, query_2 must NOT be promoted
    # until 2 conditioning actions ([3.0] and [4.0]) have been executed from
    # query_1.
    query_2.deliver(np.array([[30.0], [40.0], [50.0], [60.0]]), final=True)
    (action_3, extra_3), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    self.assertEqual(extra_3["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    # Executes [3.0] from query_1 (1st conditioning action), NOT [30.0].
    np.testing.assert_array_equal(action_3, np.array([3.0]))

    # Step 4: query_2 has actions_consumed() == 1 < 2, so it still is not
    # promoted; executes [4.0] from query_1 (2nd conditioning action). Also
    # does not send query_3 while query_2 is still pending.
    (action_4, extra_4), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    self.assertEqual(extra_4["inference_sent"], 0)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 3)
    np.testing.assert_array_equal(action_4, np.array([4.0]))

    # Step 5: query_2 now has actions_consumed() == 2 >= 2, so it promotes to
    # active and executes index 2 ([50.0]) seamlessly! Once promoted, since
    # actions_consumed() == 2 >= min_replan_interval (1), query_3 is sent.
    (action_5, extra_5), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action_5, np.array([50.0]))
    self.assertEqual(extra_5["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    self.assertEqual(mock_model.query_model.call_count, 4)
    policy.close()

  def test_async_replan_switches_at_matching_index_when_reply_is_late(self):
    """A reply that arrives after the conditioning window is used from index j.

    The old chunk keeps running past the conditioning window until the reply
    arrives. The policy then continues the new chunk at the index that matches
    the number of steps since the query was sent.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    query_1 = _FakeStream()
    query_1.deliver(
        np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]), final=True
    )
    query_2 = _FakeStream()
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((6, 1))),
        query_1,
        query_2,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=3,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          action_conditioning_chunk_length=1,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    # Steps 1-3 execute [1.0], [2.0] and [3.0] from query_1.
    (action, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0]))
    for expected in (2.0, 3.0):
      (action, _), policy_state = policy.step(
          dm_env.transition(0.0, observation), policy_state
      )
      np.testing.assert_array_equal(action, np.array([expected]))

    # Step 4: 3 actions consumed, so query_2 goes out conditioned on [[4.0]]
    # while [4.0] runs from query_1.
    (action, extra), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([4.0]))
    self.assertEqual(extra["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    sent_obs = mock_model.query_model.call_args_list[2].args[0]
    self.assertEqual(sent_obs[constants.CONDITIONING_ENCODED_OBS_KEY], [[4.0]])

    # Step 5: query_2 has not replied, so [5.0] runs from query_1 although it
    # is past the conditioning window.
    (action, _), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([5.0]))

    # query_2 replies after 2 steps. Index 0 matches the conditioning [4.0]
    # and index 1 matches [5.0], so step 6 continues at index 2.
    query_2.deliver(
        np.array([[10.0], [20.0], [30.0], [40.0], [50.0], [60.0]]), final=True
    )
    (action, extra), _ = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([30.0]))
    self.assertEqual(extra["inference_sent"], 0)  # pyrefly: ignore[bad-index]
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)
    policy.close()

  def test_async_replan_waits_for_reply_when_old_chunk_runs_out(self):
    """When the old chunk runs out before the reply, the policy waits for it.

    It then continues at index N of the new chunk, right after the
    conditioning window that already ran from the old chunk, and counts the
    wait as a stall.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    query_1 = _FakeStream()
    query_1.deliver(np.array([[1.0], [2.0], [3.0], [4.0]]), final=True)
    query_2 = _LateStream()
    query_2.deliver_when_waited_for(
        np.array([[30.0], [40.0], [50.0], [60.0]]), final=True
    )
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((4, 1))),
        query_1,
        query_2,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          action_conditioning_chunk_length=2,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    (action, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0]))
    (action, _), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([2.0]))

    # Step 3 sends query_2 conditioned on [[3.0], [4.0]], the last 2 actions of
    # query_1, and runs [3.0].
    (action, extra), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([3.0]))
    self.assertEqual(extra["inference_sent"], 1)  # pyrefly: ignore[bad-index]
    sent_obs = mock_model.query_model.call_args_list[2].args[0]
    self.assertEqual(
        sent_obs[constants.CONDITIONING_ENCODED_OBS_KEY], [[3.0], [4.0]]
    )

    # Step 4 runs [4.0], the last action of query_1.
    (action, _), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([4.0]))
    self.assertEqual(policy.episode_statistics.action_stall_count, 0)

    # Step 5: query_1 is used up and query_2 has not replied yet. The policy
    # waits for the reply and continues at index 2, after the conditioning.
    (action, extra), _ = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([50.0]))
    self.assertEqual(extra["inference_sent"], 0)  # pyrefly: ignore[bad-index]
    self.assertEqual(policy.episode_statistics.action_stall_count, 1)
    policy.close()

  def test_prepare_model_input_for_async_raises_on_violated_preconditions(self):
    """_prepare_model_input_for_async raises ValueError rather than falling back."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    short_query = _FakeStream()
    short_query.deliver(np.array([[1.0], [2.0]]), final=False)
    mock_model.query_model.side_effect = [
        _chunk_stream(np.zeros((5, 1))),
        short_query,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=1,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
          asynchronous_inference=True,
          action_conditioning_chunk_length=2,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    with self.assertRaisesRegex(ValueError, "requires an active query"):
      policy._prepare_model_input_for_async(observation)

    policy.step(dm_env.restart(observation), policy_state)
    # Only 1 arrived unused action remains ([2.0]), which is < 2.
    with self.assertRaisesRegex(ValueError, "Insufficient arrived actions"):
      policy._prepare_model_input_for_async(observation)
    policy.close()

  def test_a_completed_response_lets_the_next_query_go_out_in_time(self):
    """Draining a response must not leave the policy with nothing to execute.

    A response is complete as soon as its final chunk has been handed over,
    not when a further `next()` reports `StopIteration`. Recognising it only
    at the latter point is one step too late: by then the horizon is already
    empty and the step that discovers it has no query in flight left to serve
    it, which used to surface as a bare `IndexError` from the action buffer.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )

    first_query = _FakeStream()
    first_query.deliver(np.array([[1.0], [2.0]]), final=True)
    second_query = _FakeStream()
    second_query.deliver(np.array([[3.0], [4.0]]), final=True)
    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((2, 1))),
        first_query,
        second_query,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          # High enough that only an exhausted horizon triggers the replan,
          # which is the case the bug lived in.
          min_replan_interval=10,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()
    observation = self._make_observation()

    (action, _), policy_state = policy.step(
        dm_env.restart(observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([1.0]))

    (action, _), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([2.0]))

    # The horizon is now empty. Because the first query is known to be done,
    # this step issues the second one and executes its first action.
    (action, _), policy_state = policy.step(
        dm_env.transition(0.0, observation), policy_state
    )
    np.testing.assert_array_equal(action, np.array([3.0]))
    # 1 spec probe + 2 policy queries.
    self.assertEqual(mock_model.query_model.call_count, 3)
    policy.close()

  def test_a_response_carrying_no_chunk_is_reported(self):
    """A model that ends a response empty leaves the policy with nothing."""
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    # The model ends the response with an empty final chunk.
    empty = _FakeStream()
    empty.deliver(np.zeros((0, 2)), final=True)
    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((4, 2))),
        empty,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    policy_state = policy.initial_state()

    with self.assertRaisesRegex(ValueError, "no action left to execute"):
      policy.step(dm_env.restart(self._make_observation()), policy_state)
    policy.close()

  def test_first_query_of_a_new_episode_reports_its_latency(self):
    """Query ids restart per episode, so the stats cursor must restart too.

    The buffer is replaced at an episode boundary and its ids begin again at
    zero. An episode that adopted exactly one query therefore leaves the policy
    holding an id the next episode is about to reuse, which would make the
    first query of that episode look like one whose statistics were already
    reported.
    """
    mock_model = mock.create_autospec(
        bidi_remote_model_interface.BidiRemoteModelInterface,
        instance=True,
        spec_set=True,
    )
    first_episode = _FakeStream(telemetry=_timed_telemetry())
    first_episode.deliver(
        np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]), final=True
    )
    second_episode = _FakeStream(telemetry=_timed_telemetry())
    second_episode.deliver(
        np.array([[7.0, 7.0], [8.0, 8.0], [9.0, 9.0], [10.0, 10.0]]),
        final=True,
    )
    mock_model.query_model.side_effect = [
        # Spec probe issued by the policy setup.
        _chunk_stream(np.zeros((4, 2))),
        first_episode,
        second_episode,
    ]

    with mock.patch.object(
        bidi_remote_model_interface,
        "BidiRemoteModelInterface",
        return_value=mock_model,
    ):
      policy = bidi_gemini_robotics_policy.BidiGeminiRoboticsPolicy(
          serve_id="test_serve_id",
          task_instruction_key="test_instruction_key",
          image_observation_keys=("test_camera_1",),
          proprioceptive_observation_keys=("test_joint_1",),
          min_replan_interval=2,
          inference_mode=constants.InferenceMode.ASYNCHRONOUS,
      )

    policy.step_spec(self._make_timestep_spec())
    observation = self._make_observation()

    # Episode 1 adopts exactly one query, so the policy's stats cursor is left
    # holding the very first id the next episode will hand out.
    policy_state = policy.initial_state()
    (_, extra), _ = policy.step(dm_env.restart(observation), policy_state)
    latency_ms = np.asarray(extra["inference_total_ms"])  # pyrefly: ignore[bad-index]
    np.testing.assert_array_less(_LATENCY_SENTINEL, latency_ms)

    policy_state = policy.initial_state()
    (_, extra), _ = policy.step(dm_env.restart(observation), policy_state)

    latency_ms = np.asarray(extra["inference_total_ms"])  # pyrefly: ignore[bad-index]
    np.testing.assert_array_less(_LATENCY_SENTINEL, latency_ms)
    policy.close()


if __name__ == "__main__":
  absltest.main()
