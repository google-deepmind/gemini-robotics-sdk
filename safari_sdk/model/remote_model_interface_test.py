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

import base64
from collections.abc import Callable, Mapping
import json
import threading
import time
from unittest import mock

from absl import flags
from dm_env import specs
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
from safari_sdk.model import additional_observations_provider
from safari_sdk.model import constants
from safari_sdk.model import endpoint_racer
from safari_sdk.model import genai_robotics
from safari_sdk.model import observation_to_model_query_contents
from safari_sdk.model import remote_model_interface

FLAGS = flags.FLAGS
FLAGS.mark_as_parsed()

# Upper bound on how long a test waits for work on another thread.
_WAIT_SEC = 10.0
_GRPC_ENDPOINT_A = "grpc://10.0.0.5:10100"
_GRPC_ENDPOINT_B = "grpc://10.0.0.6:10100"


def _robotics_response(
    action_chunk: list[list[float]],
) -> genai_robotics.RoboticsGenerateContentResponse:
  return genai_robotics.RoboticsGenerateContentResponse(
      text=json.dumps({"action_chunk": action_chunk})
  )


def _fake_client(
    generate_content: Callable[..., object],
    ping_ms: float | None = None,
    server_info: Mapping[str, object] | None = None,
) -> mock.MagicMock:
  """Returns a stand-in for `genai_robotics.Client`."""
  client = mock.MagicMock()
  client.models.generate_content.side_effect = generate_content
  client.ping.return_value = ping_ms
  if server_info is not None:
    client.server_info = server_info
  return client


def _server_info(
    serving_config: str = "my_serving_config",
    checkpoint_path: str = "/checkpoints/step_1000",
) -> dict[str, object]:
  """Returns the server info of a direct gRPC endpoint serving a model."""
  return {
      "server_version": "2.1.0",
      "serving_id": f"10.0.0.5:10100:{serving_config}",
      "serving_config": serving_config,
      "checkpoint_path": checkpoint_path,
  }


def _wait_until(condition: Callable[[], bool]) -> None:
  """Polls `condition` until it is true or `_WAIT_SEC` elapses."""
  deadline = time.monotonic() + _WAIT_SEC
  while not condition():
    if time.monotonic() > deadline:
      raise AssertionError("Condition was not met in time.")
    time.sleep(0.001)


def _observation() -> dict[str, np.ndarray]:
  return {
      "test_camera_1": np.zeros((16, 16, 3), dtype=np.uint8),
      "test_joint_1": np.array([0.0]),
      "test_instruction_key": np.array("pick", dtype=np.object_),
  }


class RemoteModelInterfaceTest(parameterized.TestCase):

  def test_remote_model_is_queried(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1", "test_joint_2"),
          image_observation_keys=("test_camera_1", "test_camera_2"),
          image_compression_jpeg_quality=75,
      )

      returned_action = np.array([[1.0], [2.0], [3.0]])
      encoded_response = mock.MagicMock()
      encoded_response.text = json.dumps(
          {"action_chunk": returned_action.tolist()}
      )

      remote_model._client.models.generate_content = mock.MagicMock(
          return_value=encoded_response
      )

      observation = {
          "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
          "test_camera_2": np.zeros((75, 60, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0]),
          "test_joint_2": np.array([1.0, 2.0]),
          "test_instruction_key": np.array(
              "test_task_instruction", dtype=np.object_
          ),
      }

      expected_serialized_contents = observation_to_model_query_contents.observation_to_model_query_contents(
          observation=observation,
          string_observations_keys=("test_instruction_key",),
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1", "test_joint_2"),
          image_observation_keys=("test_camera_1", "test_camera_2"),
      )

      returned_action = remote_model.query_model(observation)

      remote_model._client.models.generate_content.assert_called_once()
      _, call_kwargs = remote_model._client.models.generate_content.call_args

      # The contents data structure is complex and direct assertion does not
      # work. Assert on the single components.
      self.assertEqual(call_kwargs["model"], "test_serve_id")
      call_contents = call_kwargs["contents"]

      # The call should be the two images followed by the JSON serialized
      # observation dictionary.
      self.assertLen(call_contents, 3)
      np.testing.assert_equal(
          call_contents[0], np.zeros((100, 100, 3), dtype=np.uint8)
      )
      np.testing.assert_equal(
          call_contents[1], np.zeros((75, 60, 3), dtype=np.uint8)
      )

      # Compare the JSON serialized observation dictionary.
      self.assertEqual(call_contents[2], expected_serialized_contents[-1])

      np.testing.assert_equal(returned_action, np.array([[1.0], [2.0], [3.0]]))
      self.assertEqual(remote_model.last_endpoint, "test_serve_id")

  def test_last_response_extras_exposes_unconsumed_fields(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build"):
      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=(),
          image_compression_jpeg_quality=75,
      )
      self.assertEqual(remote_model.last_response_extras, {})

      encoded_response = mock.MagicMock()
      encoded_response.text = json.dumps({
          "action_chunk": [[1.0], [2.0]],
          "dtype": "float32",
          "rng_key": [0, 7],
          "normalized_action_chunk": [[0.5], [0.25]],
          "video_latents_shape": [1, 2, 3],
      })
      remote_model._client.models.generate_content = mock.MagicMock(
          return_value=encoded_response
      )

      remote_model.query_model({
          "test_joint_1": np.array([0.0]),
          "test_instruction_key": np.array("task", dtype=np.object_),
      })

      self.assertEqual(
          remote_model.last_response_extras,
          {
              "normalized_action_chunk": [[0.5], [0.25]],
              "video_latents_shape": [1, 2, 3],
          },
      )

  def test_latency_metrics_are_calculated(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
      )

      returned_action = np.array([[1.0], [2.0], [3.0]])
      encoded_response = mock.MagicMock()
      encoded_response.text = json.dumps(
          {"action_chunk": returned_action.tolist()}
      )
      encoded_response.backend_request_time = "2026-05-15T01:00:00.000000Z"
      encoded_response.backend_response_time = "2026-05-15T01:00:00.500000Z"
      encoded_response.client_image_encode_ms = 100.0
      encoded_response.client_rpc_ms = 700.0

      remote_model._client.models.generate_content = mock.MagicMock(
          return_value=encoded_response
      )

      observation = {
          "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0]),
          "test_instruction_key": np.array(
              "test_task_instruction", dtype=np.object_
          ),
      }

      # Mock time.perf_counter for generate_content: 100.0s -> 101.0s (1000ms)
      with mock.patch("time.perf_counter", side_effect=[100.0, 101.0]):
        remote_model.query_model(observation)

      assert remote_model.last_remote_inference_time_ms is not None
      assert remote_model.last_network_overhead_ms is not None
      assert remote_model.last_client_image_encode_ms is not None
      assert remote_model.last_wire_transit_ms is not None
      assert remote_model.last_client_processing_ms is not None

      # client_round_trip_ms = (101.0 - 100.0) * 1000 = 1000.0 ms
      # remote_inference_time = 500.0 ms
      # network_overhead = 1000.0 - 500.0 = 500.0 ms
      # client_rpc_ms = 700.0 ms
      # wire_transit_ms = 700.0 - 500.0 = 200.0 ms
      # client_processing_ms = 1000.0 - 700.0 = 300.0 ms
      self.assertAlmostEqual(remote_model.last_remote_inference_time_ms, 500.0)
      self.assertAlmostEqual(remote_model.last_network_overhead_ms, 500.0)
      self.assertAlmostEqual(remote_model.last_client_image_encode_ms, 100.0)
      self.assertAlmostEqual(remote_model.last_wire_transit_ms, 200.0)
      self.assertAlmostEqual(remote_model.last_client_processing_ms, 300.0)

  def test_latency_metrics_fallback_on_invalid_timestamps(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
      )

      returned_action = np.array([[1.0], [2.0], [3.0]])
      encoded_response = mock.MagicMock()
      encoded_response.text = json.dumps(
          {"action_chunk": returned_action.tolist()}
      )
      # Case 1: Missing timestamps
      encoded_response.backend_request_time = None
      encoded_response.backend_response_time = None

      remote_model._client.models.generate_content = mock.MagicMock(
          return_value=encoded_response
      )

      observation = {
          "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0]),
          "test_instruction_key": np.array(
              "test_task_instruction", dtype=np.object_
          ),
      }

      remote_model.query_model(observation)

      self.assertIsNone(remote_model.last_remote_inference_time_ms)
      self.assertIsNone(remote_model.last_network_overhead_ms)

      # Case 2: Invalid timestamp strings
      encoded_response.backend_request_time = "invalid_time"
      encoded_response.backend_response_time = "invalid_time"

      remote_model.query_model(observation)

      self.assertIsNone(remote_model.last_remote_inference_time_ms)
      self.assertIsNone(remote_model.last_network_overhead_ms)

  def test_server_ping_measurement(self):
    FLAGS.api_key = "mock_test_key"
    with (
        mock.patch("googleapiclient.discovery.build") as mock_build,
        mock.patch.object(
            genai_robotics.Client, "ping", return_value=15.5
        ) as mock_ping,
    ):
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
      )
      self.assertEqual(remote_model.server_ping_ms, 15.5)
      mock_ping.assert_called_once()

  def test_cloud_genai_has_observations_updated(self):
    FLAGS.api_key = "mock_test_key"
    mock_build = self.enter_context(
        mock.patch("googleapiclient.discovery.build")
    )
    genai_robotics_mock = self.enter_context(
        mock.patch.object(
            genai_robotics, "update_robotics_content_to_genai_format"
        )
    )

    mock_resource = mock.MagicMock()
    mock_resource.modelServing.return_value = mock.MagicMock()
    mock_build.return_value = mock_resource

    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id="test_serve_id",
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD_GENAI,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
    )

    returned_action = np.array([[1.0], [2.0], [3.0]])
    encoded_response = mock.MagicMock()
    encoded_response.text = json.dumps(
        {"action_chunk": returned_action.tolist()}
    )

    remote_model._client.models.generate_content = mock.MagicMock(
        return_value=encoded_response
    )

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    expected_serialized_contents = (
        observation_to_model_query_contents.observation_to_model_query_contents(
            observation=observation,
            string_observations_keys=("test_instruction_key",),
            task_instruction_key="test_instruction_key",
            proprioceptive_observation_keys=("test_joint_1",),
            image_observation_keys=("test_camera_1",),
        )
    )

    remote_model.query_model(observation)

    genai_robotics_mock.assert_called_once()

    call_args, call_kwargs = genai_robotics_mock.call_args

    self.assertEqual(call_args[0], expected_serialized_contents)
    self.assertEqual(call_kwargs["image_compression_jpeg_quality"], 75)

  def test_cloud_passes_image_compression_jpeg_quality_to_client(self):
    FLAGS.api_key = "mock_test_key"
    mock_build = self.enter_context(
        mock.patch("googleapiclient.discovery.build")
    )
    coerced_mock = self.enter_context(
        mock.patch.object(
            genai_robotics,
            "_coerced_to_image_bytes",
            return_value=b"\xff\xd8\xff",
        )
    )

    mock_resource = mock.MagicMock()
    mock_serving = mock.MagicMock()
    mock_resource.modelServing.return_value = mock_serving
    mock_build.return_value = mock_resource

    returned_action = np.array([[1.0], [2.0], [3.0]])
    mock_serving.cmCustom.return_value.execute.return_value = {
        "outputBytes": (
            base64.b64encode(
                json.dumps({"action_chunk": returned_action.tolist()}).encode(
                    "utf-8"
                )
            ).decode("utf-8")
        )
    }

    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id="test_serve_id",
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
    )

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
    }

    remote_model.query_model(observation)

    coerced_mock.assert_called_once()
    _, call_kwargs = coerced_mock.call_args
    self.assertEqual(call_kwargs["image_compression_jpeg_quality"], 75)

  @parameterized.named_parameters(
      dict(
          testcase_name="non_single_object_response",
          response=mock.MagicMock(text=json.dumps([[1.0], [2.0], [3.0]])),
          assert_text=(
              "Response data does not have a single object as root object."
          ),
      ),
      dict(
          testcase_name="non_action_chunk_response",
          response=mock.MagicMock(
              text=json.dumps({"action": [[[1.0], [2.0], [3.0]]]})
          ),
          assert_text="Response JSON does not contain 'action_chunk'",
      ),
      dict(
          # Note that internally the code accepts 2 or 3 dimensions so fail for
          # 4.
          testcase_name="action_chunk_has_more_than_2_dimensions",
          response=mock.MagicMock(
              text=json.dumps({"action_chunk": [[[[1.0], [2.0], [3.0]]]]})
          ),
          assert_text="Action chunk has more than 2 dimensions",
      ),
  )
  def test_response_does_not_contain_action_chunk_raises_error(
      self, response: mock.MagicMock, assert_text: str
  ):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_resource = mock.MagicMock()
      mock_resource.modelServing.return_value = mock.MagicMock()
      mock_build.return_value = mock_resource

      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
      )

      encoded_response = response

      remote_model._client.models.generate_content = mock.MagicMock(
          return_value=encoded_response
      )

      observation = {
          "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0]),
          "test_instruction_key": np.array(
              "test_task_instruction", dtype=np.object_
          ),
      }

      with self.assertRaisesRegex(ValueError, assert_text):
        remote_model.query_model(observation)

  def test_additional_observations_are_added(self):
    FLAGS.api_key = "mock_test_key"
    mock_build = self.enter_context(
        mock.patch("googleapiclient.discovery.build")
    )

    mock_resource = mock.MagicMock()
    mock_resource.modelServing.return_value = mock.MagicMock()
    mock_build.return_value = mock_resource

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

    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id="test_serve_id",
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
        additional_observations_providers=[mock_provider_1, mock_provider_2],
    )

    self.assertIn(
        "additional_obs_1", remote_model._proprioceptive_observation_keys
    )
    self.assertIn("additional_obs_2", remote_model._string_observations_keys)

    returned_action = np.array([[1.0], [2.0], [3.0]])
    encoded_response = mock.MagicMock()
    encoded_response.text = json.dumps(
        {"action_chunk": returned_action.tolist()}
    )

    remote_model._client.models.generate_content = mock.MagicMock(
        return_value=encoded_response
    )

    observation = {
        "test_camera_1": np.zeros((100, 100, 3), dtype=np.uint8),
        "test_camera_2": np.zeros((75, 60, 3), dtype=np.uint8),
        "test_joint_1": np.array([0.0]),
        "test_joint_2": np.array([1.0, 2.0]),
        "test_instruction_key": np.array(
            "test_task_instruction", dtype=np.object_
        ),
        "additional_obs_1": np.array([1.0]),
        "additional_obs_2": np.array("test_string", dtype=np.object_),
    }

    expected_serialized_contents = (
        observation_to_model_query_contents.observation_to_model_query_contents(
            observation=observation,
            string_observations_keys=(
                "test_instruction_key",
                "additional_obs_2",
            ),
            task_instruction_key="test_instruction_key",
            proprioceptive_observation_keys=(
                "test_joint_1",
                "additional_obs_1",
            ),
            image_observation_keys=("test_camera_1",),
        )
    )

    remote_model.query_model(observation)

    remote_model._client.models.generate_content.assert_called_once()
    _, call_kwargs = remote_model._client.models.generate_content.call_args

    call_contents = call_kwargs["contents"]

    self.assertEqual(call_contents[-1], expected_serialized_contents[-1])

  @mock.patch.object(genai_robotics, "_check_server_compatibility")
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json")
  @mock.patch.object(genai_robotics.grpc, "insecure_channel")
  def test_local_connection_passes_serve_id_as_grpc_url(
      self, mock_insecure_channel, mock_connect_json, mock_compat
  ):
    mock_compat.return_value = {
        "server_version": "1.0.0",
        "supported_protocols": ["json"],
    }
    mock_channel = mock.MagicMock()
    mock_insecure_channel.return_value = mock_channel
    mock_connect_json.return_value = mock.MagicMock()
    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id="grpc://10.0.0.5:10100",
        robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
    )
    self.assertIsNotNone(remote_model)
    mock_insecure_channel.assert_called_once_with("10.0.0.5:10100")
    mock_connect_json.assert_called_once_with(
        mock_channel,
        "sample_actions_json_flat",
        use_msgpack=False,
        timeout=None,
    )

  @mock.patch.object(genai_robotics, "_check_server_compatibility")
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json")
  @mock.patch.object(genai_robotics.grpc, "insecure_channel")
  def test_local_connection_server_version_2_uses_msgpack(
      self, mock_insecure_channel, mock_connect_json, mock_compat
  ):
    mock_compat.return_value = {
        "server_version": "2.0.0",
        "supported_protocols": ["msgpack"],
    }
    mock_channel = mock.MagicMock()
    mock_insecure_channel.return_value = mock_channel
    mock_connect_json.return_value = mock.MagicMock()
    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id="grpc://10.0.0.5:10100",
        robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
    )
    self.assertIsNotNone(remote_model)
    mock_insecure_channel.assert_called_once_with("10.0.0.5:10100")
    mock_connect_json.assert_called_once_with(
        mock_channel, "sample_actions_json_flat", use_msgpack=True, timeout=None
    )

  def test_close_and_reset(self):
    FLAGS.api_key = "mock_test_key"
    with mock.patch("googleapiclient.discovery.build"):
      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id="test_serve_id",
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
      )
      with (
          mock.patch.object(remote_model._client, "reset") as mock_reset,
          mock.patch.object(remote_model._client, "close") as mock_close,
      ):
        remote_model.reset()
        mock_reset.assert_called_once()
        remote_model.close()
        mock_close.assert_called_once()

  @parameterized.named_parameters(
      dict(
          testcase_name="default_base_url",
          serve_id="models/gemini-robotics",
          genai_base_url=None,
      ),
      dict(
          testcase_name="custom_base_url",
          serve_id="models/gemini-robotics",
          genai_base_url="https://localhost:8301",
      ),
  )
  def test_cloud_genai_live(self, serve_id, genai_base_url):
    FLAGS.api_key_gemini = "mock_live_key"
    action_json = json.dumps({"action_chunk": [[1.0, 2.0], [3.0, 4.0]]}).encode(
        "utf-8"
    )
    mock_live_session = mock.MagicMock(spec=genai_robotics.GenaiLiveBidiSession)
    mock_live_session.is_active = True
    mock_live_session._model_id = serve_id
    mock_live_session.send_observation.return_value = 1
    mock_live_session.get_response.return_value = (
        genai_robotics.GenaiLiveResponse(
            output_bytes=action_json,
            final_chunk=True,
        )
    )

    with mock.patch.object(
        genai_robotics.GenaiLiveBidiSession,
        "create",
        return_value=mock_live_session,
    ) as mock_create:
      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id=serve_id,
          robotics_api_connection=(
              constants.RoboticsApiConnectionType.CLOUD_GENAI_LIVE
          ),
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
          genai_base_url=genai_base_url,
      )
      observation = {
          "test_camera_1": np.zeros((16, 16, 3), dtype=np.uint8),
          "test_joint_1": np.array([0.0]),
          "test_instruction_key": np.array("pick", dtype=np.object_),
      }
      actions = remote_model.query_model(observation)
      np.testing.assert_array_equal(actions, np.array([[1.0, 2.0], [3.0, 4.0]]))
      mock_create.assert_called_once()
      _, create_kwargs = mock_create.call_args
      self.assertEqual(create_kwargs["model_id"], serve_id)
      self.assertEqual(create_kwargs["genai_base_url"], genai_base_url)

      remote_model.reset()
      self.assertEqual(mock_live_session.close.call_count, 1)
      remote_model.query_model(observation)
      self.assertEqual(mock_create.call_count, 2)
      remote_model.close()
      self.assertEqual(mock_live_session.close.call_count, 2)

  def _create_multi_endpoint_model(
      self,
      serve_id: str,
      clients: list[mock.MagicMock],
      robotics_api_connection: constants.RoboticsApiConnectionType = (
          constants.RoboticsApiConnectionType.LOCAL
      ),
      request_timeout: int | None = None,
      verify_endpoint_equivalence: bool = True,
  ) -> tuple[remote_model_interface.RemoteModelInterface, mock.MagicMock]:
    """Creates a model interface whose endpoints use the given fake clients."""
    with mock.patch.object(
        genai_robotics, "Client", side_effect=clients
    ) as mock_client_cls:
      remote_model = remote_model_interface.RemoteModelInterface(
          serve_id=serve_id,
          robotics_api_connection=robotics_api_connection,
          task_instruction_key="test_instruction_key",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          image_compression_jpeg_quality=75,
          request_timeout=request_timeout,
          verify_endpoint_equivalence=verify_endpoint_equivalence,
      )
    self.addCleanup(remote_model.close)
    return remote_model, mock_client_cls

  def test_multiple_endpoints_use_the_fastest_response(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)

    def slow(**kwargs):
      del kwargs
      release_slow.wait(_WAIT_SEC)
      return _robotics_response([[1.0]])

    remote_model, mock_client_cls = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A}, {_GRPC_ENDPOINT_B}",
        [
            _fake_client(slow),
            _fake_client(lambda **kwargs: _robotics_response([[2.0]])),
        ],
    )

    actions = remote_model.query_model(_observation())

    np.testing.assert_array_equal(actions, [[2.0]])
    self.assertEqual(remote_model.last_endpoint, _GRPC_ENDPOINT_B)
    for call, grpc_url in zip(
        mock_client_cls.call_args_list,
        (_GRPC_ENDPOINT_A, _GRPC_ENDPOINT_B),
        strict=True,
    ):
      self.assertEqual(
          call.kwargs["robotics_api_connection"],
          constants.RoboticsApiConnectionType.LOCAL,
      )
      self.assertEqual(call.kwargs["grpc_url"], grpc_url)
      self.assertEqual(call.kwargs["timeout"], 30)

  def test_multiple_endpoints_mix_grpc_and_cloud(self):
    def grpc_down(**kwargs):
      del kwargs
      raise ConnectionError("gRPC endpoint is down")

    cloud_client = _fake_client(lambda **kwargs: _robotics_response([[3.0]]))
    remote_model, mock_client_cls = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},my-cloud-serve-id",
        [_fake_client(grpc_down), cloud_client],
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
    )

    actions = remote_model.query_model(_observation())

    np.testing.assert_array_equal(actions, [[3.0]])
    self.assertEqual(remote_model.last_endpoint, "my-cloud-serve-id")
    grpc_call, cloud_call = mock_client_cls.call_args_list
    self.assertEqual(
        grpc_call.kwargs["robotics_api_connection"],
        constants.RoboticsApiConnectionType.LOCAL,
    )
    self.assertEqual(grpc_call.kwargs["grpc_url"], _GRPC_ENDPOINT_A)
    self.assertEqual(
        cloud_call.kwargs["robotics_api_connection"],
        constants.RoboticsApiConnectionType.CLOUD,
    )
    self.assertIsNone(cloud_call.kwargs["grpc_url"])
    self.assertEqual(
        cloud_client.models.generate_content.call_args.kwargs["model"],
        "my-cloud-serve-id",
    )

  def test_multiple_endpoints_skip_invalid_responses(self):
    invalid_response = genai_robotics.RoboticsGenerateContentResponse(
        text=json.dumps({"action": [[1.0]]})
    )
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [
            _fake_client(lambda **kwargs: invalid_response),
            _fake_client(lambda **kwargs: _robotics_response([[4.0]])),
        ],
    )

    actions = remote_model.query_model(_observation())

    np.testing.assert_array_equal(actions, [[4.0]])
    self.assertEqual(remote_model.last_endpoint, _GRPC_ENDPOINT_B)

  def test_multiple_endpoints_raise_when_all_fail(self):
    def down(**kwargs):
      del kwargs
      raise ConnectionError("endpoint is down")

    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [_fake_client(down), _fake_client(down)],
    )

    with self.assertRaises(endpoint_racer.AllEndpointsFailedError) as cm:
      remote_model.query_model(_observation())

    self.assertCountEqual(
        cm.exception.errors, [_GRPC_ENDPOINT_A, _GRPC_ENDPOINT_B]
    )

  def test_multiple_endpoints_raise_when_none_answers_in_time(self):
    release = threading.Event()
    self.addCleanup(release.set)

    def hangs(**kwargs):
      del kwargs
      release.wait(_WAIT_SEC)
      return _robotics_response([[1.0]])

    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [_fake_client(hangs), _fake_client(hangs)],
        request_timeout=1,
    )

    with self.assertRaises(endpoint_racer.EndpointRaceTimeoutError):
      remote_model.query_model(_observation())

  def test_multiple_endpoints_report_encode_time_with_client_time(self):
    response = genai_robotics.RoboticsGenerateContentResponse(
        text=json.dumps({"action_chunk": [[1.0]]}),
        client_image_encode_ms=2.5,
    )
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [
            _fake_client(lambda **kwargs: response),
            _fake_client(lambda **kwargs: response),
        ],
    )
    # Encoding takes 4 ms (100.000s -> 100.004s); the race takes 50 ms.
    with mock.patch.object(
        remote_model_interface.time,
        "perf_counter",
        side_effect=[100.0, 100.004, 200.0, 200.05],
    ):
      remote_model.query_model(_observation())

    assert remote_model.last_client_image_encode_ms is not None
    self.assertAlmostEqual(remote_model.last_client_image_encode_ms, 6.5)

  def test_single_grpc_endpoint_reports_encode_time_with_client_time(self):
    response = genai_robotics.RoboticsGenerateContentResponse(
        text=json.dumps({"action_chunk": [[1.0]]}),
        client_image_encode_ms=2.5,
    )
    remote_model, _ = self._create_multi_endpoint_model(
        _GRPC_ENDPOINT_A, [_fake_client(lambda **kwargs: response)]
    )
    # Encoding takes 4 ms (100.000s -> 100.004s); the call takes 50 ms.
    with mock.patch.object(
        remote_model_interface.time,
        "perf_counter",
        side_effect=[100.0, 100.004, 200.0, 200.05],
    ):
      remote_model.query_model(_observation())

    assert remote_model.last_client_image_encode_ms is not None
    self.assertAlmostEqual(remote_model.last_client_image_encode_ms, 6.5)

  @mock.patch.object(genai_robotics, "_check_server_compatibility")
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json")
  @mock.patch.object(genai_robotics.grpc, "insecure_channel")
  def test_multiple_endpoints_send_encoded_images_to_a_real_cloud_client(
      self, mock_insecure_channel, mock_connect_json, mock_compat
  ):
    """The pre-encoded JPEG parts are accepted by the Cloud transport."""
    FLAGS.api_key = "mock_test_key"
    mock_compat.return_value = {"server_version": "1.0.0"}
    mock_insecure_channel.return_value = mock.MagicMock()
    release_grpc = threading.Event()
    self.addCleanup(release_grpc.set)

    def grpc_query(query):
      del query
      release_grpc.wait(_WAIT_SEC)
      return json.dumps({"action_chunk": [[1.0]]})

    mock_connect_json.return_value = grpc_query
    mock_build = self.enter_context(
        mock.patch("googleapiclient.discovery.build")
    )
    mock_serving = mock_build.return_value.modelServing.return_value
    mock_serving.cmCustom.return_value.execute.return_value = {
        "outputBytes": (
            base64.b64encode(
                json.dumps({"action_chunk": [[7.0]]}).encode("utf-8")
            ).decode("utf-8")
        )
    }

    remote_model = remote_model_interface.RemoteModelInterface(
        serve_id=f"{_GRPC_ENDPOINT_A},my-cloud-serve-id",
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
        task_instruction_key="test_instruction_key",
        proprioceptive_observation_keys=("test_joint_1",),
        image_observation_keys=("test_camera_1",),
        image_compression_jpeg_quality=75,
    )
    self.addCleanup(remote_model.close)

    actions = remote_model.query_model(_observation())

    np.testing.assert_array_equal(actions, [[7.0]])
    self.assertEqual(remote_model.last_endpoint, "my-cloud-serve-id")
    request_body = mock_serving.cmCustom.call_args.kwargs["body"]
    self.assertEqual(request_body["modelId"], "my-cloud-serve-id")
    query = json.loads(base64.b64decode(request_body["inputBytes"]))
    image_bytes = base64.b64decode(query["images/test_camera_1"])
    self.assertEqual(image_bytes[:3], b"\xff\xd8\xff")  # A JPEG.
    self.assertEqual(query["test_joint_1"], [0.0])
    self.assertEqual(query[constants.TASK_INSTRUCTION_ENCODED_OBS_KEY], "pick")

  def test_multiple_endpoints_encode_images_once(self):
    called = [threading.Event(), threading.Event()]

    def answer(index: int) -> Callable[..., object]:
      def generate_content(**kwargs):
        del kwargs
        called[index].set()
        return _robotics_response([[5.0]])

      return generate_content

    clients = [_fake_client(answer(0)), _fake_client(answer(1))]
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}", clients
    )
    update_contents = self.enter_context(
        mock.patch.object(
            genai_robotics,
            "update_robotics_content_to_genai_format",
            wraps=genai_robotics.update_robotics_content_to_genai_format,
        )
    )

    remote_model.query_model(_observation())
    for event in called:
      self.assertTrue(event.wait(_WAIT_SEC))

    update_contents.assert_called_once()
    self.assertIs(
        clients[0].models.generate_content.call_args.kwargs["contents"],
        clients[1].models.generate_content.call_args.kwargs["contents"],
    )

  def test_multiple_endpoints_pass_request_timeout_to_each_client(self):
    _, mock_client_cls = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [
            _fake_client(lambda **kwargs: None),
            _fake_client(lambda **kwargs: None),
        ],
        request_timeout=5,
    )

    self.assertEqual(
        [call.kwargs["timeout"] for call in mock_client_cls.call_args_list],
        [5, 5],
    )

  def test_multiple_endpoints_report_the_lowest_ping(self):
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [
            _fake_client(lambda **kwargs: None, ping_ms=20.0),
            _fake_client(lambda **kwargs: None, ping_ms=12.5),
        ],
    )

    self.assertEqual(remote_model.server_ping_ms, 12.5)

  def test_multiple_endpoints_reset_and_close_every_client(self):
    clients = [
        _fake_client(lambda **kwargs: None),
        _fake_client(lambda **kwargs: None),
    ]
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}", clients
    )

    remote_model.reset()
    remote_model.close()

    for client in clients:
      client.reset.assert_called_once()
      client.close.assert_called_once()

  def test_refresh_connection_skips_busy_endpoints(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)

    def slow(**kwargs):
      del kwargs
      release_slow.wait(_WAIT_SEC)
      return _robotics_response([[1.0]])

    clients = [
        _fake_client(slow),
        _fake_client(lambda **kwargs: _robotics_response([[2.0]])),
    ]
    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}", clients
    )
    remote_model.query_model(_observation())

    remote_model.refresh_connection()

    clients[0].refresh_connection.assert_not_called()
    clients[1].refresh_connection.assert_called_once()

  def test_multiple_endpoints_reject_stateful_connections(self):
    with mock.patch.object(genai_robotics, "Client") as mock_client_cls:
      with self.assertRaisesRegex(ValueError, "cloud_genai_live"):
        remote_model_interface.RemoteModelInterface(
            serve_id="model-a,model-b",
            robotics_api_connection=(
                constants.RoboticsApiConnectionType.CLOUD_GENAI_LIVE
            ),
            task_instruction_key="test_instruction_key",
            proprioceptive_observation_keys=("test_joint_1",),
            image_observation_keys=("test_camera_1",),
            image_compression_jpeg_quality=75,
        )

    mock_client_cls.assert_not_called()

  def test_multiple_local_endpoints_require_grpc_addresses(self):
    with mock.patch.object(genai_robotics, "Client") as mock_client_cls:
      with self.assertRaisesRegex(ValueError, "must be a gRPC address"):
        remote_model_interface.RemoteModelInterface(
            serve_id="10.0.0.5:10100,not-an-address",
            robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
            task_instruction_key="test_instruction_key",
            proprioceptive_observation_keys=("test_joint_1",),
            image_observation_keys=("test_camera_1",),
            image_compression_jpeg_quality=75,
        )

    mock_client_cls.assert_not_called()

  def test_multiple_endpoints_accept_endpoints_serving_the_same_model(self):
    clients = [
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info=_server_info(),
        ),
        _fake_client(
            lambda **kwargs: _robotics_response([[2.0]]),
            server_info=_server_info(),
        ),
    ]

    with self.assertLogs(level="INFO") as logs:
      remote_model, _ = self._create_multi_endpoint_model(
          f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}", clients
      )

    self.assertIsNotNone(remote_model)
    messages = "\n".join(logs.output)
    self.assertIn(f"Endpoint {_GRPC_ENDPOINT_A} server info", messages)
    self.assertIn(f"Endpoint {_GRPC_ENDPOINT_B} server info", messages)
    self.assertIn("checkpoint_path=/checkpoints/step_1000", messages)

  def test_multiple_endpoints_skip_the_check_for_endpoints_without_info(self):
    clients = [
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info=_server_info(),
        ),
        # A direct gRPC server that could not be reached reports no model.
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info={"supported_protocols": ["msgpack", "json"]},
        ),
        # A Cloud endpoint reports no server info at all.
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]), server_info={}
        ),
    ]

    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B},my-cloud-serve-id",
        clients,
        robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
    )

    self.assertIsNotNone(remote_model)

  def test_multiple_endpoints_warn_about_grpc_endpoints_reporting_no_model(
      self,
  ):
    clients = [
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info=_server_info(),
        ),
        # A direct gRPC server whose server info names no model.
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info={
                "server_version": "2.1.0",
                "supported_protocols": ["msgpack", "json"],
            },
        ),
        # A Cloud endpoint never reports a model, which is expected.
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]), server_info={}
        ),
    ]

    with self.assertLogs(level="WARNING") as logs:
      remote_model, _ = self._create_multi_endpoint_model(
          f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B},my-cloud-serve-id",
          clients,
          robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
      )

    self.assertIsNotNone(remote_model)
    warnings = [
        line
        for line in logs.output
        if "did not report model provenance" in line
    ]
    self.assertLen(warnings, 1)
    self.assertIn(f"Endpoint {_GRPC_ENDPOINT_B} did not report", warnings[0])
    self.assertIn("serving_config, checkpoint_path", warnings[0])

  @parameterized.named_parameters(
      dict(testcase_name="serving_config", key="serving_config"),
      dict(testcase_name="checkpoint_path", key="checkpoint_path"),
  )
  def test_multiple_endpoints_reject_endpoints_serving_different_models(
      self, key
  ):
    clients = [
        _fake_client(lambda **kwargs: None, server_info=_server_info()),
        _fake_client(
            lambda **kwargs: None,
            server_info={**_server_info(), key: "something_else"},
        ),
    ]

    with mock.patch.object(genai_robotics, "Client", side_effect=clients):
      with self.assertRaisesRegex(
          ValueError, f"different {key!r} values"
      ) as cm:
        remote_model_interface.RemoteModelInterface(
            serve_id=f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
            robotics_api_connection=constants.RoboticsApiConnectionType.LOCAL,
            task_instruction_key="test_instruction_key",
            proprioceptive_observation_keys=("test_joint_1",),
            image_observation_keys=("test_camera_1",),
            image_compression_jpeg_quality=75,
        )

    self.assertIn("verify_endpoint_equivalence=False", str(cm.exception))
    for client in clients:
      client.close.assert_called_once()

  def test_multiple_endpoints_allow_different_models_when_not_verified(self):
    clients = [
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info=_server_info(serving_config="config_a"),
        ),
        _fake_client(
            lambda **kwargs: _robotics_response([[1.0]]),
            server_info=_server_info(serving_config="config_b"),
        ),
    ]

    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        clients,
        verify_endpoint_equivalence=False,
    )

    np.testing.assert_array_equal(
        remote_model.query_model(_observation()), [[1.0]]
    )

  def test_endpoint_stats_count_the_queries_of_a_single_endpoint(self):
    outcomes = iter([
        _robotics_response([[1.0]]),
        ConnectionError("endpoint is down"),
        # An invalid response fails the query too.
        genai_robotics.RoboticsGenerateContentResponse(
            text=json.dumps({"action": [[1.0]]})
        ),
        _robotics_response([[2.0]]),
    ])

    def generate_content(**kwargs):
      del kwargs
      outcome = next(outcomes)
      if isinstance(outcome, Exception):
        raise outcome
      return outcome

    remote_model, _ = self._create_multi_endpoint_model(
        _GRPC_ENDPOINT_A, [_fake_client(generate_content)]
    )
    self.assertEqual(
        remote_model.endpoint_stats,
        {_GRPC_ENDPOINT_A: endpoint_racer.EndpointStats()},
    )

    remote_model.query_model(_observation())
    with self.assertRaises(ConnectionError):
      remote_model.query_model(_observation())
    with self.assertRaises(ValueError):
      remote_model.query_model(_observation())
    remote_model.query_model(_observation())

    self.assertEqual(
        remote_model.endpoint_stats,
        {_GRPC_ENDPOINT_A: endpoint_racer.EndpointStats(wins=2, failures=2)},
    )

  def test_endpoint_stats_count_wins_and_failures_per_endpoint(self):
    def down(**kwargs):
      del kwargs
      raise ConnectionError("endpoint is down")

    remote_model, _ = self._create_multi_endpoint_model(
        f"{_GRPC_ENDPOINT_A},{_GRPC_ENDPOINT_B}",
        [
            _fake_client(down),
            _fake_client(lambda **kwargs: _robotics_response([[1.0]])),
        ],
    )

    remote_model.query_model(_observation())

    # The failing endpoint may still be recording its failure.
    _wait_until(
        lambda: remote_model.endpoint_stats[_GRPC_ENDPOINT_A].failures == 1
    )
    self.assertEqual(
        remote_model.endpoint_stats,
        {
            _GRPC_ENDPOINT_A: endpoint_racer.EndpointStats(wins=0, failures=1),
            _GRPC_ENDPOINT_B: endpoint_racer.EndpointStats(wins=1, failures=0),
        },
    )


if __name__ == "__main__":
  absltest.main()
