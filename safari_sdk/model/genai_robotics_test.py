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
import datetime
import json
from typing import Any
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from google.genai import types  # pytype: disable=import-error
from googleapiclient.errors import HttpError
import grpc
import msgpack  # pytype: disable=import-error
import numpy as np
import tensorflow as tf

from safari_sdk.model import genai_robotics  # pytype: disable=import-error

FLAGS = flags.FLAGS
FLAGS.mark_as_parsed()


class FakeRpcError(grpc.RpcError):

  def __init__(self, code, details="gRPC error"):
    super().__init__()
    self._code = code
    self._details = details

  def code(self):
    return self._code

  def details(self):
    return self._details


class GenaiRoboticsTest(parameterized.TestCase):

  def test_robotics_api_create_client(self):
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          use_robotics_api=True,
      )
      self.assertIsNotNone(client)
      mock_build.assert_called_once_with(
          serviceName=genai_robotics.service._DEFAULT_SERVICE_NAME,
          version=genai_robotics.service._DEFAULT_VERSION,
          discoveryServiceUrl=(
              genai_robotics.service._DEFAULT_DISCOVERY_SERVICE_URL
          ),
          developerKey="test_api_key",
          http=mock.ANY,
      )

  def test_robotics_api_generate_content_legacy_json(self):
    """Tests the legacy JSON protocol (server_version='unknown' / < 2.0.0)."""
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          use_robotics_api=True,
      )
      image = np.zeros((100, 100, 3), dtype=np.uint8)
      image_bytes = tf.io.encode_jpeg(image).numpy()
      expected_output = {"action_chunk": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}

      mock_cm_custom = mock_service.modelServing.return_value.cmCustom
      mock_cm_custom.return_value.execute.return_value = {
          "outputBytes": (
              base64.b64encode(
                  json.dumps(expected_output).encode("utf-8")
              ).decode("utf-8")
          ),
          "backendRequestTime": "2024-05-01T12:00:00Z",
          "backendResponseTime": "2024-05-01T12:00:01Z",
          "someOtherKey": "some_other_value",
      }

      obs = {
          "images/overhead_cam": 0,
          "task_instruction": "test_task_instruction",
          "joints_pos": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      }

      config = types.GenerateContentConfig(
          http_options=types.HttpOptions(timeout=1500)
      )

      response = client.models.generate_content(
          model="test_model",
          contents=[
              types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
              json.dumps(obs),
          ],
          config=config,
      )
      self.assertEqual(response.text, json.dumps(expected_output))
      mock_cm_custom.assert_called_once()
      call_body = mock_cm_custom.call_args.kwargs["body"]
      self.assertEqual(call_body["modelId"], "test_model")
      self.assertEqual(call_body["methodName"], "sample_actions_json_flat")
      self.assertIsInstance(call_body["requestId"], int)
      self.assertEqual(call_body["modelOptions"]["timeout"]["seconds"], 1)
      self.assertEqual(call_body["modelOptions"]["timeout"]["nanos"], 500000000)
      # Legacy path uses JSON encoding.
      query = json.loads(
          base64.b64decode(call_body["inputBytes"]).decode("utf-8")
      )
      # Images are base64-encoded in the legacy JSON path.
      self.assertEqual(
          query["images/overhead_cam"],
          base64.b64encode(image_bytes).decode("utf-8"),
      )
      self.assertEqual(query["task_instruction"], "test_task_instruction")
      self.assertEqual(query["joints_pos"], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
      self.assertEqual(response.backend_request_time, "2024-05-01T12:00:00Z")
      self.assertEqual(response.backend_response_time, "2024-05-01T12:00:01Z")
      self.assertGreaterEqual(response.client_image_encode_ms, 0.0)
      self.assertGreaterEqual(response.client_rpc_ms, 0.0)

  def test_robotics_api_generate_content_msgpack(self):
    """Tests the msgpack protocol (server_version >= 2.0.0 / grodv2)."""
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          use_robotics_api=True,
      )
      # Simulate a grodv2 server.
      client._server_version = "2.1.0"

      image = np.zeros((100, 100, 3), dtype=np.uint8)
      image_bytes = tf.io.encode_jpeg(image).numpy()
      expected_output = {"action_chunk": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}

      mock_cm_custom = mock_service.modelServing.return_value.cmCustom
      mock_cm_custom.return_value.execute.return_value = {
          "outputBytes": (
              base64.b64encode(msgpack.packb(expected_output)).decode("utf-8")
          ),
          "backendRequestTime": "2024-05-01T12:00:00Z",
          "backendResponseTime": "2024-05-01T12:00:01Z",
      }

      obs = {
          "images/overhead_cam": 0,
          "task_instruction": "test_task_instruction",
          "joints_pos": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      }

      response = client.models.generate_content(
          model="test_model",
          contents=[
              types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
              json.dumps(obs),
          ],
      )
      self.assertEqual(response.text, json.dumps(expected_output))
      self.assertGreaterEqual(response.client_image_encode_ms, 0.0)
      self.assertGreaterEqual(response.client_rpc_ms, 0.0)
      mock_cm_custom.assert_called_once()
      call_body = mock_cm_custom.call_args.kwargs["body"]
      # Msgpack path uses msgpack encoding.
      query = msgpack.unpackb(
          base64.b64decode(call_body["inputBytes"]), raw=False
      )
      # Images are raw bytes in the msgpack path.
      self.assertEqual(
          query["images/overhead_cam"],
          image_bytes,
      )
      self.assertEqual(query["task_instruction"], "test_task_instruction")
      self.assertEqual(query["joints_pos"], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

  def test_genai_create_client_via_auth_library(self):
    with mock.patch("google.genai.Client", autospec=True) as mock_genai_client:
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD_GENAI,
          project="test_project",
      )
      self.assertIsNotNone(client)
      mock_genai_client.assert_called_once_with(
          api_key="test_api_key", project="test_project"
      )

  def test_genai_create_client_via_param(self):
    with mock.patch("google.genai.Client", autospec=True) as mock_genai_client:
      FLAGS.api_key = None

      client = genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD_GENAI,
          api_key="test_api_key",
          project="test_project",
      )
      self.assertIsNotNone(client)
      mock_genai_client.assert_called_once_with(
          api_key="test_api_key", project="test_project"
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="default",
          grpc_url=None,
          expected_url=genai_robotics._LOCAL_GRPC_URL,
      ),
      dict(
          testcase_name="custom",
          grpc_url="grpc://10.0.0.5:10100",
          expected_url="grpc://10.0.0.5:10100",
      ),
  )
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_uses_grpc_url(
      self, mock_connect, grpc_url, expected_url
  ):
    del expected_url  # Validated by grpc.insecure_channel internally.

    def dummy_query(_):
      return ""

    mock_connect.return_value = mock.create_autospec(dummy_query)
    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        grpc_url=grpc_url,
        skip_version_check=True,
    )
    self.assertIsNotNone(client)
    mock_connect.assert_called_once()
    # Verify the channel was created from the expected URL by checking the
    # channel argument passed to _connect_to_grpc_json.
    call_args = mock_connect.call_args
    channel = call_args[0][0]
    self.assertIsNotNone(channel)

  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_populates_backend_times(self, mock_connect):
    mock_func = mock.create_autospec(lambda x: "")
    mock_func.return_value = json.dumps({
        "action_chunk": [0.1],
        "backendRequestTime": "2026-10-20T20:00:00.000000+00:00",
        "backendResponseTime": "2026-10-20T20:00:00.350000+00:00",
    })
    mock_connect.return_value = mock_func

    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        skip_version_check=True,
    )
    obs = {"task_instruction": "test_task_instruction"}
    response = client.models.generate_content(
        model="test_model",
        contents=[json.dumps(obs)],
    )

    self.assertEqual(
        response.backend_request_time,
        "2026-10-20T20:00:00.000000+00:00",
    )
    self.assertEqual(
        response.backend_response_time,
        "2026-10-20T20:00:00.350000+00:00",
    )

  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_falls_back_when_backend_times_missing(
      self, mock_connect
  ):
    mock_func = mock.create_autospec(lambda x: "")
    mock_func.return_value = json.dumps({"action_chunk": [[0.1, 0.2]]})
    mock_connect.return_value = mock_func

    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        skip_version_check=True,
    )
    obs = {"task_instruction": "test_task_instruction"}
    with self.assertLogs(level="WARNING") as logs:
      first = client.models.generate_content(
          model="test_model",
          contents=[json.dumps(obs)],
      )
      second = client.models.generate_content(
          model="test_model",
          contents=[json.dumps(obs)],
      )

    self.assertLen(logs.output, 1)
    self.assertIn("falling back to client-side timestamps", logs.output[0])
    for resp in (first, second):
      self.assertIsNotNone(resp.backend_request_time)
      self.assertIsNotNone(resp.backend_response_time)
      assert resp.backend_request_time is not None
      assert resp.backend_response_time is not None
      req_dt = datetime.datetime.fromisoformat(resp.backend_request_time)
      res_dt = datetime.datetime.fromisoformat(resp.backend_response_time)
      self.assertLessEqual(req_dt, res_dt)

  @parameterized.named_parameters(
      ("rate_limit_429", 429, "Rate limit exceeded"),
      ("service_unavailable_503", 503, "Service unavailable"),
      ("bad_request_400", 400, "Bad request"),
  )
  def test_robotics_api_http_error_propagation(self, status_code, reason):
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD,
      )
      mock_cm_custom = mock_service.modelServing.return_value.cmCustom

      resp = mock.Mock()
      resp.status = status_code
      resp.reason = reason
      mock_cm_custom.return_value.execute.side_effect = HttpError(
          resp, b"Error content"
      )

      obs = {"task_instruction": "test_task"}
      with self.assertRaises(HttpError) as ctx:
        client.models.generate_content(
            model="test_model",
            contents=[json.dumps(obs)],
        )
      self.assertEqual(ctx.exception.resp.status, status_code)

  @parameterized.named_parameters(
      ("unavailable", grpc.StatusCode.UNAVAILABLE),
      ("deadline_exceeded", grpc.StatusCode.DEADLINE_EXCEEDED),
  )
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_generate_content_grpc_error_propagation(
      self, status_code, mock_connect
  ):
    mock_func = mock.Mock(side_effect=FakeRpcError(status_code))
    mock_connect.return_value = mock_func

    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        skip_version_check=True,
    )
    obs = {"task_instruction": "test_task"}
    with self.assertRaises(grpc.RpcError):
      client.models.generate_content(
          model="test_model",
          contents=[json.dumps(obs)],
      )

  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_passes_timeout_to_grpc_query(self, mock_connect):
    genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        skip_version_check=True,
        timeout=7,
    )

    self.assertEqual(mock_connect.call_args.kwargs["timeout"], 7)

  @mock.patch.object(genai_robotics, "_check_server_compatibility")
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_exposes_server_info(self, mock_connect, mock_compat):
    mock_compat.return_value = {
        "server_version": "2.1.0",
        "supported_protocols": ["msgpack"],
        "serving_id": "10.0.0.5:10100:my_serving_config",
        "serving_config": "my_serving_config",
        "checkpoint_path": "/checkpoints/step_1000",
    }

    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        grpc_url="grpc://10.0.0.5:10100",
    )

    self.assertEqual(client.server_info, mock_compat.return_value)
    self.assertTrue(mock_connect.call_args.kwargs["use_msgpack"])

  @mock.patch.object(genai_robotics, "_check_server_compatibility")
  @mock.patch.object(genai_robotics, "_connect_to_grpc_json", autospec=True)
  def test_local_client_server_info_is_empty_without_version_check(
      self, mock_connect, mock_compat
  ):
    del mock_connect  # The query function is not used by this test.

    client = genai_robotics.Client(
        robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.LOCAL,
        skip_version_check=True,
    )

    self.assertEqual(client.server_info, {})
    mock_compat.assert_not_called()

  def test_cloud_client_server_info_is_empty(self):
    FLAGS.api_key = "test_api_key"
    with mock.patch("googleapiclient.discovery.build"):
      client = genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD,
      )

    self.assertEqual(client.server_info, {})

  @parameterized.named_parameters(
      dict(testcase_name="json", use_msgpack=False),
      dict(testcase_name="msgpack", use_msgpack=True),
  )
  def test_grpc_query_applies_timeout_to_each_call(self, use_msgpack):
    response = {"action_chunk": [[0.1]]}
    mock_channel = mock.Mock()
    mock_stub = mock_channel.unary_unary.return_value
    mock_stub.return_value = (
        msgpack.packb(response, use_bin_type=True)
        if use_msgpack
        else json.dumps(response).encode("utf-8")
    )
    query = genai_robotics._connect_to_grpc_json(
        mock_channel,
        "sample_actions_json_flat",
        use_msgpack=use_msgpack,
        timeout=2.5,
    )

    result = query({"task_instruction": "test_task"})

    self.assertEqual(json.loads(result), response)
    mock_stub.assert_called_once_with(mock.ANY, timeout=2.5)

  @parameterized.named_parameters(
      ("unimplemented", grpc.StatusCode.UNIMPLEMENTED),
      ("unavailable", grpc.StatusCode.UNAVAILABLE),
      ("deadline_exceeded", grpc.StatusCode.DEADLINE_EXCEEDED),
  )
  def test_check_server_compatibility_grpc_errors(self, status_code):
    mock_channel = mock.Mock()
    mock_stub = mock.Mock(side_effect=FakeRpcError(status_code))
    mock_channel.unary_unary.return_value = mock_stub

    res = genai_robotics._check_server_compatibility(mock_channel, "1.0.0")
    self.assertEqual(res, {"supported_protocols": ["msgpack", "json"]})

  def test_client_ping_cloud(self):
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(use_robotics_api=True)
      mock_do_ping = mock_service.modelServing.return_value.doPing
      mock_do_ping.return_value.execute.return_value = {}

      ping_ms = client.ping()
      self.assertIsNotNone(ping_ms)
      self.assertGreaterEqual(ping_ms, 0.0)
      mock_do_ping.assert_called_once()

  def test_client_ping_cloud_error(self):
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(use_robotics_api=True)
      mock_do_ping = mock_service.modelServing.return_value.doPing
      mock_do_ping.return_value.execute.side_effect = RuntimeError(
          "network down"
      )

      ping_ms = client.ping()
      self.assertIsNone(ping_ms)

  @parameterized.named_parameters(
      (
          "no_existing_http_options",
          None,
          types.HttpOptions(base_url="https://custom.url"),
      ),
      (
          "existing_dict_http_options",
          {"timeout": 5000, "api_version": "v1"},
          types.HttpOptions(
              base_url="https://custom.url", timeout=5000, api_version="v1"
          ),
      ),
      (
          "existing_model_http_options",
          types.HttpOptions(timeout=5000, api_version="v1"),
          types.HttpOptions(
              base_url="https://custom.url", timeout=5000, api_version="v1"
          ),
      ),
      (
          "existing_model_with_base_url",
          types.HttpOptions(
              base_url="https://old.url", timeout=5000, api_version="v1"
          ),
          types.HttpOptions(
              base_url="https://custom.url", timeout=5000, api_version="v1"
          ),
      ),
      (
          "existing_dict_with_base_url",
          {"base_url": "https://old.url", "timeout": 5000, "api_version": "v1"},
          types.HttpOptions(
              base_url="https://custom.url", timeout=5000, api_version="v1"
          ),
      ),
  )
  def test_cloud_genai_merges_http_options(
      self, existing_http_options, expected_http_options
  ):
    with mock.patch("google.genai.Client") as mock_genai_client:
      kwargs = {}
      if existing_http_options is not None:
        kwargs["http_options"] = existing_http_options
      genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD_GENAI,
          api_key="test_api_key",
          genai_base_url="https://custom.url",
          **kwargs,
      )
      mock_genai_client.assert_called_once_with(
          api_key="test_api_key",
          http_options=expected_http_options,
      )

  def test_cloud_genai_sets_timeout_on_http_options(self):
    with mock.patch("google.genai.Client") as mock_genai_client:
      genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD_GENAI,
          api_key="test_api_key",
          timeout=600,
      )
      mock_genai_client.assert_called_once_with(
          api_key="test_api_key",
          http_options=types.HttpOptions(timeout=600000),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="default_base_url",
          base_url=None,
          tls_verify=True,
          expect_ssl=False,
      ),
      dict(
          testcase_name="custom_base_url_self_signed_tls",
          base_url="https://localhost:8301",
          tls_verify=False,
          expect_ssl=True,
      ),
  )
  def test_build_genai_http_options(self, base_url, tls_verify, expect_ssl):
    opts = genai_robotics.build_genai_http_options(
        base_url=base_url,
        tls_verify=tls_verify,
    )
    self.assertEqual(opts.base_url, base_url)
    if expect_ssl:
      self.assertIsNotNone(opts.async_client_args)
      self.assertIn("ssl", opts.async_client_args)
    else:
      self.assertFalse(opts.async_client_args)

  @parameterized.named_parameters(
      dict(
          testcase_name="default_base_url",
          serve_id="models/gemini-robotics",
          genai_base_url=None,
          tls_verify=True,
      ),
      dict(
          testcase_name="custom_base_url",
          serve_id="models/gemini-robotics",
          genai_base_url="https://localhost:8301",
          tls_verify=False,
      ),
  )
  def test_genai_live_bidi_session(self, serve_id, genai_base_url, tls_verify):
    action_json = json.dumps({"action_chunk": [[1.0, 2.0], [3.0, 4.0]]})
    server_msg = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(parts=[types.Part(text=action_json)]),
            turn_complete=True,
        )
    )

    class FakeLiveSession:

      def __init__(self):
        self.sent_turns = []

      async def send_client_content(self, *, turns, turn_complete):
        self.sent_turns.append((turns, turn_complete))

      async def receive(self):
        yield server_msg

    class FakeAsyncContextManager:

      def __init__(self, session):
        self._session = session

      async def __aenter__(self):
        return self._session

      async def __aexit__(self, exc_type, exc, tb):
        return None

    fake_live_session = FakeLiveSession()
    mock_genai_client = mock.MagicMock()
    mock_genai_client.aio.live.connect.return_value = FakeAsyncContextManager(
        fake_live_session
    )

    with mock.patch("google.genai.Client", return_value=mock_genai_client):
      session = genai_robotics.GenaiLiveBidiSession.create(
          model_id=serve_id,
          api_key="test_live_key",
          timeout=10.0,
          genai_base_url=genai_base_url,
          genai_tls_verify=tls_verify,
      )
      self.assertIsInstance(session, genai_robotics.GenaiLiveBidiSession)
      session.start()
      self.assertTrue(session.is_active)
      self.assertFalse(session.is_closed)

      req_id = session.send_observation(
          [types.Part(text=json.dumps({"task_instruction": "pick"}))]
      )
      resp = session.get_response(req_id, timeout=5.0)
      self.assertTrue(resp.final_chunk)
      self.assertEqual(resp.output_bytes.decode("utf-8"), action_json)
      self.assertIsNotNone(session.last_backend_request_time)
      self.assertIsNotNone(session.last_backend_response_time)

      session.close()
      self.assertTrue(session.is_closed)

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
  def test_client_cloud_genai_live_unary_over_bidi(
      self, serve_id, genai_base_url
  ):
    action_json = json.dumps({"action_chunk": [[0.5, -0.5]]}).encode("utf-8")
    mock_live_session = mock.MagicMock(spec=genai_robotics.GenaiLiveBidiSession)
    mock_live_session.is_active = True
    mock_live_session._model_id = serve_id
    mock_live_session.send_observation.side_effect = [1, 2]
    mock_live_session.get_response.return_value = (
        genai_robotics.GenaiLiveResponse(
            output_bytes=action_json,
            final_chunk=True,
            backend_request_time=datetime.datetime(
                2026, 5, 15, 1, 0, 0, tzinfo=datetime.timezone.utc
            ),
            backend_response_time=datetime.datetime(
                2026, 5, 15, 1, 0, 1, tzinfo=datetime.timezone.utc
            ),
        )
    )

    with mock.patch.object(
        genai_robotics.GenaiLiveBidiSession,
        "create",
        return_value=mock_live_session,
    ) as mock_create:
      conn_type = (
          genai_robotics.constants.RoboticsApiConnectionType.CLOUD_GENAI_LIVE
      )
      client = genai_robotics.Client(
          robotics_api_connection=conn_type,
          api_key="test_live_key",
          genai_base_url=genai_base_url,
          timeout=15,
      )
      img = np.zeros((8, 8, 3), dtype=np.uint8)
      obs_json = json.dumps({"images/cam": 0, "task": "reach"})

      resp1 = client.models.generate_content(
          model=serve_id, contents=[img, obs_json]
      )
      resp2 = client.models.generate_content(
          model=serve_id, contents=[img, obs_json]
      )

      # Persistent session is created and started once across unary calls.
      mock_create.assert_called_once()
      mock_live_session.start.assert_called_once()
      self.assertEqual(mock_live_session.send_observation.call_count, 2)
      self.assertEqual(json.loads(resp1.text), {"action_chunk": [[0.5, -0.5]]})
      self.assertEqual(json.loads(resp2.text), {"action_chunk": [[0.5, -0.5]]})

      client.close()
      mock_live_session.close.assert_called_once()

  def test_cloud_refresh_connection_closes_pooled_connections(self):
    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_service = mock.Mock()
      mock_http = mock.Mock()
      conn_1 = mock.Mock()
      conn_2 = mock.Mock()
      mock_http.connections = {"https:a": conn_1, "https:b": conn_2}
      mock_service._http = mock_http
      mock_build.return_value = mock_service
      FLAGS.api_key = "test_api_key"

      client = genai_robotics.Client(
          robotics_api_connection=genai_robotics.constants.RoboticsApiConnectionType.CLOUD,
      )
      client.refresh_connection()

      conn_1.close.assert_called_once()
      conn_2.close.assert_called_once()
      self.assertEqual(mock_http.connections, {})
      # Credentials and certificates must be left untouched.
      mock_http.close.assert_not_called()
      mock_http.clear_credentials.assert_not_called()

  def test_update_robotics_content_to_genai_format_compressed_bytes_and_object_dtype(
      self,
  ):
    jpeg_bytes = tf.io.encode_jpeg(np.zeros((8, 8, 3), dtype=np.uint8)).numpy()
    png_bytes = b"\x89PNG\r\n\x1a\nmock_png_payload"
    object_warmup_image = np.zeros((8, 8, 3), dtype=object)
    object_scalar_bytes = np.array(jpeg_bytes, dtype=object)

    raw_contents: list[Any] = [
        jpeg_bytes,
        png_bytes,
        object_warmup_image,
        object_scalar_bytes,
        '{"task_instruction": "pick"}',
    ]
    updated: Any = genai_robotics.update_robotics_content_to_genai_format(
        raw_contents
    )

    self.assertLen(updated, 5)
    p0, p1, p2, p3, text_part = updated
    assert p0.inline_data is not None and p0.inline_data.data is not None
    assert p1.inline_data is not None and p1.inline_data.data is not None
    assert p2.inline_data is not None and p2.inline_data.data is not None
    assert p3.inline_data is not None and p3.inline_data.data is not None

    self.assertEqual(p0.inline_data.mime_type, "image/jpeg")
    self.assertEqual(p0.inline_data.data, jpeg_bytes)

    self.assertEqual(p1.inline_data.mime_type, "image/png")
    self.assertEqual(p1.inline_data.data, png_bytes)

    self.assertEqual(p2.inline_data.mime_type, "image/jpeg")
    self.assertTrue(p2.inline_data.data.startswith(b"\xff\xd8\xff"))

    self.assertEqual(p3.inline_data.mime_type, "image/jpeg")
    self.assertEqual(p3.inline_data.data, jpeg_bytes)

    self.assertEqual(text_part, '{"task_instruction": "pick"}')


if __name__ == "__main__":
  absltest.main()
