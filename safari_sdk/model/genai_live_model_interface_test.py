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

import datetime
import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from safari_sdk.model import genai_live_bidi_session
from safari_sdk.model import genai_live_model_interface


def _make_observation() -> dict[str, np.ndarray]:
  return {
      "test_instruction": np.array("pick up cube"),
      "test_joint_1": np.array([1.0, 2.0, 3.0]),
      "test_camera_1": np.zeros((4, 4, 3), dtype=np.uint8),
  }


def _make_interface(
    genai_base_url: str | None = None,
) -> genai_live_model_interface.GenaiLiveRemoteModelInterface:
  return genai_live_model_interface.GenaiLiveRemoteModelInterface(
      serve_id="models/gemini-robotics",
      task_instruction_key="test_instruction",
      proprioceptive_observation_keys=("test_joint_1",),
      image_observation_keys=("test_camera_1",),
      image_compression_jpeg_quality=80,
      request_timeout=15.0,
      genai_base_url=genai_base_url,
      api_key="test_live_key",
  )


class GenaiLiveModelInterfaceTest(parameterized.TestCase):
  """Unit tests for GenaiLiveRemoteModelInterface."""

  def test_invalid_timeout_raises(self):
    with self.assertRaisesRegex(ValueError, "request_timeout must be positive"):
      genai_live_model_interface.GenaiLiveRemoteModelInterface(
          serve_id="models/gemini-robotics",
          task_instruction_key="test_instruction",
          proprioceptive_observation_keys=("test_joint_1",),
          image_observation_keys=("test_camera_1",),
          request_timeout=0.0,
      )

  @mock.patch.object(
      genai_live_bidi_session.GenaiLiveBidiSession,
      "create",
      autospec=True,
  )
  def test_reset_and_streaming_query_model(self, mock_live_create):
    mock_session = mock.create_autospec(
        genai_live_bidi_session.GenaiLiveBidiSession, instance=True
    )
    t_req = datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    t_res = datetime.datetime(
        2026, 1, 1, 0, 0, 0, 50000, tzinfo=datetime.timezone.utc
    )
    mock_session.last_backend_request_time = t_req
    mock_session.last_backend_response_time = t_res
    mock_session.send_observation.return_value = 11
    mock_session.get_response.return_value = (
        genai_live_bidi_session.GenaiLiveResponse(
            output_bytes=json.dumps({
                "action_chunk": [[1.0, 2.0], [3.0, 4.0]],
                "rng_key": [7, 8],
            }).encode("utf-8"),
            final_chunk=True,
            backend_request_time=t_req,
            backend_response_time=t_res,
        )
    )
    mock_live_create.return_value = mock_session

    model = _make_interface(genai_base_url="https://localhost:8301")
    model.reset()
    mock_live_create.assert_called_once()
    _, create_kwargs = mock_live_create.call_args
    self.assertEqual(create_kwargs["model_id"], "models/gemini-robotics")
    self.assertEqual(create_kwargs["timeout"], 15.0)
    self.assertEqual(create_kwargs["genai_base_url"], "https://localhost:8301")
    mock_session.start.assert_called_once_with(handshake_timeout=15.0)

    horizon = model.query_model(_make_observation())
    a0 = horizon.take_next_action()
    a1 = horizon.take_next_action()
    np.testing.assert_allclose(a0, [1.0, 2.0])
    np.testing.assert_allclose(a1, [3.0, 4.0])
    self.assertTrue(horizon.is_exhausted)

    telemetry = horizon.telemetry
    self.assertIs(model.get_telemetry(), telemetry)
    latency_ms = telemetry.latency_ms()
    self.assertIsNotNone(latency_ms["remote_inference_ms"])
    self.assertAlmostEqual(latency_ms["remote_inference_ms"], 50.0, places=3)
    self.assertIsNotNone(latency_ms["client_processing_ms"])
    self.assertIsNotNone(latency_ms["inference_total_ms"])
    self.assertEqual(telemetry.rng_key, [7, 8])

    model.close()
    mock_session.close.assert_called_once()

  @mock.patch.object(
      genai_live_bidi_session.GenaiLiveBidiSession,
      "create",
      autospec=True,
  )
  def test_query_model_unary_opens_session_and_returns_full_chunk(
      self, mock_live_create
  ):
    mock_session = mock.create_autospec(
        genai_live_bidi_session.GenaiLiveBidiSession, instance=True
    )
    mock_session.last_backend_request_time = None
    mock_session.last_backend_response_time = None
    mock_session.send_observation.return_value = 1
    mock_session.get_response.return_value = (
        genai_live_bidi_session.GenaiLiveResponse(
            output_bytes=json.dumps(
                {"action_chunk": [[0.5, 1.5], [2.5, 3.5]]}
            ).encode("utf-8"),
            final_chunk=True,
        )
    )
    mock_live_create.return_value = mock_session

    model = _make_interface()
    actions = model.query_model_unary(_make_observation())
    mock_session.start.assert_called_once()
    np.testing.assert_allclose(actions, [[0.5, 1.5], [2.5, 3.5]])
    model.close()


if __name__ == "__main__":
  absltest.main()
