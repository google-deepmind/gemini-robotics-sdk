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

import asyncio
import json
import ssl
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google.genai import types as genai_types
import numpy as np

from safari_sdk.model import genai_live_bidi_session


class GenaiLiveBidiSessionTest(parameterized.TestCase):
  """Tests for build_genai_http_options and GenaiLiveBidiSession."""

  @parameterized.named_parameters(
      dict(
          testcase_name="default_base_url",
          model_id="models/gemini-robotics",
          genai_base_url=None,
      ),
      dict(
          testcase_name="custom_base_url",
          model_id="models/gemini-robotics",
          genai_base_url="https://localhost:8301",
      ),
  )
  def test_create(self, model_id, genai_base_url):
    with mock.patch("google.genai.Client") as mock_genai_client:
      session = genai_live_bidi_session.GenaiLiveBidiSession.create(
          model_id=model_id,
          api_key="test_live_key",
          timeout=20.0,
          genai_base_url=genai_base_url,
      )
      self.assertIsInstance(
          session, genai_live_bidi_session.GenaiLiveBidiSession
      )
      self.assertEqual(session._model_id, model_id)
      self.assertEqual(session._api_key, "test_live_key")
      mock_genai_client.assert_called_once()
      _, kwargs = mock_genai_client.call_args
      self.assertEqual(kwargs["http_options"].base_url, genai_base_url)

  def test_build_genai_http_options_tls_and_url(self):
    opts = genai_live_bidi_session.build_genai_http_options(
        base_url="https://localhost:8301",
        api_version="v1beta",
        tls_verify=False,
    )
    self.assertEqual(opts.base_url, "https://localhost:8301")
    self.assertEqual(opts.api_version, "v1beta")
    self.assertIsNotNone(opts.async_client_args)
    assert opts.async_client_args is not None
    ssl_ctx = opts.async_client_args["ssl"]
    self.assertFalse(ssl_ctx.check_hostname)
    self.assertEqual(ssl_ctx.verify_mode, ssl.CERT_NONE)

  def test_create_missing_api_key_raises(self):
    with (
        mock.patch.object(
            genai_live_bidi_session._API_KEY_GEMINI,
            "get_optional_value",
            return_value=None,
        ),
        self.assertRaisesRegex(ValueError, "api_key is required"),
    ):
      genai_live_bidi_session.GenaiLiveBidiSession.create(
          model_id="models/gemini-robotics"
      )

  def test_genai_live_bidi_session_lifecycle_and_live_config(self):
    mock_client = mock.MagicMock()
    mock_live_session = mock.MagicMock()

    sent_turns = []

    async def fake_send_client_content(*, turns, turn_complete):
      sent_turns.append((turns, turn_complete))

    async def fake_receive():
      msg = mock.MagicMock()
      msg.server_content.model_turn.parts = [
          genai_types.Part(text=json.dumps({"action_chunk": [[0.25, -0.25]]}))
      ]
      msg.server_content.output_transcription = None
      yield msg

    mock_live_session.send_client_content = fake_send_client_content
    mock_live_session.receive = fake_receive

    class FakeConnection:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    mock_client.aio.live.connect.return_value = FakeConnection()
    custom_config = genai_types.LiveConnectConfig(
        system_instruction=genai_types.Content(
            parts=[genai_types.Part(text="robot embodiment config")]
        )
    )
    session = genai_live_bidi_session.GenaiLiveBidiSession(
        client=mock_client,
        model_id="models/gemini-robotics",
        timeout=5.0,
        api_key="test_key",
        live_config=custom_config,
    )
    self.assertEqual(
        session.session_state, genai_live_bidi_session.SessionState.IDLE
    )
    self.assertFalse(session.is_active)
    self.assertFalse(session.is_closed)

    session.start(handshake_timeout=5.0)
    self.assertEqual(
        session.session_state, genai_live_bidi_session.SessionState.ACTIVE
    )
    self.assertTrue(session.is_active)
    mock_client.aio.live.connect.assert_called_once_with(
        model="models/gemini-robotics", config=custom_config
    )

    img = np.zeros((4, 4, 3), dtype=np.uint8)
    obs_json = json.dumps({"images/cam_0": 0, "task_instruction": "pick"})
    parts, encode_time_ms = genai_live_bidi_session.encode_observation_parts(
        [img, obs_json], image_compression_jpeg_quality=80
    )
    self.assertGreaterEqual(encode_time_ms, 0.0)
    request_id = session.send_observation(parts)
    resp = session.get_response(request_id, timeout=5.0)
    self.assertTrue(resp.final_chunk)
    self.assertEqual(
        json.loads(resp.output_bytes), {"action_chunk": [[0.25, -0.25]]}
    )
    self.assertIsNotNone(session.last_backend_request_time)
    self.assertIsNotNone(session.last_backend_response_time)
    self.assertLen(sent_turns, 1)
    turns, turn_complete = sent_turns[0]
    self.assertTrue(turn_complete)
    self.assertLen(turns.parts, 2)
    self.assertEqual(turns.parts[0].inline_data.display_name, "cam_0")
    self.assertEqual(
        json.loads(turns.parts[1].text), {"task_instruction": "pick"}
    )

    session.close()
    self.assertEqual(
        session.session_state, genai_live_bidi_session.SessionState.CLOSED
    )
    self.assertFalse(session.is_active)
    self.assertTrue(session.is_closed)
    with self.assertRaisesRegex(RuntimeError, "Cannot restart a closed"):
      session.start()

  def test_genai_live_bidi_session_close_unblocks_waiter(self):
    mock_client = mock.MagicMock()
    mock_live_session = mock.MagicMock()

    async def slow_send_client_content(*, turns, turn_complete):
      del turns, turn_complete
      await asyncio.sleep(10.0)

    mock_live_session.send_client_content = slow_send_client_content

    class FakeConnection:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    mock_client.aio.live.connect.return_value = FakeConnection()
    session = genai_live_bidi_session.GenaiLiveBidiSession(
        client=mock_client,
        model_id="models/gemini-robotics",
        timeout=5.0,
        api_key="test_key",
    )
    session.start(handshake_timeout=5.0)
    request_id = session.send_observation(
        [genai_types.Part(text='{"task_instruction": "pick"}')]
    )

    def close_later():
      time.sleep(0.05)
      session.close(timeout=0.2)

    closer = threading.Thread(target=close_later)
    closer.start()
    with self.assertRaisesRegex(RuntimeError, "closed while waiting"):
      session.get_response(request_id, timeout=5.0)
    closer.join()


if __name__ == "__main__":
  absltest.main()
