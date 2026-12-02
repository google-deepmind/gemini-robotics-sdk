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

"""Gemini Live API bidirectional streaming session for Robotics."""

import asyncio
from collections.abc import Sequence
import contextlib
import dataclasses
import datetime
import enum
import json
import os
import queue
import ssl
import threading
import time
from typing import Any

from absl import flags
from google import genai
from google.genai import live as genai_live
from google.genai import types as genai_types
from typing_extensions import Self

from safari_sdk import config
from safari_sdk.model import constants
from safari_sdk.model import payload_codec

_API_KEY_GEMINI = config.define_api_key_gemini_config()
_GENAI_BASE_URL = flags.DEFINE_string(
    name="genai_base_url",
    default=None,
    help="Base URL override for the Gemini API (e.g. https://<host>:8301).",
)
_GENAI_API_VERSION = flags.DEFINE_string(
    name="genai_api_version",
    default=None,
    help="API version override for the Gemini Live API (e.g. v1beta).",
)
_GENAI_TLS_VERIFY = flags.DEFINE_bool(
    name="genai_tls_verify",
    default=True,
    help="Whether to verify TLS certificates for Gemini Live connections.",
)
_GENAI_TLS_CA_CERT = flags.DEFINE_string(
    name="genai_tls_ca_cert",
    default=None,
    help="Optional path to a custom CA certificate bundle (PEM).",
)

# Bound on the initial Live WebSocket setup/setup_complete handshake.
DEFAULT_HANDSHAKE_TIMEOUT_SEC = 30.0

# Default timeout in seconds when closing a Gemini Live WebSocket session.
_DEFAULT_LIVE_CLOSE_TIMEOUT_SEC = 5.0


class SessionState(enum.Enum):
  """Lifecycle states of a `GenaiLiveBidiSession`."""

  IDLE = "idle"
  ACTIVE = "active"
  CLOSED = "closed"


def build_genai_http_options(
    base_url: str | None = None,
    api_version: str | None = None,
    tls_verify: bool | None = None,
    tls_ca_cert: str | None = None,
    existing_http_options: genai_types.HttpOptions | dict[str, Any] | None = (
        None
    ),
) -> genai_types.HttpOptions:
  """Builds HttpOptions for google.genai Client, including TLS settings."""
  if existing_http_options is None:
    http_options = genai_types.HttpOptions()
  elif isinstance(existing_http_options, dict):
    http_options = genai_types.HttpOptions(**existing_http_options)
  else:
    http_options = existing_http_options.model_copy()

  resolved_base_url = (
      base_url if base_url is not None else _GENAI_BASE_URL.value
  )
  resolved_api_version = (
      api_version if api_version is not None else _GENAI_API_VERSION.value
  )
  resolved_tls_verify = (
      tls_verify if tls_verify is not None else _GENAI_TLS_VERIFY.value
  )
  resolved_ca_cert = (
      tls_ca_cert if tls_ca_cert is not None else _GENAI_TLS_CA_CERT.value
  )

  updates: dict[str, Any] = {}
  if resolved_base_url:
    updates["base_url"] = resolved_base_url
  if resolved_api_version:
    updates["api_version"] = resolved_api_version

  async_client_args = dict(http_options.async_client_args or {})
  if not resolved_tls_verify:
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE
    async_client_args["ssl"] = ssl_ctx
  elif resolved_ca_cert:
    async_client_args["ssl"] = ssl.create_default_context(
        cafile=resolved_ca_cert
    )
  if async_client_args:
    updates["async_client_args"] = async_client_args

  if updates:
    http_options = http_options.model_copy(update=updates)
  return http_options


@dataclasses.dataclass(slots=True)
class GenaiLiveResponse:
  """Single turn response from a `GenaiLiveBidiSession`."""

  output_bytes: bytes
  final_chunk: bool = True
  backend_request_time: datetime.datetime | None = None
  backend_response_time: datetime.datetime | None = None


def encode_observation_parts(
    contents: Sequence[payload_codec.RoboticsContentItem | Any],
    *,
    image_compression_jpeg_quality: int = constants.DEFAULT_JPEG_QUALITY,
) -> tuple[list[genai_types.Part], float]:
  """Encodes robotics contents directly into `genai_types.Part`s without intermediate base64/JSON round-trips."""
  if not contents:
    raise ValueError("contents must be a non-empty sequence.")
  if not isinstance(contents[-1], str):
    raise ValueError(
        "contents[-1] must be a JSON string representing the observations."
    )
  try:
    input_query = json.loads(contents[-1])
  except json.JSONDecodeError as e:
    raise ValueError(
        f"Failed to parse contents[-1] as JSON: {contents[-1]}"
    ) from e
  if not isinstance(input_query, dict):
    raise ValueError("Observation payload must be a JSON object.")

  t_start = time.perf_counter()
  parts: list[genai_types.Part] = []
  remaining: dict[str, Any] = {}
  for key, value in input_query.items():
    if key.startswith(constants.IMAGE_ENCODED_OBS_PREFIX):
      image_content = contents[value]
      if isinstance(image_content, str):
        raise ValueError(
            f"Expected image content at index {value} for key {key}, got str."
        )
      image_bytes = payload_codec._coerced_to_image_bytes(  # pylint: disable=protected-access
          image_content,
          image_compression_jpeg_quality=image_compression_jpeg_quality,
      )
      parts.append(
          genai_types.Part(
              inline_data=genai_types.Blob(
                  mime_type="image/jpeg",
                  data=image_bytes,
                  display_name=key.removeprefix(
                      constants.IMAGE_ENCODED_OBS_PREFIX
                  ),
              )
          )
      )
    elif isinstance(value, (str, int, float, list)):
      remaining[key] = value
    else:
      raise ValueError(f"Unsupported value type: {type(value)} for key {key}.")

  encode_time_ms = (time.perf_counter() - t_start) * 1000.0
  if remaining:
    parts.append(genai_types.Part(text=json.dumps(remaining)))
  return parts, encode_time_ms


class GenaiLiveBidiSession:
  """Persistent bidirectional streaming session via `google.genai` Live API."""

  def __init__(
      self,
      client: genai.Client,
      model_id: str,
      timeout: float | None = None,
      api_key: str | None = None,
      live_config: genai_types.LiveConnectConfig | None = None,
  ):
    self._client = client
    self._model_id = model_id
    self._timeout = timeout
    self._api_key = api_key
    self._live_config = live_config

    self._loop = asyncio.new_event_loop()
    self._loop_thread: threading.Thread | None = None
    self._turn_lock: asyncio.Lock | None = None
    self._connection: (
        contextlib.AbstractAsyncContextManager[genai_live.AsyncSession] | None
    ) = None
    self._live_session: genai_live.AsyncSession | None = None

    self._lock = threading.Lock()
    self._state = SessionState.IDLE
    self._next_request_id = 0
    self._pending_turns: dict[
        int, queue.SimpleQueue[GenaiLiveResponse | Exception]
    ] = {}

    self._last_backend_request_time: datetime.datetime | None = None
    self._last_backend_response_time: datetime.datetime | None = None

  @property
  def session_state(self) -> SessionState:
    return self._state

  @property
  def is_active(self) -> bool:
    return self._state == SessionState.ACTIVE

  @property
  def is_closed(self) -> bool:
    return self._state == SessionState.CLOSED

  @property
  def last_backend_request_time(self) -> datetime.datetime | None:
    return self._last_backend_request_time

  @property
  def last_backend_response_time(self) -> datetime.datetime | None:
    return self._last_backend_response_time

  @classmethod
  def create(
      cls,
      model_id: str,
      api_key: str | None = None,
      timeout: float | None = None,
      genai_base_url: str | None = None,
      genai_api_version: str | None = None,
      genai_tls_verify: bool | None = None,
      genai_tls_ca_cert: str | None = None,
      live_config: genai_types.LiveConnectConfig | None = None,
      **kwargs: Any,
  ) -> Self:
    """Creates a `GenaiLiveBidiSession` configured with `google.genai.Client`."""
    resolved_api_key = api_key or _API_KEY_GEMINI.get_optional_value()
    if not resolved_api_key:
      raise ValueError(
          "api_key is required for CLOUD_GENAI_LIVE connection (pass api_key "
          "or --api_key_gemini)."
      )
    client_kwargs = dict(kwargs)
    http_options = build_genai_http_options(
        base_url=genai_base_url,
        api_version=genai_api_version,
        tls_verify=genai_tls_verify,
        tls_ca_cert=genai_tls_ca_cert,
        existing_http_options=client_kwargs.get("http_options"),
    )
    client_kwargs["http_options"] = http_options
    client = genai.Client(api_key=resolved_api_key, **client_kwargs)
    session = cls(
        client=client,
        model_id=model_id,
        timeout=timeout,
        api_key=resolved_api_key,
        live_config=live_config,
    )
    return session

  async def _async_start(self) -> None:
    """Opens the Live API WebSocket session on the event loop."""
    self._turn_lock = asyncio.Lock()
    live_config = self._live_config or genai_types.LiveConnectConfig()
    self._connection = self._client.aio.live.connect(
        model=self._model_id, config=live_config
    )
    self._live_session = await self._connection.__aenter__()

  def start(
      self, handshake_timeout: float = DEFAULT_HANDSHAKE_TIMEOUT_SEC
  ) -> Self:
    """Opens the Live WebSocket connection and waits for setup_complete."""
    with self._lock:
      if self._state == SessionState.ACTIVE:
        return self
      if self._state == SessionState.CLOSED:
        raise RuntimeError("Cannot restart a closed GenaiLiveBidiSession.")
      self._loop_thread = threading.Thread(
          target=self._loop.run_forever, daemon=True
      )
      self._loop_thread.start()

    fut = asyncio.run_coroutine_threadsafe(self._async_start(), self._loop)
    try:
      fut.result(timeout=handshake_timeout)
    except (TimeoutError, asyncio.TimeoutError) as e:
      self.close()
      raise TimeoutError(
          "Timed out waiting for Live session setup handshake."
      ) from e
    except Exception:
      self.close()
      raise

    with self._lock:
      self._state = SessionState.ACTIVE
    return self

  async def _async_execute_turn(
      self,
      request_id: int,
      observation_parts: Sequence[genai_types.Part],
      result_queue: queue.SimpleQueue[GenaiLiveResponse | Exception],
      t_preprocess_start_ns: int | None = None,
  ) -> None:
    """Executes one observation turn on the Live session."""
    try:
      assert self._turn_lock is not None
      assert self._live_session is not None
      async with self._turn_lock:
        req_time = datetime.datetime.now(datetime.timezone.utc)
        parts = list(observation_parts)
        await self._live_session.send_client_content(
            turns=genai_types.Content(role="user", parts=parts),
            turn_complete=True,
        )
        texts: list[str] = []
        async for msg in self._live_session.receive():
          content = msg.server_content
          if content is None:
            continue
          if content.model_turn and content.model_turn.parts:
            texts.extend(part.text or "" for part in content.model_turn.parts)
          if content.output_transcription and content.output_transcription.text:
            texts.append(content.output_transcription.text)
        res_time = datetime.datetime.now(datetime.timezone.utc)
        action_json = payload_codec.extract_action_json_from_texts(texts)
        result_queue.put(
            GenaiLiveResponse(
                output_bytes=action_json.encode("utf-8"),
                final_chunk=True,
                backend_request_time=req_time,
                backend_response_time=res_time,
            )
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
      result_queue.put(e)
    del request_id, t_preprocess_start_ns

  def send_observation(
      self,
      observation_parts: Sequence[genai_types.Part],
      *,
      t_preprocess_start_ns: int | None = None,
  ) -> int:
    """Schedules a turn on the Live session and returns its `request_id`."""
    with self._lock:
      if self._state != SessionState.ACTIVE:
        raise RuntimeError("GenaiLiveBidiSession is not active.")
      self._next_request_id += 1
      request_id = self._next_request_id
      result_queue: queue.SimpleQueue[GenaiLiveResponse | Exception] = (
          queue.SimpleQueue()
      )
      self._pending_turns[request_id] = result_queue

    asyncio.run_coroutine_threadsafe(
        self._async_execute_turn(
            request_id,
            observation_parts,
            result_queue,
            t_preprocess_start_ns=t_preprocess_start_ns,
        ),
        self._loop,
    )
    return request_id

  def get_response(
      self, request_id: int, timeout: float | None = None
  ) -> GenaiLiveResponse:
    """Returns the response for `request_id`, blocking up to `timeout`."""
    effective_timeout = self._timeout if timeout is None else timeout
    with self._lock:
      result_queue = self._pending_turns.get(request_id)
      if result_queue is None:
        if self._state == SessionState.CLOSED:
          raise RuntimeError(
              "GenaiLiveBidiSession closed while waiting for response."
          )
        raise RuntimeError(f"request_id={request_id} is not live.")

    try:
      item = result_queue.get(
          timeout=None
          if effective_timeout is None
          else max(effective_timeout, 0.0)
      )
    except queue.Empty as e:
      raise TimeoutError(
          f"Timed out waiting for response of request_id={request_id}."
      ) from e

    with self._lock:
      self._pending_turns.pop(request_id, None)

    if isinstance(item, Exception):
      raise item

    self._last_backend_request_time = item.backend_request_time
    self._last_backend_response_time = item.backend_response_time
    return item

  async def _async_close(self) -> None:
    if self._connection is not None and self._live_session is not None:
      try:
        await self._connection.__aexit__(None, None, None)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      self._live_session = None
      self._connection = None

  def close(
      self, timeout: float = _DEFAULT_LIVE_CLOSE_TIMEOUT_SEC
  ) -> None:
    """Closes the Live WebSocket session and stops the background event loop."""
    with self._lock:
      if self._state == SessionState.CLOSED:
        return
      self._state = SessionState.CLOSED
      pending = list(self._pending_turns.values())
      self._pending_turns.clear()

    close_err = RuntimeError(
        "GenaiLiveBidiSession closed while waiting for response."
    )
    for q in pending:
      q.put(close_err)

    if self._loop_thread is not None and self._loop_thread.is_alive():
      if self._live_session is not None:
        try:
          fut = asyncio.run_coroutine_threadsafe(
              self._async_close(), self._loop
          )
          fut.result(timeout=timeout)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      self._loop.call_soon_threadsafe(self._loop.stop)
      if threading.current_thread() != self._loop_thread:
        self._loop_thread.join(timeout=timeout)
    if not self._loop.is_closed():
      try:
        self._loop.close()
      except RuntimeError:
        pass
