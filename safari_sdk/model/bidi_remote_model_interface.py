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

"""Remote model interface for querying models using bidirectional streaming."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import logging
import threading
import time

import grpc
import jax
import numpy as np

from safari_sdk.model import additional_observations_provider
from safari_sdk.model import bidi_session
from safari_sdk.model import constants
from safari_sdk.model import observation_to_model_query_contents
from safari_sdk.model import payload_codec
from safari_sdk.protos import modelserving_pb2

# Latency metrics a query reports, in milliseconds. Declared once so that the
# telemetry, the policy's output spec and its sentinel dict cannot drift apart.
LATENCY_METRIC_KEYS = (
    # Client-side inference time: stream round trip plus client processing.
    # Excludes the time a finished response sat waiting for the next step.
    "inference_total_ms",
    # Model execution inside the backend.
    "remote_inference_ms",
    # Stream round trip minus backend execution: the wire alone.
    "client_wire_transit_ms",
    # Client CPU: observation encoding before the send plus chunk decoding.
    "client_processing_ms",
    # Client CPU spent JPEG-compressing the observation images.
    "client_image_encode_ms",
    # Round trip of a payload-free RPC, measured once when the session opens.
    "server_ping_ms",
    # Legacy aggregate: total minus remote.
    "network_overhead_ms",
)

_ZERO = datetime.timedelta(0)


def _to_ms(duration: datetime.timedelta | None) -> float | None:
  return None if duration is None else duration.total_seconds() * 1000.0


@dataclasses.dataclass(kw_only=True)
class BidiModelTelemetry:
  """Timestamps and derived latency metrics of a single bidi model query.

  Two clocks are involved and never compared with each other: `server_*`
  timestamps are UTC wall-clock datetimes stamped by the backend, `client_*`
  timestamps are `time.perf_counter()` seconds taken on this machine. Every
  derived duration is computed from timestamps of one clock only. Chunks of a
  streamed response are folded in through `record_chunk()`; the durations then
  describe the response up to the latest chunk recorded.

  Attributes:
    server_request_time: When the backend received the observation request.
    server_response_times: When the backend emitted each action chunk, in chunk
      order.
    client_start_time_sec: When the client started preparing the observation
      payload.
    client_send_time_sec: When the client put the observation frame on the
      stream.
    client_recv_times_sec: When each action chunk arrived from the stream.
    client_decode_start_times_sec: Immediately before decoding each chunk.
    client_decode_end_times_sec: Immediately after decoding each chunk.
    client_image_encode_duration: Time spent JPEG-compressing the observation
      images.
    server_ping_duration: Round trip of a payload-free RPC measured when the
      session opened, if the ping succeeded.
    rng_key: Random number generator key returned by the backend, if any.
  """

  # --- Server timestamps (UTC wall-clock) ---
  server_request_time: datetime.datetime | None = None
  server_response_times: list[datetime.datetime] = dataclasses.field(
      default_factory=list
  )

  # --- Client timestamps (`time.perf_counter()` seconds) ---
  client_start_time_sec: float | None = None
  client_send_time_sec: float | None = None
  client_recv_times_sec: list[float] = dataclasses.field(default_factory=list)
  client_decode_start_times_sec: list[float] = dataclasses.field(
      default_factory=list
  )
  client_decode_end_times_sec: list[float] = dataclasses.field(
      default_factory=list
  )

  # --- Durations measured outside this class ---
  client_image_encode_duration: datetime.timedelta | None = None
  server_ping_duration: datetime.timedelta | None = None

  # --- Metadata ---
  rng_key: list[int] | None = None

  def record_chunk(
      self,
      response: modelserving_pb2.CmCustomBidiResponse,
      *,
      client_recv_time_sec: float,
      client_decode_start_time_sec: float,
      client_decode_end_time_sec: float,
      rng_key: list[int] | None,
  ) -> None:
    """Folds one received action chunk into the telemetry.

    Args:
      response: The chunk as received from the stream. Its backend timestamps
        are read directly; a chunk without them contributes no server time.
      client_recv_time_sec: When the chunk arrived from the stream.
      client_decode_start_time_sec: Immediately before the chunk was decoded.
      client_decode_end_time_sec: Immediately after the chunk was decoded.
      rng_key: The RNG key carried in the chunk's metadata, if any.
    """
    if self.server_request_time is None and response.HasField(
        "backend_request_time"
    ):
      self.server_request_time = response.backend_request_time.ToDatetime(
          tzinfo=datetime.timezone.utc
      )
    if response.HasField("backend_response_time"):
      self.server_response_times.append(
          response.backend_response_time.ToDatetime(
              tzinfo=datetime.timezone.utc
          )
      )
    self.client_recv_times_sec.append(client_recv_time_sec)
    self.client_decode_start_times_sec.append(client_decode_start_time_sec)
    self.client_decode_end_times_sec.append(client_decode_end_time_sec)
    if rng_key is not None:
      self.rng_key = rng_key

  @property
  def server_response_time(self) -> datetime.datetime | None:
    """When the backend emitted the latest chunk recorded."""
    return (
        self.server_response_times[-1] if self.server_response_times else None
    )

  @property
  def server_duration(self) -> datetime.timedelta | None:
    """Backend execution time, from request receipt to the latest chunk."""
    if self.server_request_time is None or not self.server_response_times:
      return None
    return max(_ZERO, self.server_response_times[-1] - self.server_request_time)

  @property
  def action_response_duration(self) -> datetime.timedelta | None:
    """Stream round trip, from the send to the arrival of the latest chunk."""
    if self.client_send_time_sec is None or not self.client_recv_times_sec:
      return None
    return max(
        _ZERO,
        datetime.timedelta(
            seconds=self.client_recv_times_sec[-1] - self.client_send_time_sec
        ),
    )

  @property
  def client_processing_duration(self) -> datetime.timedelta | None:
    """Client CPU time: encoding before the send plus decoding every chunk."""
    if self.client_start_time_sec is None or self.client_send_time_sec is None:
      return None
    pre_send_sec = max(
        0.0, self.client_send_time_sec - self.client_start_time_sec
    )
    decode_sec = sum(
        max(0.0, end_sec - start_sec)
        for start_sec, end_sec in zip(
            self.client_decode_start_times_sec,
            self.client_decode_end_times_sec,
        )
    )
    return datetime.timedelta(seconds=pre_send_sec + decode_sec)

  @property
  def total_duration(self) -> datetime.timedelta | None:
    """Client-side inference time: stream round trip plus client processing.

    Measured from timestamps rather than around the call, so it excludes the
    time a response that had already arrived spent waiting for the policy's
    next step.
    """
    if (
        self.action_response_duration is None
        or self.client_processing_duration is None
    ):
      return None
    return self.action_response_duration + self.client_processing_duration

  @property
  def wire_transit_duration(self) -> datetime.timedelta | None:
    """Stream round trip minus backend execution: the wire alone."""
    if (
        self.action_response_duration is None
        or self.server_duration is None
    ):
      return None
    return max(
        _ZERO, self.action_response_duration - self.server_duration
    )

  @property
  def network_overhead_duration(self) -> datetime.timedelta | None:
    """Everything but backend execution: wire transit plus client processing."""
    if (
        self.total_duration is None
        or self.server_duration is None
    ):
      return None
    return max(
        _ZERO, self.total_duration - self.server_duration
    )

  def latency_ms(self) -> dict[str, float | None]:
    """Returns every metric in `LATENCY_METRIC_KEYS` in milliseconds.

    A metric that cannot be derived from the timestamps recorded so far maps
    to `None`.
    """
    return {
        "inference_total_ms": _to_ms(self.total_duration),
        "remote_inference_ms": _to_ms(self.server_duration),
        "client_wire_transit_ms": _to_ms(self.wire_transit_duration),
        "client_processing_ms": _to_ms(self.client_processing_duration),
        "client_image_encode_ms": _to_ms(self.client_image_encode_duration),
        "server_ping_ms": _to_ms(self.server_ping_duration),
        "network_overhead_ms": _to_ms(self.network_overhead_duration),
    }


@dataclasses.dataclass(frozen=True)
class ActionChunk:
  """One chunk of a streamed response.

  Attributes:
    actions: The actions this chunk carries, shaped [chunk_size, action_dim].
    is_final: Whether the server marked this the last chunk of the response.
      Taken from `CmCustomBidiResponse.final_chunk`, so a consumer learns the
      response is over from the chunk in hand. The alternative -- asking the
      iterator for one more chunk and reading `StopIteration` as the signal --
      only answers promptly when the response really is over; when it is not, it
      blocks for as long as the next chunk takes to arrive, and the caller
      cannot tell the two cases apart before making the call.
  """

  actions: np.ndarray
  is_final: bool


class ActionHorizon:
  """Owns the streamed action horizon for a single model query.

  Actions in an `ActionHorizon` stream in progressively from the model rather
  than arriving as a complete batch upfront. At construction time, the full set
  of actions does not exist yet: the system cannot know in advance how many
  total
  actions the model will generate, nor when individual action chunks will arrive
  over the wire. Instead, actions accumulate dynamically in the buffer as chunks
  land.

  Chunks from the underlying response stream are folded into the horizon on
  demand:
  - State queries (`is_complete`, `is_exhausted`, `has_arrived_actions`,
    `available_actions_count`, `available_actions`, `snapshot`)
    non-blockingly drain any chunks already ready in the session
    (by calling `read_chunk(blocking=False)` and stopping on `TimeoutError`).
  - `take_next_action()` returns the action at the current execution cursor and
    advances the cursor, blocking (`read_chunk(blocking=True)`) for the next
    chunk from the stream only when no buffered actions remain.
  """

  def __init__(
      self,
      read_chunk: Callable[..., ActionChunk],
      telemetry: BidiModelTelemetry,
  ):
    """Initializes the instance.

    Args:
      read_chunk: Returns the next chunk of the response, blocking for it when
        called with `blocking=True` and raising `TimeoutError` otherwise if none
        is ready. Also responsible for recording each chunk it returns into
        `telemetry`.
      telemetry: The telemetry of the query this horizon belongs to.
    """
    self._read_chunk = read_chunk
    self._telemetry = telemetry
    self._horizon = np.array([])
    self._next_index = 0
    self._chunks_received = 0
    self._is_complete = False

  @property
  def telemetry(self) -> BidiModelTelemetry:
    """Telemetry of this query, covering every chunk received so far."""
    self._drain_ready()
    return self._telemetry

  def _fold_chunk(self, chunk: ActionChunk) -> None:
    """Appends `chunk` to the horizon."""
    self._chunks_received += 1
    self._is_complete = chunk.is_final
    if self._horizon.size == 0:
      self._horizon = chunk.actions.copy()
    else:
      self._horizon = np.concatenate([self._horizon, chunk.actions], axis=0)

  def _drain_ready(self) -> None:
    while not self._is_complete:
      try:
        chunk = self._read_chunk(blocking=False)
      except TimeoutError:
        break
      self._fold_chunk(chunk)

  @property
  def is_complete(self) -> bool:
    """Whether all response chunks for this query have been received."""
    self._drain_ready()
    return self._is_complete

  @property
  def is_exhausted(self) -> bool:
    """Whether all chunks have arrived and all actions have been executed."""
    self._drain_ready()
    return self._is_complete and (
        self._horizon.shape[0] - self._next_index <= 0
    )

  @property
  def chunks_received(self) -> int:
    """Number of response chunks folded into this horizon so far."""
    self._drain_ready()
    return self._chunks_received

  def actions_consumed(self) -> int:
    """Returns how far the execution cursor has advanced into this horizon."""
    return self._next_index

  def advance_cursor(self, steps: int = 1) -> None:
    """Advances the execution cursor by `steps` while a newer query is in flight."""
    self._next_index += steps

  def take_next_action(self) -> np.ndarray:
    """Returns the next action and advances the execution cursor.

    Blocks waiting for the next streamed chunk only if no buffered actions
    remain.

    Returns:
      The action to execute now.

    Raises:
      ValueError: The response stream ended without providing an actionable
        chunk past the current execution cursor.
      TimeoutError: Waiting for the next chunk timed out.
    """
    self._drain_ready()
    while self._horizon.shape[0] - self._next_index <= 0:
      if self._is_complete:
        raise ValueError(
            "Bidi model ended its response stream with no action left to"
            f" execute after {self._chunks_received} chunk(s)."
        )
      self._fold_chunk(self._read_chunk(blocking=True))
      self._drain_ready()

    action = self._horizon[self._next_index]
    self._next_index += 1
    return action

  def has_arrived_actions(self) -> bool:
    """Returns whether there are arrived actions ready to execute past the cursor."""
    self._drain_ready()
    return (self._horizon.shape[0] - self._next_index) > 0

  @property
  def available_actions_count(self) -> int:
    """Returns the number of buffered actions currently available to execute."""
    self._drain_ready()
    return max(0, self._horizon.shape[0] - self._next_index)

  def available_actions(self) -> np.ndarray:
    """Returns the buffered actions currently available to execute.

    These are the actions that have arrived and are past the execution cursor,
    so `available_actions().shape[0] == available_actions_count`.
    """
    self._drain_ready()
    return self._horizon[self._next_index :]

  def snapshot(self, *, wait_until_exhausted: bool = False) -> np.ndarray:
    """Returns a copy of the whole horizon, executed part included.

    Args:
      wait_until_exhausted: If True, blocks until all chunks of the response
        have been received before returning the copy.
    """
    if wait_until_exhausted:
      while not self._is_complete:
        self._fold_chunk(self._read_chunk(blocking=True))
    else:
      self._drain_ready()
    return self._horizon.copy()


class BidiRemoteModelInterface:
  """Remote model interface that uses persistent bidirectional gRPC streaming."""

  def __init__(
      self,
      serve_id: str,
      robotics_api_connection: constants.RoboticsApiConnectionType,
      task_instruction_key: str,
      proprioceptive_observation_keys: Sequence[str],
      image_observation_keys: Sequence[str],
      image_compression_jpeg_quality: int,
      request_timeout: float,
      num_of_retries: int = 1,
      additional_observations_providers: Sequence[
          additional_observations_provider.AdditionalObservationsProvider
      ] = (),
  ):
    """Initializes the bidirectional streaming remote model interface.

    Args:
      serve_id: The serve ID to use for connecting to the model.
      robotics_api_connection: Connection type for the Robotics API.
      task_instruction_key: The key of the task instruction in the observation.
      proprioceptive_observation_keys: The list of observation keys that are
        related to proprioceptive sensors (e.g. joints).
      image_observation_keys: A list of observation keys that are related to
        images.
      image_compression_jpeg_quality: The JPEG quality for encoding images.
      request_timeout: Seconds to wait for each individual response chunk. Note
        this bounds a single chunk, not the whole request: a response of N
        chunks may legitimately take up to N times this long.
      num_of_retries: The number of retries (reserved for reconnection
        policies).
      additional_observations_providers: A sequence of providers for additional
        observations.

    Raises:
      ValueError: `request_timeout` is not positive.
    """
    del num_of_retries  # Reserved.
    if request_timeout <= 0:
      raise ValueError(
          f"request_timeout must be positive, got {request_timeout}."
      )
    self._serve_id = serve_id
    self._robotics_api_connection = robotics_api_connection
    self._image_compression_jpeg_quality = image_compression_jpeg_quality
    self._chunk_timeout_s = float(request_timeout)

    self._observation_keys = (
        observation_to_model_query_contents.resolve_observation_keys(
            task_instruction_key=task_instruction_key,
            proprioceptive_observation_keys=(proprioceptive_observation_keys),
            image_observation_keys=image_observation_keys,
            additional_observations_providers=(
                additional_observations_providers
            ),
        )
    )
    self._task_instruction_key = self._observation_keys.task_instruction_key
    self._string_observations_keys = list(self._observation_keys.string_keys)
    self._image_observation_keys = list(self._observation_keys.image_keys)
    self._proprioceptive_observation_keys = list(
        self._observation_keys.proprioceptive_keys
    )

    self._bidi_session: bidi_session.BidiSession | None = None
    self._lock = threading.Lock()
    self._closed = False

    # Baseline round trip of the current session, measured once at `reset()`.
    self._server_ping_duration: datetime.timedelta | None = None

  def reset(self) -> None:
    """Resets the streaming session by closing the current session and opening a fresh one."""
    with self._lock:
      if self._closed:
        raise RuntimeError(
            "Cannot reset model: BidiRemoteModelInterface has been closed."
        )
      if self._bidi_session is not None:
        self._bidi_session.close()
        self._bidi_session = None
      session = self._open_bidi_session()
      session.start()
      self._bidi_session = session
      self._server_ping_duration = self._measure_server_ping(session)

  def _measure_server_ping(
      self, session: bidi_session.BidiSession
  ) -> datetime.timedelta | None:
    """Returns the round trip of a bare RPC on `session`, or None if it failed.

    The ping is a baseline for the network path: comparing it to a query's wire
    transit time separates base latency from the cost of moving the observation
    payload. A failed ping only costs that baseline, so it is logged rather than
    raised.

    Args:
      session: The session to measure the ping for.

    Returns:
      The round trip time of the ping, or None if it failed.
    """
    try:
      return session.ping()
    except grpc.RpcError as e:
      logging.warning("Failed to ping server: %s", e)
      return None

  def close(self) -> None:
    """Cleans up resources and closes any active streaming session."""
    with self._lock:
      self._closed = True
      if self._bidi_session is not None:
        self._bidi_session.close()
        self._bidi_session = None

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:  # pylint: disable=broad-except
      pass

  def _open_bidi_session(self) -> bidi_session.BidiSession:
    """Opens a persistent bidirectional streaming session for this model."""
    return bidi_session.BidiSession.create(
        connection_type=self._robotics_api_connection,
        model_id=self._serve_id,
        timeout=self._chunk_timeout_s,
    )

  def _decode_action_chunk(
      self,
      output_bytes: bytes,
      use_msgpack: bool = False,
  ) -> tuple[np.ndarray, list[int] | None]:
    """Decodes action chunk and RNG key from output bytes."""
    decoded = payload_codec.decode_action_chunk_payload(
        output_bytes, use_msgpack=use_msgpack
    )
    rng_key = decoded.metadata.get(constants.RNG_KEY_RESPONSE_KEY)
    return decoded.action_chunk, rng_key

  def query_model(
      self,
      model_input: Mapping[str, np.ndarray],
      *,
      rng_key: jax.Array | None = None,
  ) -> ActionHorizon:
    """Queries the model using bidirectional streaming with the given observation.

    The observation is sent before this method returns; the returned
    `ActionHorizon` only drives retrieval. This keeps the send off the
    consumer's critical path and guarantees the request is in flight even if the
    caller defers reading actions.

    Args:
      model_input: The observation to query the model with.
      rng_key: Unused.

    Returns:
      The `ActionHorizon` assembling the streamed action chunks for this query.

    Raises:
      RuntimeError: The interface is closed or has no active session.
    """
    del rng_key  # Unused.
    if self._closed:
      raise RuntimeError(
          "Cannot query model: BidiRemoteModelInterface has been closed."
      )
    if self._bidi_session is None:
      raise RuntimeError(
          "Cannot query model: BidiRemoteModelInterface has no active session. "
          "Call reset() before querying."
      )
    session = self._bidi_session

    client_start_time_sec = time.perf_counter()
    serialized_contents = (
        observation_to_model_query_contents.observation_to_model_query_contents(
            observation=model_input,
            string_observations_keys=self._string_observations_keys,
            task_instruction_key=self._task_instruction_key,
            proprioceptive_observation_keys=(
                self._proprioceptive_observation_keys
            ),
            image_observation_keys=self._image_observation_keys,
        )
    )
    encoded = payload_codec.encode_observation_payload(
        serialized_contents,
        image_compression_jpeg_quality=self._image_compression_jpeg_quality,
        use_msgpack=session.use_msgpack,
    )
    request_id = session.send_observation(encoded.payload_bytes)

    telemetry = BidiModelTelemetry(
        client_start_time_sec=client_start_time_sec,
        client_send_time_sec=session.get_request_send_time(request_id),
        client_image_encode_duration=datetime.timedelta(
            milliseconds=encoded.encode_time_ms
        ),
        server_ping_duration=self._server_ping_duration,
    )

    def read_chunk(blocking: bool = True) -> ActionChunk:
      response = session.get_response(
          request_id, timeout=self._chunk_timeout_s if blocking else 0.0
      )
      client_recv_time_sec = session.get_chunk_arrive_time(
          request_id, response.chunk_index
      )
      decode_start_time_sec = time.perf_counter()
      actions, rng_key = self._decode_action_chunk(
          response.output_bytes, use_msgpack=session.use_msgpack
      )
      decode_end_time_sec = time.perf_counter()
      telemetry.record_chunk(
          response,
          client_recv_time_sec=client_recv_time_sec,
          client_decode_start_time_sec=decode_start_time_sec,
          client_decode_end_time_sec=decode_end_time_sec,
          rng_key=rng_key,
      )
      return ActionChunk(actions=actions, is_final=response.final_chunk)

    return ActionHorizon(read_chunk=read_chunk, telemetry=telemetry)
