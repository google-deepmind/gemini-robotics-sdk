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

"""ModelInterface implementation for querying remote models."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import json
import logging
import time
from typing import Any

import jax
import numpy as np
from typing_extensions import override

from safari_sdk.model import additional_observations_provider
from safari_sdk.model import constants
from safari_sdk.model import endpoint_racer
from safari_sdk.model import genai_robotics
from safari_sdk.model import model_interface
from safari_sdk.model import observation_to_model_query_contents

_CONNECTION = constants.RoboticsApiConnectionType

# Separates the endpoints of a `serve_id` that names several endpoints.
_ENDPOINT_SEPARATOR = ","
# Endpoints with this prefix are always reached over a direct gRPC connection.
_GRPC_SCHEME = "grpc://"
# Default timeout in seconds of each query when using several endpoints.
_DEFAULT_RACE_TIMEOUT_SEC = 30
# Connection types whose queries are independent of each other, so the same
# query can be sent to several endpoints.
_RACEABLE_CONNECTIONS = (
    _CONNECTION.LOCAL,
    _CONNECTION.CLOUD,
    _CONNECTION.CLOUD_GENAI,
)
# Server info keys that endpoints raced against each other must agree on, so
# that every query is answered by the same model.
_EQUIVALENCE_KEYS = ("serving_config", "checkpoint_path")
# Server info keys that identify what an endpoint serves, logged on connection.
_PROVENANCE_KEYS = ("serving_id", "serving_config", "checkpoint_path")


@dataclasses.dataclass(frozen=True)
class _ParsedResponse:
  """Model response with a validated action chunk.

  Attributes:
    action_chunk: The 2D action chunk.
    rng_key: Next PRNG seed key returned by the model server, if any.
    extras: Response fields not consumed by the SDK.
    raw_response: Response returned by the client, used for latency metrics.
  """

  action_chunk: np.ndarray
  rng_key: list[int] | None
  extras: Mapping[str, object]
  raw_response: object


def _parse_response(response: object) -> _ParsedResponse:
  """Validates a model response and extracts its action chunk.

  Args:
    response: Response returned by `genai_robotics.Client`.

  Returns:
    The parsed response.

  Raises:
    ValueError: If the response does not contain a 2D action chunk.
  """
  text = getattr(response, "text", None)
  if text:
    response_data = json.loads(text)
  else:
    candidates = getattr(response, "candidates", None)
    if not candidates:
      raise ValueError("Response does not contain text or candidates.")
    response_data = json.loads(candidates[0].content.parts[0].inline_data.data)

  if not isinstance(response_data, dict):
    raise ValueError(
        "Response data does not have a single object as root object."
    )

  # Assuming the structure is {'action_chunk': [...]}
  action_chunk = response_data.get(constants.ACTION_CHUNK_RESPONSE_KEY)
  if action_chunk is None:
    raise ValueError(
        "Response JSON does not contain"
        f" '{constants.ACTION_CHUNK_RESPONSE_KEY}'"
    )
  action_dtype = response_data.get(constants.DTYPE_RESPONSE_KEY) or np.float64
  action_chunk = np.array(action_chunk, dtype=action_dtype)
  if action_chunk.ndim != 2:
    raise ValueError(
        "Action chunk has more than 2 dimensions:"
        f" {action_chunk.shape}. Please make sure the model is configured to"
        " output a 2D array."
    )

  extras = {
      k: v
      for k, v in response_data.items()
      if k not in (
          constants.ACTION_CHUNK_RESPONSE_KEY,
          constants.DTYPE_RESPONSE_KEY,
          constants.RNG_KEY_RESPONSE_KEY,
      )
  }
  return _ParsedResponse(
      action_chunk=action_chunk,
      rng_key=response_data.get(constants.RNG_KEY_RESPONSE_KEY),
      extras=extras,
      raw_response=response,
  )


def _split_endpoints(serve_id: str) -> list[str] | None:
  """Splits a `serve_id` that names several endpoints.

  Args:
    serve_id: A serve ID, or several serve IDs separated by commas.

  Returns:
    None if `serve_id` names a single endpoint, otherwise its endpoints.

  Raises:
    ValueError: If `serve_id` has separators but no endpoint.
  """
  if not serve_id or _ENDPOINT_SEPARATOR not in serve_id:
    return None
  endpoints = [
      endpoint.strip()
      for endpoint in serve_id.split(_ENDPOINT_SEPARATOR)
      if endpoint.strip()
  ]
  if not endpoints:
    raise ValueError(f"serve_id {serve_id!r} does not name any endpoint.")
  return endpoints


def _resolve_endpoint(
    endpoint: str, connection: constants.RoboticsApiConnectionType
) -> tuple[constants.RoboticsApiConnectionType, str | None]:
  """Returns the connection type and gRPC URL used to reach `endpoint`.

  Args:
    endpoint: One endpoint of a `serve_id` that names several endpoints.
    connection: Connection type for endpoints without the `grpc://` prefix.

  Returns:
    The connection type of the client for `endpoint`, and the gRPC URL to
    connect to, or None if `endpoint` is not reached over direct gRPC.

  Raises:
    ValueError: If queries to `endpoint` cannot be raced against other
      endpoints.
  """
  if endpoint.startswith(_GRPC_SCHEME):
    return _CONNECTION.LOCAL, endpoint
  if connection not in _RACEABLE_CONNECTIONS:
    raise ValueError(
        f"Cannot send each query to several endpoints over {connection.value};"
        f" supported: {[c.value for c in _RACEABLE_CONNECTIONS]}."
    )
  if connection == _CONNECTION.LOCAL:
    if ":" not in endpoint:
      raise ValueError(
          f"Endpoint {endpoint!r} must be a gRPC address such as"
          " 'grpc://host:port'."
      )
    return connection, endpoint
  return connection, None


def _make_endpoint_sender(
    client: genai_robotics.Client, model: str
) -> Callable[[object], _ParsedResponse]:
  """Returns a callable that queries one endpoint and validates the response.

  Invalid responses raise, so they never win a race against valid ones.

  Args:
    client: Client connected to the endpoint.
    model: Model ID passed to the client.
  """

  def send(contents: object) -> _ParsedResponse:
    response = client.models.generate_content(model=model, contents=contents)
    return _parse_response(response)

  return send


def _server_info(client: genai_robotics.Client) -> Mapping[str, object]:
  """Returns the server info reported by `client`, or an empty mapping."""
  info = getattr(client, "server_info", None)
  return info if isinstance(info, Mapping) else {}


def _reported_server_info_values(
    names: Sequence[str], clients: Sequence[genai_robotics.Client], key: str
) -> dict[str, str]:
  """Returns the non-empty string value of `key` reported by each endpoint."""
  reported = {}
  for name, client in zip(names, clients):
    value = _server_info(client).get(key)
    if isinstance(value, str) and value:
      reported[name] = value
  return reported


def _log_endpoint_provenance(
    names: Sequence[str], clients: Sequence[genai_robotics.Client]
) -> None:
  """Logs what each endpoint serves, for the endpoints that report it."""
  for name, client in zip(names, clients):
    info = _server_info(client)
    if not any(
        isinstance(info.get(key), str) and info.get(key)
        for key in _PROVENANCE_KEYS
    ):
      continue
    logging.info(
        "Endpoint %s server info: serving_id=%s, serving_config=%s,"
        " checkpoint_path=%s",
        name,
        info.get("serving_id"),
        info.get("serving_config"),
        info.get("checkpoint_path"),
    )


def _warn_about_unverifiable_endpoints(
    names: Sequence[str],
    clients: Sequence[genai_robotics.Client],
    connections: Sequence[constants.RoboticsApiConnectionType],
) -> None:
  """Warns about direct gRPC endpoints whose server info names no model.

  Only clients whose `server_info` is a mapping are considered, so that stand-in
  clients without one are ignored.

  Args:
    names: Serve ID of each endpoint.
    clients: Client of each endpoint, in the order of `names`.
    connections: Connection type of each endpoint, in the order of `names`.
  """
  for name, client, connection in zip(names, clients, connections):
    if connection != _CONNECTION.LOCAL:
      continue
    info = getattr(client, "server_info", None)
    if not isinstance(info, Mapping):
      continue
    if any(
        isinstance(info.get(key), str) and info.get(key)
        for key in _EQUIVALENCE_KEYS
    ):
      continue
    logging.warning(
        "Endpoint %s did not report model provenance (%s); cannot verify"
        " that it serves the same model as the other endpoints.",
        name,
        ", ".join(_EQUIVALENCE_KEYS),
    )


def _verify_endpoint_equivalence(
    names: Sequence[str],
    clients: Sequence[genai_robotics.Client],
    *,
    connections: Sequence[constants.RoboticsApiConnectionType],
    verify: bool,
) -> None:
  """Logs what each endpoint serves and checks that they serve the same model.

  Only endpoints that report a key in their server info take part in the check
  of that key. Endpoints that do not report it, such as Cloud endpoints or
  servers that could not be reached, are not compared; direct gRPC endpoints
  that report no model at all are warned about. `checkpoint_path` is compared
  as the path string reported by each server, so endpoints that load the same
  checkpoint from different directories do not pass the check.

  Args:
    names: Serve ID of each endpoint.
    clients: Client of each endpoint, in the order of `names`.
    connections: Connection type of each endpoint, in the order of `names`.
    verify: Whether to check that the endpoints serve the same model.

  Raises:
    ValueError: If `verify` is set and the endpoints report different values
      for one of `_EQUIVALENCE_KEYS`.
  """
  _log_endpoint_provenance(names, clients)
  if not verify:
    return
  _warn_about_unverifiable_endpoints(names, clients, connections)
  for key in _EQUIVALENCE_KEYS:
    reported = _reported_server_info_values(names, clients, key)
    if len(set(reported.values())) > 1:
      raise ValueError(
          f"Endpoints report different {key!r} values: {reported}. Pass"
          " verify_endpoint_equivalence=False if this is intentional."
      )


def _close_clients(clients: Sequence[genai_robotics.Client]) -> None:
  """Closes `clients`, logging instead of raising when one fails to close."""
  for client in clients:
    try:
      client.close()
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Failed to close client: %s", e)


@dataclasses.dataclass(frozen=True)
class _Endpoints:
  """Clients of the endpoints named by a `serve_id`.

  Attributes:
    names: Serve ID of each endpoint, in the order of `clients`.
    clients: One client per endpoint.
    racer: Races queries across the clients; None for a single endpoint.
    grpc_url: gRPC URL of a single direct gRPC endpoint, if any.
  """

  names: Sequence[str]
  clients: Sequence[genai_robotics.Client]
  racer: endpoint_racer.EndpointRacer[object, _ParsedResponse] | None
  grpc_url: str | None


def _connect_endpoints(
    serve_id: str,
    robotics_api_connection: constants.RoboticsApiConnectionType,
    request_timeout: int | None,
    race_timeout_sec: int,
    verify_endpoint_equivalence: bool = True,
    **client_kwargs,
) -> _Endpoints:
  """Creates the clients for the endpoint(s) named by `serve_id`.

  Args:
    serve_id: A serve ID, or several serve IDs separated by commas.
    robotics_api_connection: Connection type for endpoints that do not start
      with `grpc://`.
    request_timeout: Timeout of the client when `serve_id` names a single
      endpoint; None for the client's default.
    race_timeout_sec: Timeout of each client when `serve_id` names several
      endpoints.
    verify_endpoint_equivalence: Whether several endpoints must report the same
      model in their server info, see `RemoteModelInterface`.
    **client_kwargs: Remaining keyword arguments of `genai_robotics.Client`.

  Returns:
    The endpoints' clients, and a racer over them if there are several.

  Raises:
    ValueError: If `serve_id` names several endpoints that cannot be raced, or
      that report different models while `verify_endpoint_equivalence` is set.
  """
  endpoints = _split_endpoints(serve_id)
  if endpoints is None:
    grpc_url = None
    if robotics_api_connection == _CONNECTION.LOCAL:
      # Only use serve_id as grpc_url if it looks like a URL or host:port.
      # Dummy IDs like 'gemini_robotics_on_device' will be ignored.
      if serve_id and (serve_id.startswith(_GRPC_SCHEME) or ":" in serve_id):
        grpc_url = serve_id
    client = genai_robotics.Client(
        robotics_api_connection=robotics_api_connection,
        grpc_url=grpc_url,
        timeout=request_timeout,
        **client_kwargs,
    )
    _verify_endpoint_equivalence(
        [serve_id],
        [client],
        connections=[robotics_api_connection],
        verify=False,
    )
    return _Endpoints(
        names=[serve_id], clients=[client], racer=None, grpc_url=grpc_url
    )

  # Validates every endpoint before connecting to any of them.
  resolved = [
      _resolve_endpoint(endpoint, robotics_api_connection)
      for endpoint in endpoints
  ]
  clients = [
      genai_robotics.Client(
          robotics_api_connection=connection,
          grpc_url=grpc_url,
          timeout=race_timeout_sec,
          **client_kwargs,
      )
      for connection, grpc_url in resolved
  ]
  try:
    _verify_endpoint_equivalence(
        endpoints,
        clients,
        connections=[connection for connection, _ in resolved],
        verify=verify_endpoint_equivalence,
    )
  except Exception:
    _close_clients(clients)
    raise
  racer = endpoint_racer.EndpointRacer(
      endpoints=[
          _make_endpoint_sender(client, endpoint)
          for client, endpoint in zip(clients, endpoints)
      ],
      endpoint_names=endpoints,
  )
  return _Endpoints(
      names=endpoints, clients=clients, racer=racer, grpc_url=None
  )


class RemoteModelInterface(model_interface.ModelInterface):
  """Model interface object that queries a remote model."""

  def __init__(
      self,
      serve_id: str,
      robotics_api_connection: constants.RoboticsApiConnectionType,
      task_instruction_key: str,
      proprioceptive_observation_keys: Sequence[str],
      image_observation_keys: Sequence[str],
      image_compression_jpeg_quality: int,
      num_of_retries: int = 1,
      method_name: str = "sample_actions_json_flat",
      additional_observations_providers: Sequence[
          additional_observations_provider.AdditionalObservationsProvider
      ] = (),
      request_timeout: int | None = None,
      genai_base_url: str | None = None,
      verify_endpoint_equivalence: bool = True,
  ):
    """Initializes the remote model interface.

    Args:
      serve_id: The serve ID to use for connecting to the model. To send each
        query to several equivalent model endpoints and use the first valid
        response, pass their serve IDs separated by commas. Entries starting
        with `grpc://` connect directly over gRPC; other entries use
        `robotics_api_connection`. For example,
        "grpc://10.0.0.5:10100,grpc://10.0.0.6:10100,my-cloud-serve-id".
      robotics_api_connection: Connection type for the Robotics API.
      task_instruction_key: The key of the task instruction in the observation.
      proprioceptive_observation_keys: The list of observation keys that are
        related to proprioceptive sensors (e.g. joints).
      image_observation_keys: A list of observation keys that are related to
        images.
      image_compression_jpeg_quality: The JPEG quality for encoding images.
      num_of_retries: The number of retries for inference calls to the server
        when the connection is CLOUD.
      method_name: The method name to call on the robotics API.
      additional_observations_providers: A sequence of providers for additional
        observations.
      request_timeout: Timeout in seconds for remote model inference requests.
        With several endpoints, it also bounds each query, and defaults to 30
        seconds.
      genai_base_url: The base URL to use for `CLOUD_GENAI`. If None, the
        default base URL is used.
      verify_endpoint_equivalence: With several endpoints, whether to check on
        connection that the endpoints serve the same model: every endpoint that
        reports a `serving_config` or `checkpoint_path` in its server info must
        report the same one. Endpoints that report neither, such as Cloud
        endpoints, are not compared. `checkpoint_path` is compared as the path
        string reported by each server, so pass False when the endpoints load
        the same checkpoint from different directories.

    Raises:
      ValueError: If `serve_id` names several endpoints that cannot be queried
        in parallel, such as `CLOUD_GENAI_LIVE` sessions, or that report
        different models.
    """

    self._serve_id = serve_id
    self._robotics_api_connection = robotics_api_connection
    self._image_compression_jpeg_quality = image_compression_jpeg_quality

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

    self._race_timeout_sec = (
        request_timeout
        if request_timeout is not None
        else _DEFAULT_RACE_TIMEOUT_SEC
    )
    endpoints = _connect_endpoints(
        serve_id,
        robotics_api_connection,
        request_timeout,
        self._race_timeout_sec,
        verify_endpoint_equivalence=verify_endpoint_equivalence,
        image_compression_jpeg_quality=image_compression_jpeg_quality,
        num_retries=num_of_retries,
        method_name=method_name,
        genai_base_url=genai_base_url,
    )
    self._endpoint_names = endpoints.names
    self._clients = endpoints.clients
    self._racer = endpoints.racer
    self._grpc_url = endpoints.grpc_url
    # The only client for a single endpoint, otherwise the first endpoint's.
    self._client = self._clients[0]
    self._method_name = method_name
    self._request_timeout = request_timeout
    # Queries answered and failed by the only endpoint; the racer keeps these
    # counts for several endpoints.
    self._single_endpoint_wins = 0
    self._single_endpoint_failures = 0
    self._last_endpoint: str | None = None
    self._last_remote_inference_time_ms = None
    self._last_network_overhead_ms = None
    self._last_client_image_encode_ms: float | None = None
    self._last_wire_transit_ms: float | None = None
    self._last_client_processing_ms: float | None = None
    self._last_rng_key: list[int] | None = None
    self._last_response_extras: dict[str, Any] = {}
    self._server_ping_ms: float | None = None
    self.ping_server()

  def close(self) -> None:
    """Cleans up resources associated with this model interface."""
    if self._racer is not None:
      self._racer.close()
    for client in self._clients:
      client.close()

  def reset(self) -> None:
    """Resets resources associated with this model interface between episodes."""
    for client in self._clients:
      client.reset()

  def refresh_connection(self) -> None:
    """Drops pooled connections and re-measures the server ping.

    Call after long idle periods so the next inference does not reuse a stale
    keep-alive connection. Must not be called while a query is in flight.
    With several endpoints, endpoints still finishing an earlier query are
    skipped.
    """
    for index in self._idle_endpoints():
      self._clients[index].refresh_connection()
    self.ping_server()

  @override
  def query_model(
      self,
      model_input: Mapping[str, np.ndarray],
      *,
      rng_key: jax.Array | None = None,
  ) -> np.ndarray:
    """Queries the model with the given observation."""
    del rng_key  # Unused.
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
    if self._racer is None:
      parsed = self._query_single_endpoint(serialized_contents)
    else:
      parsed = self._query_endpoint_race(self._racer, serialized_contents)
    return parsed.action_chunk

  def _query_single_endpoint(
      self, serialized_contents: list[Any]
  ) -> _ParsedResponse:
    """Queries the only endpoint and records the response."""
    # Serialize the observation to the format expected by the transport.
    if self._robotics_api_connection in (
        constants.RoboticsApiConnectionType.CLOUD_GENAI,
        constants.RoboticsApiConnectionType.LOCAL,
    ):
      contents, encode_ms = self._encode_contents(serialized_contents)
    else:
      contents, encode_ms = serialized_contents, None

    start_time_sec = time.perf_counter()
    try:
      response = self._client.models.generate_content(
          model=self._serve_id,
          contents=contents,
      )
      end_time_sec = time.perf_counter()
      parsed = _parse_response(response)
    except Exception:
      self._single_endpoint_failures += 1
      raise
    self._single_endpoint_wins += 1
    client_round_trip_ms = (end_time_sec - start_time_sec) * 1000.0

    self._record_response(
        parsed, self._serve_id, client_round_trip_ms, encode_ms
    )
    return parsed

  def _query_endpoint_race(
      self,
      racer: endpoint_racer.EndpointRacer[object, _ParsedResponse],
      serialized_contents: list[Any],
  ) -> _ParsedResponse:
    """Sends the query to all endpoints and records the first valid response.

    The contents are prepared once, as for a direct gRPC endpoint (images as
    JPEG parts, non-finite numbers replaced), and every endpoint receives the
    same contents; every client accepts that format. The recorded round trip
    also includes any time the query waited for an endpoint still finishing an
    earlier query.

    Args:
      racer: Racer over the endpoints.
      serialized_contents: Contents built from the observation.

    Returns:
      The first valid response.
    """
    contents, encode_ms = self._encode_contents(serialized_contents)

    start_time_sec = time.perf_counter()
    result = racer.send(contents, timeout=self._race_timeout_sec)
    client_round_trip_ms = (time.perf_counter() - start_time_sec) * 1000.0
    logging.debug(
        "Endpoint %s answered in %.1fms.",
        result.endpoint_name,
        client_round_trip_ms,
    )

    self._record_response(
        result.response, result.endpoint_name, client_round_trip_ms, encode_ms
    )
    return result.response

  def _encode_contents(
      self, serialized_contents: list[Any]
  ) -> tuple[Any, float]:
    """JPEG-encodes the images of the contents before the client call.

    Args:
      serialized_contents: Contents built from the observation.

    Returns:
      The contents in the client's format and the time spent encoding, in
      milliseconds.
    """
    start_sec = time.perf_counter()
    contents = genai_robotics.update_robotics_content_to_genai_format(
        serialized_contents,
        image_compression_jpeg_quality=self._image_compression_jpeg_quality,
    )
    return contents, (time.perf_counter() - start_sec) * 1000.0

  def _record_response(
      self,
      parsed: _ParsedResponse,
      endpoint: str,
      client_round_trip_ms: float,
      encode_ms: float | None,
  ) -> None:
    """Stores the response fields and latency metrics of the last query.

    Args:
      parsed: The response.
      endpoint: Serve ID of the endpoint that answered.
      client_round_trip_ms: Duration of the client call, in milliseconds.
      encode_ms: Time spent JPEG-encoding the images before the client call, in
        milliseconds, or None if the client encoded them itself.
    """
    self._last_endpoint = endpoint
    self._last_rng_key = parsed.rng_key
    self._last_response_extras = dict(parsed.extras)
    # Calculate remote inference time, wire transit, and client processing
    self._update_latency_metrics(parsed.raw_response, client_round_trip_ms)
    if encode_ms is not None:
      # Images were encoded before the client call, outside the client's own
      # encode timing.
      self._last_client_image_encode_ms = encode_ms + (
          self._last_client_image_encode_ms or 0.0
      )

  def _idle_endpoints(self) -> Sequence[int]:
    """Returns the indices of clients that are not busy with a query."""
    if self._racer is None:
      return range(len(self._clients))
    return self._racer.idle_endpoints()

  def _update_latency_metrics(
      self, response: Any, client_round_trip_ms: float
  ) -> None:
    """Calculates and updates remote inference time, wire transit, and overhead."""
    backend_req_time = getattr(response, "backend_request_time", None)
    backend_res_time = getattr(response, "backend_response_time", None)
    self._last_client_image_encode_ms = getattr(
        response, "client_image_encode_ms", None
    )
    client_rpc_ms = getattr(response, "client_rpc_ms", None)

    if isinstance(backend_req_time, str) and isinstance(backend_res_time, str):
      try:
        req_dt = datetime.datetime.fromisoformat(
            backend_req_time.replace("Z", "+00:00")
        )
        res_dt = datetime.datetime.fromisoformat(
            backend_res_time.replace("Z", "+00:00")
        )
        self._last_remote_inference_time_ms = (
            res_dt - req_dt
        ).total_seconds() * 1000.0
        self._last_network_overhead_ms = max(
            0.0, client_round_trip_ms - self._last_remote_inference_time_ms
        )
        if client_rpc_ms is not None:
          self._last_wire_transit_ms = max(
              0.0, client_rpc_ms - self._last_remote_inference_time_ms
          )
          self._last_client_processing_ms = max(
              0.0, client_round_trip_ms - client_rpc_ms
          )
        else:
          self._last_wire_transit_ms = None
          self._last_client_processing_ms = None
      except (ValueError, TypeError):
        self._last_remote_inference_time_ms = None
        self._last_network_overhead_ms = None
        self._last_wire_transit_ms = None
        self._last_client_processing_ms = None
    else:
      self._last_remote_inference_time_ms = None
      self._last_network_overhead_ms = None
      self._last_wire_transit_ms = None
      self._last_client_processing_ms = None

  @property
  def last_remote_inference_time_ms(self) -> float | None:
    """Remote model execution time in ms (backendResponseTime - backendRequestTime)."""
    return self._last_remote_inference_time_ms

  @property
  def last_wire_transit_ms(self) -> float | None:
    """Pure network flight time in ms across wire (client_rpc_ms - remote_inference_ms)."""
    return self._last_wire_transit_ms

  @property
  def last_client_processing_ms(self) -> float | None:
    """Client-side CPU processing time in ms (client_round_trip_ms - client_rpc_ms)."""
    return self._last_client_processing_ms

  @property
  def last_client_image_encode_ms(self) -> float | None:
    """Client CPU time in ms spent JPEG encoding all camera image feeds."""
    return self._last_client_image_encode_ms

  @property
  def last_network_overhead_ms(self) -> float | None:
    """Total non-server overhead in ms (client round-trip - remote inference)."""
    return self._last_network_overhead_ms

  @property
  def last_rng_key(self) -> list[int] | None:
    """Next PRNG seed key returned by the model server, if available."""
    return self._last_rng_key

  @property
  def last_response_extras(self) -> Mapping[str, Any]:
    """Response JSON fields of the last query not consumed by the SDK.

    Servers may attach diagnostic payloads next to the action chunk (e.g.
    `normalized_action_chunk` or base64-encoded latents). They are exposed here
    verbatim so tooling can inspect them without re-issuing the request.
    """
    return self._last_response_extras

  @property
  def last_endpoint(self) -> str | None:
    """Serve ID of the endpoint that answered the last query, if any."""
    return self._last_endpoint

  @property
  def endpoint_stats(self) -> dict[str, endpoint_racer.EndpointStats]:
    """Win and failure counts of each configured endpoint, keyed by serve ID.

    A win is a query answered by the endpoint; with several endpoints, one
    that it answered before the others. A failure is a call to the endpoint
    that raised, including calls that returned an invalid response.
    """
    if self._racer is not None:
      return self._racer.stats()
    return {
        self._serve_id: endpoint_racer.EndpointStats(
            wins=self._single_endpoint_wins,
            failures=self._single_endpoint_failures,
        )
    }

  def ping_server(self) -> float | None:
    """Measures and caches the round-trip ping time to the server in ms.

    With several endpoints, reports the lowest ping among the endpoints that
    are not busy with a query.

    Returns:
      The round-trip ping time in ms, or None if no endpoint could be pinged.
    """
    pings_ms = []
    for index in self._idle_endpoints():
      try:
        ping_ms = self._clients[index].ping()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to ping server %s: %s", self._endpoint_names[index], e
        )
        continue
      if ping_ms is not None:
        pings_ms.append(ping_ms)
    self._server_ping_ms = min(pings_ms, default=None)
    return self._server_ping_ms

  @property
  def server_ping_ms(self) -> float | None:
    """Most recent ping round-trip time in ms to the server."""
    return self._server_ping_ms
