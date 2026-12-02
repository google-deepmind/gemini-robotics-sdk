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

"""Unit tests for bidi_remote_model_interface."""

from concurrent import futures
import datetime
import json
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dm_env import specs
import grpc
import numpy as np

from safari_sdk.model import additional_observations_provider
from safari_sdk.model import bidi_remote_model_interface
from safari_sdk.model import bidi_session
from safari_sdk.model import constants
from safari_sdk.model import remote_model_interface
from safari_sdk.protos import modelserving_pb2

_UTC = datetime.timezone.utc


def _make_bidi_model(**overrides):
  kwargs = dict(
      serve_id="test_serve_id",
      robotics_api_connection=constants.RoboticsApiConnectionType.CLOUD,
      task_instruction_key="test_instruction_key",
      proprioceptive_observation_keys=("test_joint_1",),
      image_observation_keys=("test_camera_1",),
      image_compression_jpeg_quality=75,
      request_timeout=30.0,
  )
  kwargs.update(overrides)
  return bidi_remote_model_interface.BidiRemoteModelInterface(**kwargs)


def _make_obs(image_size: int = 10):
  return {
      "test_camera_1": np.zeros((image_size, image_size, 3), dtype=np.uint8),
      "test_joint_1": np.array([0.0]),
      "test_instruction_key": np.array("task", dtype=np.object_),
  }


def _make_session(
    *,
    ping: datetime.timedelta = datetime.timedelta(milliseconds=15.5),
) -> mock.Mock:
  """Returns an autospecced `BidiSession` with typed timing defaults.

  Args:
    ping: What `ping()` returns.
  """
  session = mock.create_autospec(
      bidi_session.BidiSession, instance=True, spec_set=True
  )
  session.use_msgpack = False
  session.ping.return_value = ping
  session.send_observation.return_value = 1
  session.get_request_send_time.return_value = 0.0
  session.get_chunk_arrive_time.return_value = 0.0
  return session


def _make_response(
    action_chunk,
    *,
    chunk_index: int = 0,
    final_chunk: bool = True,
    backend_request_time: datetime.datetime | None = None,
    backend_response_time: datetime.datetime | None = None,
) -> modelserving_pb2.CmCustomBidiResponse:
  """Returns an ACTION_CHUNK response carrying `action_chunk` as JSON."""
  response = modelserving_pb2.CmCustomBidiResponse(
      response_type=modelserving_pb2.CmCustomBidiResponse.ACTION_CHUNK,
      output_bytes=json.dumps({"action_chunk": action_chunk}).encode("utf-8"),
      request_id=1,
      chunk_index=chunk_index,
      final_chunk=final_chunk,
  )
  if backend_request_time is not None:
    response.backend_request_time.FromDatetime(backend_request_time)
  if backend_response_time is not None:
    response.backend_response_time.FromDatetime(backend_response_time)
  return response


def _install_session(bidi_model, *sessions: mock.Mock) -> mock.Mock:
  """Makes `bidi_model` open `sessions` in turn; returns the patched opener."""
  bidi_model._open_bidi_session = mock.create_autospec(
      bidi_model._open_bidi_session, side_effect=list(sessions)
  )
  return bidi_model._open_bidi_session


def _rounded(
    latency_ms: dict[str, float | None], ndigits: int = 3
) -> dict[str, float | None]:
  """Rounds the measured values of `latency_ms` so they compare exactly."""
  return {
      key: None if value is None else round(value, ndigits)
      for key, value in latency_ms.items()
  }


class RequestTimeoutTest(parameterized.TestCase):
  """Tests for request_timeout validation in BidiRemoteModelInterface."""

  @parameterized.parameters(0, 0.0, -1, -0.5)
  def test_interface_rejects_non_positive_timeout_at_construction(
      self, request_timeout
  ):
    with self.assertRaisesRegex(ValueError, "must be positive"):
      _make_bidi_model(request_timeout=request_timeout)

  def test_interface_requires_request_timeout(self):
    kwargs = {
        "serve_id": "test_serve_id",
        "robotics_api_connection": constants.RoboticsApiConnectionType.CLOUD,
        "task_instruction_key": "test_instruction_key",
        "proprioceptive_observation_keys": ("test_joint_1",),
        "image_observation_keys": ("test_camera_1",),
        "image_compression_jpeg_quality": 75,
    }
    with self.assertRaises(TypeError):
      getattr(bidi_remote_model_interface, "BidiRemoteModelInterface")(**kwargs)


class BidiRemoteModelInterfaceTest(parameterized.TestCase):

  def test_interface(self):
    bidi_model = _make_bidi_model()
    self.assertIsInstance(
        bidi_model, bidi_remote_model_interface.BidiRemoteModelInterface
    )
    self.assertNotIsInstance(
        bidi_model, remote_model_interface.RemoteModelInterface
    )
    self.assertFalse(hasattr(bidi_model, "_client"))

  def test_additional_observations_are_added(self):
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

    bidi_model = _make_bidi_model(
        additional_observations_providers=[mock_provider_1, mock_provider_2],
    )

    self.assertIn(
        "additional_obs_1", bidi_model._proprioceptive_observation_keys
    )
    self.assertIn("additional_obs_2", bidi_model._string_observations_keys)

  def test_open_bidi_session(self):
    bidi_model = _make_bidi_model(request_timeout=45)
    mock_session = _make_session()
    with mock.patch.object(
        bidi_session.BidiSession, "create", return_value=mock_session
    ) as mock_create:
      session = bidi_model._open_bidi_session()
      self.assertEqual(session, mock_session)
      mock_create.assert_called_once_with(
          connection_type=constants.RoboticsApiConnectionType.CLOUD,
          model_id="test_serve_id",
          timeout=45,
      )

  def test_query_model_without_reset_raises_runtime_error(self):
    """Verifies that calling query_model before reset() raises RuntimeError."""
    bidi_model = _make_bidi_model()
    with self.assertRaisesRegex(RuntimeError, "no active session"):
      bidi_model.query_model(_make_obs())

  def test_query_model_records_telemetry(self):
    bidi_model = _make_bidi_model()
    mock_session = _make_session(ping=datetime.timedelta(milliseconds=15.5))
    mock_session.get_response.return_value = _make_response(
        [[1.0, 2.0], [3.0, 4.0]],
        backend_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=_UTC
        ),
        backend_response_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, 50000, tzinfo=_UTC
        ),
    )
    mock_session.get_request_send_time.return_value = 100.025
    mock_session.get_chunk_arrive_time.return_value = 100.095
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    # perf_counter() is read, in order: at query start, twice inside the image
    # encoder (10ms), and around the chunk decode (5ms).
    time_values = iter([100.0, 100.01, 100.02, 100.095, 100.10])
    with mock.patch.object(time, "perf_counter", side_effect=time_values):
      horizon = bidi_model.query_model(_make_obs(image_size=100))
      action_chunk = horizon.snapshot(wait_until_exhausted=True)

    bidi_model._open_bidi_session.assert_called_once()
    mock_session.start.assert_called_once()
    mock_session.ping.assert_called_once()
    mock_session.send_observation.assert_called_once()
    mock_session.get_response.assert_called_once_with(1, timeout=30.0)
    mock_session.get_chunk_arrive_time.assert_called_once_with(1, 0)
    np.testing.assert_array_equal(
        action_chunk, np.array([[1.0, 2.0], [3.0, 4.0]])
    )

    telemetry = horizon.telemetry
    self.assertEqual(
        telemetry.server_request_time,
        datetime.datetime(2026, 5, 15, 1, 0, 0, tzinfo=_UTC),
    )
    self.assertEqual(
        telemetry.server_response_time,
        datetime.datetime(2026, 5, 15, 1, 0, 0, 50000, tzinfo=_UTC),
    )
    self.assertEqual(telemetry.client_start_time_sec, 100.0)
    self.assertEqual(telemetry.client_send_time_sec, 100.025)
    self.assertEqual(telemetry.client_recv_times_sec, [100.095])
    self.assertEqual(
        _rounded(telemetry.latency_ms()),
        {
            "remote_inference_ms": 50.0,
            "client_image_encode_ms": 10.0,
            # (100.025 - 100.0) pre-send + (100.10 - 100.095) decode.
            "client_processing_ms": 30.0,
            # (100.095 - 100.025) stream round trip - 50ms remote.
            "client_wire_transit_ms": 20.0,
            # 70ms stream round trip + 30ms client processing.
            "inference_total_ms": 100.0,
            "network_overhead_ms": 50.0,
            "server_ping_ms": 15.5,
        },
    )

    # Test close
    bidi_model.close()
    mock_session.close.assert_called_once()
    self.assertIsNone(bidi_model._bidi_session)

  def test_query_model_without_backend_timestamps_has_no_remote_inference(
      self,
  ):
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.get_response.return_value = _make_response(
        [[1.0, 2.0]],
        backend_response_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, 50000, tzinfo=_UTC
        ),
    )
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    horizon = bidi_model.query_model(_make_obs())
    horizon.snapshot(wait_until_exhausted=True)

    telemetry = horizon.telemetry
    self.assertIsNone(telemetry.server_request_time)
    self.assertIsNone(telemetry.server_duration)
    self.assertIsNone(telemetry.network_overhead_duration)
    latency_ms = telemetry.latency_ms()
    self.assertIsNone(latency_ms["remote_inference_ms"])
    self.assertIsNone(latency_ms["network_overhead_ms"])
    # Purely client-side metrics are still available.
    self.assertIsNotNone(latency_ms["inference_total_ms"])
    self.assertIsNotNone(latency_ms["client_processing_ms"])

  def test_reset_tolerates_ping_failure(self):
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.ping.side_effect = grpc.RpcError("unreachable")
    mock_session.get_response.return_value = _make_response([[1.0, 2.0]])
    _install_session(bidi_model, mock_session)

    bidi_model.reset()  # Must not raise.

    horizon = bidi_model.query_model(_make_obs())
    horizon.snapshot(wait_until_exhausted=True)
    self.assertIsNone(horizon.telemetry.server_ping_duration)
    self.assertIsNone(horizon.telemetry.latency_ms()["server_ping_ms"])

  def test_destructor_closes_session(self):
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    bidi_model._bidi_session = mock_session
    bidi_model.__del__()
    mock_session.close.assert_called_once()
    self.assertIsNone(bidi_model._bidi_session)

  def test_concurrent_query_model_thread_safe(self):
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.get_response.return_value = _make_response([[1.0, 2.0]])
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    obs = _make_obs(image_size=100)
    num_threads = 5
    with futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
      task_futures = [
          executor.submit(
              lambda: bidi_model.query_model(obs).snapshot(
                  wait_until_exhausted=True
              )
          )
          for _ in range(num_threads)
      ]
      results = [f.result() for f in task_futures]

    self.assertLen(results, num_threads)
    for res in results:
      np.testing.assert_array_equal(res, np.array([[1.0, 2.0]]))

    bidi_model._open_bidi_session.assert_called_once()
    mock_session.start.assert_called_once()
    self.assertEqual(mock_session.send_observation.call_count, num_threads)

  def test_persistent_session_across_queries(self):
    """Verifies that query_model reuses the persistent session across queries."""
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.send_observation.side_effect = [1, 2]
    mock_session.get_response.side_effect = [
        _make_response([[1.0, 2.0]]),
        _make_response([[10.0, 20.0]]),
    ]
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    obs = _make_obs(image_size=100)

    # Query 1: streams over session initialized by reset()
    chunk_1 = bidi_model.query_model(obs).snapshot(wait_until_exhausted=True)
    np.testing.assert_array_equal(chunk_1, np.array([[1.0, 2.0]]))
    mock_session.start.assert_called_once()
    mock_session.send_observation.assert_called_once()

    # Query 2: reuses the persistent session without re-opening
    chunk_2 = bidi_model.query_model(obs).snapshot(wait_until_exhausted=True)
    np.testing.assert_array_equal(chunk_2, np.array([[10.0, 20.0]]))
    bidi_model._open_bidi_session.assert_called_once()
    self.assertEqual(mock_session.send_observation.call_count, 2)
    self.assertEqual(bidi_model._bidi_session, mock_session)

  def test_query_after_close_raises_error(self):
    """Verifies that calling query_model after close() raises RuntimeError."""
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.get_response.return_value = _make_response([[1.0, 2.0]])
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    obs = _make_obs(image_size=100)

    # First query succeeds
    bidi_model.query_model(obs).snapshot(wait_until_exhausted=True)
    mock_session.start.assert_called_once()

    # Terminal close
    bidi_model.close()
    mock_session.close.assert_called_once()
    self.assertIsNone(bidi_model._bidi_session)

    # Subsequent query raises RuntimeError
    with self.assertRaisesRegex(RuntimeError, "has been closed"):
      bidi_model.query_model(obs)

  def test_reset_closes_previous_session_and_starts_new_session(self):
    """Verifies that reset() closes active session and immediately starts a new one."""
    bidi_model = _make_bidi_model()
    mock_session_1 = _make_session()
    mock_session_1.get_response.return_value = _make_response([[1.0, 2.0]])
    mock_session_2 = _make_session()
    mock_session_2.get_response.return_value = _make_response([[3.0, 4.0]])
    _install_session(bidi_model, mock_session_1, mock_session_2)

    obs = _make_obs(image_size=100)

    # reset() opens session 1
    bidi_model.reset()
    mock_session_1.start.assert_called_once()
    self.assertEqual(bidi_model._open_bidi_session.call_count, 1)

    # Query 1 streams over session 1
    chunk_1 = bidi_model.query_model(obs).snapshot(wait_until_exhausted=True)
    np.testing.assert_array_equal(chunk_1, np.array([[1.0, 2.0]]))

    # reset() closes session 1 and immediately starts fresh session 2
    bidi_model.reset()
    mock_session_1.close.assert_called_once()
    mock_session_2.start.assert_called_once()
    self.assertEqual(bidi_model._bidi_session, mock_session_2)
    self.assertEqual(bidi_model._open_bidi_session.call_count, 2)

    # Query 2 reuses the already active session 2
    chunk_2 = bidi_model.query_model(obs).snapshot(wait_until_exhausted=True)
    np.testing.assert_array_equal(chunk_2, np.array([[3.0, 4.0]]))
    self.assertEqual(bidi_model._open_bidi_session.call_count, 2)

  def test_query_model_flags_only_the_final_chunk(self):
    """`is_exhausted` must reflect the server's `final_chunk` flag."""
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.get_response.side_effect = [
        _make_response([[1.0, 2.0]], chunk_index=0, final_chunk=False),
        TimeoutError(),
        TimeoutError(),
        TimeoutError(),
        _make_response([[3.0, 4.0]], chunk_index=1, final_chunk=True),
    ]
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    horizon = bidi_model.query_model(_make_obs())

    self.assertFalse(horizon.is_complete)
    self.assertFalse(horizon.is_exhausted)
    np.testing.assert_array_equal(horizon.snapshot(), np.array([[1.0, 2.0]]))
    self.assertTrue(horizon.is_complete)
    self.assertFalse(horizon.is_exhausted)
    np.testing.assert_array_equal(
        horizon.snapshot(), np.array([[1.0, 2.0], [3.0, 4.0]])
    )
    self.assertTrue(horizon.has_arrived_actions())
    self.assertEqual(horizon.available_actions_count, 2)
    np.testing.assert_array_equal(
        horizon.available_actions(), np.array([[1.0, 2.0], [3.0, 4.0]])
    )
    horizon.take_next_action()
    self.assertTrue(horizon.has_arrived_actions())
    self.assertEqual(horizon.available_actions_count, 1)
    np.testing.assert_array_equal(
        horizon.available_actions(), np.array([[3.0, 4.0]])
    )
    horizon.take_next_action()
    self.assertFalse(horizon.has_arrived_actions())
    self.assertEqual(horizon.available_actions_count, 0)
    self.assertEqual(horizon.available_actions().shape[0], 0)
    self.assertTrue(horizon.is_exhausted)
    # Each chunk's arrival was looked up against its own index.
    mock_session.get_chunk_arrive_time.assert_has_calls(
        [mock.call(1, 0), mock.call(1, 1)]
    )

  def test_available_actions_drains_newly_arrived_chunks(self):
    """`available_actions` must drain ready chunks before slicing."""
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.get_response.side_effect = [
        _make_response(
            [[1.0, 2.0], [3.0, 4.0]], chunk_index=0, final_chunk=False
        ),
        TimeoutError(),
        TimeoutError(),
        _make_response([[5.0, 6.0]], chunk_index=1, final_chunk=True),
    ]
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    horizon = bidi_model.query_model(_make_obs())

    np.testing.assert_array_equal(
        horizon.available_actions(),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    np.testing.assert_array_equal(
        horizon.take_next_action(), np.array([1.0, 2.0])
    )
    np.testing.assert_array_equal(
        horizon.available_actions(),
        np.array([[3.0, 4.0], [5.0, 6.0]]),
    )

  def test_bidi_model_telemetry_latency(self):
    telemetry = bidi_remote_model_interface.BidiModelTelemetry(
        server_request_time=datetime.datetime(
            2026, 5, 15, 1, 0, 0, tzinfo=_UTC
        ),
        server_response_times=[
            datetime.datetime(2026, 5, 15, 1, 0, 0, 50000, tzinfo=_UTC)
        ],
        client_start_time_sec=10.0,
        client_send_time_sec=10.012,
        client_recv_times_sec=[10.0755],
        client_decode_start_times_sec=[10.0755],
        client_decode_end_times_sec=[10.0815],
        client_image_encode_duration=datetime.timedelta(milliseconds=8.2),
        server_ping_duration=datetime.timedelta(milliseconds=15.0),
        rng_key=[42],
    )
    latency_ms = telemetry.latency_ms()
    self.assertEqual(
        _rounded(latency_ms),
        {
            "remote_inference_ms": 50.0,
            "client_image_encode_ms": 8.2,
            # (10.0755 - 10.012) stream round trip - 50ms remote.
            "client_wire_transit_ms": 13.5,
            # (10.012 - 10.0) pre-send + (10.0815 - 10.0755) decode.
            "client_processing_ms": 18.0,
            # 63.5ms stream round trip + 18ms client processing.
            "inference_total_ms": 81.5,
            "network_overhead_ms": 31.5,
            "server_ping_ms": 15.0,
        },
    )
    self.assertEqual(telemetry.rng_key, [42])

  def test_bidi_model_telemetry_multi_chunk_accumulation(self):
    telemetry = bidi_remote_model_interface.BidiModelTelemetry(
        client_start_time_sec=10.0,
        client_send_time_sec=10.010,
    )
    request_time = datetime.datetime(2026, 5, 15, 1, 0, 0, tzinfo=_UTC)
    telemetry.record_chunk(
        _make_response(
            [[1.0]],
            chunk_index=0,
            final_chunk=False,
            backend_request_time=request_time,
            backend_response_time=request_time
            + datetime.timedelta(milliseconds=30),
        ),
        client_recv_time_sec=10.050,
        client_decode_start_time_sec=10.050,
        client_decode_end_time_sec=10.055,
        rng_key=None,
    )
    telemetry.record_chunk(
        _make_response(
            [[2.0]],
            chunk_index=1,
            final_chunk=True,
            backend_request_time=request_time,
            backend_response_time=request_time
            + datetime.timedelta(milliseconds=60),
        ),
        client_recv_time_sec=10.080,
        client_decode_start_time_sec=10.080,
        client_decode_end_time_sec=10.088,
        rng_key=[7],
    )

    self.assertEqual(telemetry.server_request_time, request_time)
    self.assertLen(telemetry.server_response_times, 2)
    self.assertEqual(telemetry.client_recv_times_sec, [10.050, 10.080])
    self.assertEqual(telemetry.rng_key, [7])
    latency_ms = _rounded(telemetry.latency_ms())
    # remote_inference uses the latest chunk's response time (60ms).
    self.assertEqual(latency_ms["remote_inference_ms"], 60.0)
    # (10.010 - 10.0) + (5ms + 8ms) = 23ms.
    self.assertEqual(latency_ms["client_processing_ms"], 23.0)
    # (10.080 - 10.010) stream round trip + 23ms client processing.
    self.assertEqual(latency_ms["inference_total_ms"], 93.0)

  def test_bidi_model_telemetry_defaults(self):
    telemetry = bidi_remote_model_interface.BidiModelTelemetry()
    self.assertIsNone(telemetry.rng_key)
    self.assertEqual(
        telemetry.latency_ms(),
        {key: None for key in bidi_remote_model_interface.LATENCY_METRIC_KEYS},
    )

  def test_query_model_yields_every_chunk_in_order(self):
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_session.send_observation.return_value = 7
    mock_session.get_response.side_effect = [
        _make_response([[1.0, 2.0]], chunk_index=0, final_chunk=False),
        _make_response([[3.0, 4.0]], chunk_index=1, final_chunk=False),
        _make_response([[5.0, 6.0]], chunk_index=2, final_chunk=True),
    ]
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    horizon = bidi_model.query_model(_make_obs())

    np.testing.assert_array_equal(
        horizon.snapshot(wait_until_exhausted=True),
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    # Chunks must be retrieved against the id that was sent.
    mock_session.get_response.assert_called_with(7, timeout=30.0)

  def test_query_model_sends_observation_eagerly(self):
    """The observation must be in flight before the caller reads any actions."""
    bidi_model = _make_bidi_model()
    mock_session = _make_session()
    mock_response = _make_response([[1.0, 2.0]])
    reads = []

    def get_response(request_id, timeout=None):
      del request_id, timeout
      if reads:
        raise TimeoutError()
      reads.append(mock_response)
      return mock_response

    mock_session.get_response.side_effect = get_response
    _install_session(bidi_model, mock_session)
    bidi_model.reset()

    horizon = bidi_model.query_model(_make_obs())

    # Not a single read yet, but the send must already have happened.
    mock_session.send_observation.assert_called_once()
    # Opening the response stream reads nothing from it: retrieval stays lazy.
    self.assertEmpty(reads)

    np.testing.assert_array_equal(
        horizon.take_next_action(), np.array([1.0, 2.0])
    )
    self.assertLen(reads, 1)


if __name__ == "__main__":
  absltest.main()
