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

"""Races requests across interchangeable endpoints.

`EndpointRacer` sends each request to every endpoint at the same time and
returns the first successful response. All endpoints are treated as equals, so
each request is answered by whichever endpoint is fastest for that request.

Calls to slower endpoints are not cancelled: they finish in the background and
their responses are dropped. Each endpoint has at most one call in flight. An
endpoint that is still busy with an earlier request receives the current one as
soon as it frees up, unless another endpoint has answered by then. This keeps
the load on every endpoint bounded, including servers that keep working on a
request after the client stops waiting for it.

Example:

  racer = endpoint_racer.EndpointRacer(
      endpoints=[query_server_a, query_server_b],
      endpoint_names=['server_a', 'server_b'],
  )
  result = racer.send(request, timeout=30.0)
  print(result.endpoint_name, result.response)
"""

from collections.abc import Callable, Mapping, Sequence
from concurrent import futures
import dataclasses
import threading
import time
from typing import Generic, TypeVar

from absl import logging

_RequestT = TypeVar('_RequestT')
_ResponseT = TypeVar('_ResponseT')

# Minimum interval in seconds between two logged failures of one endpoint.
_FAILURE_LOG_INTERVAL_SEC = 10.0


@dataclasses.dataclass(frozen=True)
class RaceResult(Generic[_ResponseT]):
  """First successful response to a raced request.

  Attributes:
    response: Response returned by the winning endpoint.
    endpoint_index: Index of the winning endpoint.
    endpoint_name: Name of the winning endpoint.
  """

  response: _ResponseT
  endpoint_index: int
  endpoint_name: str


@dataclasses.dataclass(frozen=True)
class EndpointStats:
  """Win and failure counts of one endpoint.

  Attributes:
    wins: Number of races won by this endpoint.
    failures: Number of calls to this endpoint that raised an exception.
  """

  wins: int = 0
  failures: int = 0


class AllEndpointsFailedError(RuntimeError):
  """Raised when every endpoint failed to answer a request.

  Attributes:
    errors: Error raised by each endpoint, keyed by endpoint name.
  """

  def __init__(self, errors: Mapping[str, Exception]):
    """Initializes the error.

    Args:
      errors: Error raised by each endpoint, keyed by endpoint name.
    """
    self.errors = dict(errors)
    details = '; '.join(
        f'{name}: {error!r}' for name, error in self.errors.items()
    )
    super().__init__(f'All {len(self.errors)} endpoints failed. {details}')


class EndpointRaceTimeoutError(TimeoutError):
  """Raised when no endpoint answered a request before the timeout."""


class EndpointRacerClosedError(RuntimeError):
  """Raised when a request is sent to, or still pending on, a closed racer."""


class _Race(Generic[_RequestT, _ResponseT]):
  """Tracks one request while it is raced across endpoints.

  All fields are guarded by the lock of the owning `EndpointRacer`, except
  `done`, which may be waited on without holding the lock.
  """

  def __init__(self, request: _RequestT, num_endpoints: int):
    self.request = request
    self.done = threading.Event()
    self.dispatched: set[int] = set()
    self.errors: dict[int, Exception] = {}
    self.result: RaceResult[_ResponseT] | None = None
    self._num_endpoints = num_endpoints

  def wants(self, index: int) -> bool:
    """Returns whether endpoint `index` should still receive this request."""
    return not self.done.is_set() and index not in self.dispatched

  def record_success(self, result: RaceResult[_ResponseT]) -> bool:
    """Records a successful response. Only the first one is kept.

    Args:
      result: The response and the endpoint that returned it.

    Returns:
      True if `result` won the race, False if the race was already over.
    """
    if self.done.is_set():
      return False
    self.result = result
    self.done.set()
    return True

  def record_failure(self, index: int, error: Exception) -> None:
    """Records a failure. The race ends once every endpoint has failed."""
    if self.done.is_set():
      return
    self.errors[index] = error
    if len(self.errors) == self._num_endpoints:
      self.done.set()


class EndpointRacer(Generic[_RequestT, _ResponseT]):
  """Sends each request to all endpoints and returns the first success.

  An endpoint is a blocking callable that takes a request and returns a
  response or raises. Endpoints are called on worker threads, with at most one
  call per endpoint in flight. A call succeeds if it returns without raising,
  so endpoints should raise on invalid responses.

  `send` is thread-safe. Requests waiting for a busy endpoint are handed to it
  in the order they were sent.
  """

  def __init__(
      self,
      endpoints: Sequence[Callable[[_RequestT], _ResponseT]],
      endpoint_names: Sequence[str] | None = None,
  ):
    """Initializes the racer.

    Args:
      endpoints: One blocking callable per endpoint.
      endpoint_names: Names used in results, errors, and logs. Defaults to the
        endpoint indices.

    Raises:
      ValueError: If `endpoints` is empty, or if `endpoint_names` and
        `endpoints` have different lengths.
    """
    if not endpoints:
      raise ValueError('At least one endpoint is required.')
    if endpoint_names is None:
      endpoint_names = [str(index) for index in range(len(endpoints))]
    if len(endpoint_names) != len(endpoints):
      raise ValueError(
          f'Got {len(endpoint_names)} endpoint names for'
          f' {len(endpoints)} endpoints.'
      )
    self._endpoints = tuple(endpoints)
    self._names = tuple(endpoint_names)
    self._lock = threading.Lock()
    self._busy = [False] * len(self._endpoints)
    self._open_races: list[_Race[_RequestT, _ResponseT]] = []
    self._closed = False
    # Per-endpoint failure count and time of the last logged failure, so one
    # endpoint that keeps failing does not hide the failures of the others.
    self._failure_counts = [0] * len(self._endpoints)
    self._last_failure_log_time = [float('-inf')] * len(self._endpoints)
    # Number of races each endpoint has won.
    self._win_counts = [0] * len(self._endpoints)
    self._executor = futures.ThreadPoolExecutor(
        max_workers=len(self._endpoints),
        thread_name_prefix='endpoint_racer',
    )

  @property
  def endpoint_names(self) -> Sequence[str]:
    """Names of the endpoints, in the order they were given."""
    return self._names

  def idle_endpoints(self) -> list[int]:
    """Returns the indices of endpoints that have no call in flight.

    An idle endpoint stays idle until the next `send`.
    """
    with self._lock:
      return [index for index, busy in enumerate(self._busy) if not busy]

  def stats(self) -> dict[str, EndpointStats]:
    """Returns the win and failure counts of each endpoint, keyed by name."""
    with self._lock:
      return {
          name: EndpointStats(wins=wins, failures=failures)
          for name, wins, failures in zip(
              self._names, self._win_counts, self._failure_counts
          )
      }

  def send(
      self, request: _RequestT, timeout: float | None = None
  ) -> RaceResult[_ResponseT]:
    """Sends `request` to all endpoints and returns the first success.

    Args:
      request: Request passed to every endpoint.
      timeout: Seconds to wait for a successful response. If None, waits until
        an endpoint succeeds or every endpoint has failed.

    Returns:
      The first successful response and the endpoint that returned it.

    Raises:
      AllEndpointsFailedError: If every endpoint failed.
      EndpointRaceTimeoutError: If no endpoint succeeded within `timeout`.
      EndpointRacerClosedError: If the racer is closed.
    """
    race: _Race[_RequestT, _ResponseT] = _Race(request, len(self._endpoints))
    with self._lock:
      if self._closed:
        raise EndpointRacerClosedError('EndpointRacer is closed.')
      self._open_races.append(race)
      for index, busy in enumerate(self._busy):
        if not busy:
          self._dispatch_locked(index, race)
    try:
      race.done.wait(timeout)
    finally:
      with self._lock:
        # Stops handing this request to endpoints that free up later.
        race.done.set()
        self._open_races.remove(race)
    return self._result_or_raise(race, timeout)

  def close(self) -> None:
    """Rejects new requests and wakes up pending `send` calls.

    Calls already in flight are not interrupted; their responses are dropped.
    """
    with self._lock:
      if self._closed:
        return
      self._closed = True
      for race in self._open_races:
        race.done.set()
    self._executor.shutdown(wait=False, cancel_futures=True)

  def _dispatch_locked(
      self, index: int, race: _Race[_RequestT, _ResponseT]
  ) -> None:
    """Starts a call of endpoint `index` for `race`."""
    self._busy[index] = True
    race.dispatched.add(index)
    self._executor.submit(self._call_endpoint, index, race)

  def _call_endpoint(
      self, index: int, race: _Race[_RequestT, _ResponseT]
  ) -> None:
    """Calls endpoint `index` on a worker thread and records the outcome.

    The endpoint is released even if the call raises something other than an
    `Exception`, so it can never stay busy without a running call.

    Args:
      index: Index of the endpoint to call.
      race: Race whose request is sent to the endpoint.
    """
    result: RaceResult[_ResponseT] | None = None
    error: Exception | None = None
    try:
      response = self._endpoints[index](race.request)
      result = RaceResult(
          response=response,
          endpoint_index=index,
          endpoint_name=self._names[index],
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      error = e
      self._log_failure(index, e)
    finally:
      with self._lock:
        if result is not None:
          if race.record_success(result):
            self._win_counts[index] += 1
        elif error is not None:
          race.record_failure(index, error)
        self._release_locked(index)

  def _log_failure(self, index: int, error: Exception) -> None:
    """Logs a failure of endpoint `index`, at most once per log interval."""
    now = time.monotonic()
    with self._lock:
      self._failure_counts[index] += 1
      failures = self._failure_counts[index]
      if now - self._last_failure_log_time[index] < _FAILURE_LOG_INTERVAL_SEC:
        return
      self._last_failure_log_time[index] = now
    logging.warning(
        'Endpoint %s failed (failure #%d): %r',
        self._names[index],
        failures,
        error,
    )

  def _release_locked(self, index: int) -> None:
    """Marks endpoint `index` idle and hands it the oldest request it missed."""
    self._busy[index] = False
    if self._closed:
      return
    for race in self._open_races:
      if race.wants(index):
        self._dispatch_locked(index, race)
        return

  def _result_or_raise(
      self, race: _Race[_RequestT, _ResponseT], timeout: float | None
  ) -> RaceResult[_ResponseT]:
    """Returns the result of a finished race, or raises why it has none."""
    if race.result is not None:
      return race.result
    errors = {self._names[index]: error for index, error in race.errors.items()}
    if len(errors) == len(self._endpoints):
      raise AllEndpointsFailedError(errors)
    if self._closed:
      raise EndpointRacerClosedError(
          'EndpointRacer was closed before any endpoint answered.'
      )
    running = [
        self._names[index]
        for index in sorted(race.dispatched)
        if index not in race.errors
    ]
    busy = [
        name
        for index, name in enumerate(self._names)
        if index not in race.dispatched
    ]
    raise EndpointRaceTimeoutError(
        f'No endpoint answered within {timeout}s. Still running: {running};'
        f' busy with earlier requests: {busy}; failed: {errors}.'
    )
