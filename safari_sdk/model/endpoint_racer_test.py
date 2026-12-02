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

from collections.abc import Callable
import threading
import time
from unittest import mock

from absl.testing import absltest

from safari_sdk.model import endpoint_racer

# Upper bound on how long a test waits for work on another thread.
_WAIT_SEC = 10.0


def _wait_until(condition: Callable[[], bool]) -> None:
  """Polls `condition` until it is true or `_WAIT_SEC` elapses."""
  deadline = time.monotonic() + _WAIT_SEC
  while not condition():
    if time.monotonic() > deadline:
      raise AssertionError('Condition was not met in time.')
    time.sleep(0.001)


class EndpointRacerTest(absltest.TestCase):

  def _make_racer(
      self,
      endpoints: list[Callable[[str], str]],
      names: list[str] | None = None,
  ) -> endpoint_racer.EndpointRacer[str, str]:
    racer = endpoint_racer.EndpointRacer(endpoints, names)
    self.addCleanup(racer.close)
    return racer

  def test_returns_first_successful_response(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)

    def slow(request: str) -> str:
      release_slow.wait(_WAIT_SEC)
      return f'slow:{request}'

    racer = self._make_racer(
        [slow, lambda request: f'fast:{request}'], ['slow', 'fast']
    )

    result = racer.send('a', timeout=_WAIT_SEC)

    self.assertEqual(
        result,
        endpoint_racer.RaceResult(
            response='fast:a', endpoint_index=1, endpoint_name='fast'
        ),
    )

  def test_failed_endpoint_does_not_end_the_race(self):
    failed = threading.Event()

    def failing(request: str) -> str:
      del request
      failed.set()
      raise ValueError('invalid response')

    def answers_after_failure(request: str) -> str:
      failed.wait(_WAIT_SEC)
      return f'ok:{request}'

    racer = self._make_racer([failing, answers_after_failure])

    result = racer.send('a', timeout=_WAIT_SEC)

    self.assertEqual(result.response, 'ok:a')
    self.assertEqual(result.endpoint_name, '1')

  def test_raises_when_all_endpoints_fail(self):
    def fail_a(request: str) -> str:
      raise ValueError(f'a rejected {request}')

    def fail_b(request: str) -> str:
      raise ConnectionError(f'b rejected {request}')

    racer = self._make_racer([fail_a, fail_b], ['a', 'b'])

    with self.assertRaises(endpoint_racer.AllEndpointsFailedError) as cm:
      racer.send('req', timeout=_WAIT_SEC)

    self.assertCountEqual(cm.exception.errors, ['a', 'b'])
    self.assertIsInstance(cm.exception.errors['b'], ConnectionError)

  def test_raises_when_no_endpoint_answers_in_time(self):
    release = threading.Event()
    self.addCleanup(release.set)

    def hangs(request: str) -> str:
      release.wait(_WAIT_SEC)
      return request

    racer = self._make_racer([hangs], ['hanging'])

    with self.assertRaisesRegex(
        endpoint_racer.EndpointRaceTimeoutError, 'hanging'
    ):
      racer.send('req', timeout=0.01)

  def test_busy_endpoint_is_not_called_again_until_it_frees_up(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)
    slow_requests = []

    def slow(request: str) -> str:
      slow_requests.append(request)
      release_slow.wait(_WAIT_SEC)
      return request

    racer = self._make_racer([slow, lambda request: request], ['slow', 'fast'])

    self.assertEqual(
        racer.send('first', timeout=_WAIT_SEC).endpoint_name, 'fast'
    )
    self.assertEqual(
        racer.send('second', timeout=_WAIT_SEC).endpoint_name, 'fast'
    )
    self.assertEqual(racer.idle_endpoints(), [1])

    release_slow.set()
    _wait_until(lambda: racer.idle_endpoints() == [0, 1])
    # 'second' was answered before 'slow' freed up, so it never received it.
    self.assertEqual(slow_requests, ['first'])

  def test_freed_endpoint_takes_the_open_request(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)
    slow_requests = []

    def slow(request: str) -> str:
      slow_requests.append(request)
      if request == 'first':
        release_slow.wait(_WAIT_SEC)
      return f'slow:{request}'

    def flaky(request: str) -> str:
      if request == 'second':
        # Frees 'slow' only after 'second' was sent while 'slow' was busy.
        release_slow.set()
        raise ConnectionError('flaky is down')
      return f'flaky:{request}'

    racer = self._make_racer([slow, flaky], ['slow', 'flaky'])
    self.assertEqual(
        racer.send('first', timeout=_WAIT_SEC).response, 'flaky:first'
    )

    result = racer.send('second', timeout=_WAIT_SEC)

    self.assertEqual(result.response, 'slow:second')
    self.assertEqual(slow_requests, ['first', 'second'])

  def test_single_endpoint(self):
    racer = self._make_racer([lambda request: request.upper()])

    result = racer.send('req')

    self.assertEqual(result.response, 'REQ')
    self.assertEqual(result.endpoint_name, '0')

  def test_concurrent_sends_each_get_their_own_response(self):
    racer = self._make_racer([lambda r: f'a:{r}', lambda r: f'b:{r}'])
    results = {}

    def send(request: str) -> None:
      results[request] = racer.send(request, timeout=_WAIT_SEC).response

    senders = [threading.Thread(target=send, args=(str(i),)) for i in range(20)]
    for sender in senders:
      sender.start()
    for sender in senders:
      sender.join(_WAIT_SEC)

    self.assertLen(results, 20)
    for request, response in results.items():
      self.assertIn(response, (f'a:{request}', f'b:{request}'))

  def test_close_wakes_up_pending_send(self):
    started = threading.Event()
    release = threading.Event()
    self.addCleanup(release.set)

    def hangs(request: str) -> str:
      started.set()
      release.wait(_WAIT_SEC)
      return request

    racer = endpoint_racer.EndpointRacer([hangs])
    errors = []

    def send() -> None:
      try:
        racer.send('req')
      except endpoint_racer.EndpointRacerClosedError as e:
        errors.append(e)

    sender = threading.Thread(target=send)
    sender.start()
    self.assertTrue(started.wait(_WAIT_SEC))

    racer.close()
    sender.join(_WAIT_SEC)

    self.assertFalse(sender.is_alive())
    self.assertLen(errors, 1)

  def test_send_after_close_raises(self):
    racer = endpoint_racer.EndpointRacer([lambda request: request])
    racer.close()

    with self.assertRaises(endpoint_racer.EndpointRacerClosedError):
      racer.send('req')

  def test_endpoint_is_released_when_recording_its_failure_raises(self):
    attempts = []

    def fails_once(request: str) -> str:
      attempts.append(request)
      if len(attempts) == 1:
        raise ValueError('transient failure')
      return f'ok:{request}'

    racer = self._make_racer([fails_once], ['flaky'])

    with mock.patch.object(
        racer, '_log_failure', side_effect=RuntimeError('logging broke')
    ):
      with self.assertRaises(endpoint_racer.AllEndpointsFailedError):
        racer.send('first', timeout=_WAIT_SEC)

    # The endpoint is idle again, so the next request is served normally.
    self.assertEqual(racer.idle_endpoints(), [0])
    self.assertEqual(
        racer.send('second', timeout=_WAIT_SEC).response, 'ok:second'
    )

  def test_failures_are_logged_per_endpoint(self):
    def fail_a(request: str) -> str:
      raise ValueError(f'a rejected {request}')

    def fail_b(request: str) -> str:
      raise ValueError(f'b rejected {request}')

    racer = self._make_racer([fail_a, fail_b], ['a', 'b'])

    with self.assertLogs(level='WARNING') as logs:
      with self.assertRaises(endpoint_racer.AllEndpointsFailedError):
        racer.send('req', timeout=_WAIT_SEC)
      with self.assertRaises(endpoint_racer.AllEndpointsFailedError):
        racer.send('req', timeout=_WAIT_SEC)

    # Both endpoints are logged, and the second failure of each is throttled.
    messages = '\n'.join(logs.output)
    self.assertIn('Endpoint a failed (failure #1)', messages)
    self.assertIn('Endpoint b failed (failure #1)', messages)
    self.assertNotIn('failure #2', messages)

  def test_default_endpoint_names(self):
    racer = self._make_racer([lambda r: r, lambda r: r])

    self.assertEqual(racer.endpoint_names, ('0', '1'))

  def test_stats_count_wins_and_failures_per_endpoint(self):
    release_slow = threading.Event()
    self.addCleanup(release_slow.set)

    def slow(request: str) -> str:
      release_slow.wait(_WAIT_SEC)
      return f'slow:{request}'

    def failing(request: str) -> str:
      raise ValueError(f'rejected {request}')

    racer = self._make_racer(
        [slow, failing, lambda request: f'fast:{request}'],
        ['slow', 'failing', 'fast'],
    )
    self.assertEqual(
        racer.stats(),
        {name: endpoint_racer.EndpointStats() for name in racer.endpoint_names},
    )

    self.assertEqual(racer.send('a', timeout=_WAIT_SEC).endpoint_name, 'fast')
    # 'failing' may still be recording its failure; wait until it is idle so
    # that it takes part in the next race. 'slow' is still busy with 'a'.
    _wait_until(lambda: racer.idle_endpoints() == [1, 2])
    self.assertEqual(racer.send('b', timeout=_WAIT_SEC).endpoint_name, 'fast')
    # 'slow' answers 'a' after 'fast' already won it, which is not a win.
    release_slow.set()
    _wait_until(lambda: racer.idle_endpoints() == [0, 1, 2])
    _wait_until(lambda: racer.stats()['failing'].failures == 2)

    self.assertEqual(
        racer.stats(),
        {
            'slow': endpoint_racer.EndpointStats(wins=0, failures=0),
            'failing': endpoint_racer.EndpointStats(wins=0, failures=2),
            'fast': endpoint_racer.EndpointStats(wins=2, failures=0),
        },
    )

  def test_rejects_invalid_arguments(self):
    with self.assertRaisesRegex(ValueError, 'At least one endpoint'):
      endpoint_racer.EndpointRacer([])
    with self.assertRaisesRegex(ValueError, 'endpoint names'):
      endpoint_racer.EndpointRacer([lambda r: r], ['a', 'b'])


if __name__ == '__main__':
  absltest.main()
