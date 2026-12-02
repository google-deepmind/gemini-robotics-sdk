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

"""Unit tests for service.py."""

import os
import socket
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import httplib2

from safari_sdk import service


class QoSTest(absltest.TestCase):

  def test_apply_dscp_marking_success(self):
    mock_sock = mock.MagicMock(spec=socket.socket)
    service._apply_dscp_marking(mock_sock, dscp=32)

    # DSCP 32 shifted by 2 is 128 (0x80)
    expected_val = 32 << 2
    mock_sock.setsockopt.assert_any_call(
        socket.IPPROTO_IPV6, socket.IPV6_TCLASS, expected_val
    )
    mock_sock.setsockopt.assert_any_call(
        socket.IPPROTO_IP, socket.IP_TOS, expected_val
    )

  def test_apply_dscp_marking_none_socket(self):
    # Should safely return without error when sock is None
    service._apply_dscp_marking(None, dscp=32)

  def test_apply_dscp_marking_disabled_when_negative(self):
    mock_sock = mock.MagicMock(spec=socket.socket)
    service._apply_dscp_marking(mock_sock, dscp=-1)
    mock_sock.setsockopt.assert_not_called()

  def test_apply_dscp_marking_partial_oserror_still_succeeds(self):
    mock_sock = mock.MagicMock(spec=socket.socket)
    # First call (IPV6_TCLASS) raises OSError, second call (IP_TOS) succeeds
    mock_sock.setsockopt.side_effect = [OSError("IPv6 not supported"), None]

    with (
        mock.patch.object(service.logging, "info") as mock_info,
        mock.patch.object(service.logging, "warning") as mock_warning,
    ):
      service._apply_dscp_marking(mock_sock, dscp=16)
      mock_info.assert_called_once()
      mock_warning.assert_not_called()

  def test_apply_dscp_marking_all_oserror_logs_warning(self):
    mock_sock = mock.MagicMock(spec=socket.socket)
    mock_sock.setsockopt.side_effect = OSError("Operation not permitted")

    with mock.patch.object(service.logging, "warning") as mock_warning:
      service._apply_dscp_marking(mock_sock, dscp=16)
      mock_warning.assert_called_once()

  def test_qos_https_connection_marks_socket_on_connect(self):
    mock_sock = mock.MagicMock(spec=socket.socket)
    service._QoSHttp(timeout=10, dscp=32)
    conn = service._QoSHTTPSConnection("roboticsdeveloper.googleapis.com", 443)
    conn.sock = mock_sock

    with mock.patch.object(
        httplib2.HTTPSConnectionWithTimeout, "connect"
    ) as mock_super_connect:
      conn.connect()
      mock_super_connect.assert_called_once()
      mock_sock.setsockopt.assert_any_call(
          socket.IPPROTO_IPV6, socket.IPV6_TCLASS, 128
      )
      mock_sock.setsockopt.assert_any_call(
          socket.IPPROTO_IP, socket.IP_TOS, 128
      )

  def test_qos_https_connection_no_socket_on_connect(self):
    service._QoSHttp(timeout=10, dscp=32)
    conn = service._QoSHTTPSConnection("roboticsdeveloper.googleapis.com", 443)
    conn.sock = None

    with mock.patch.object(
        httplib2.HTTPSConnectionWithTimeout, "connect"
    ) as mock_super_connect, mock.patch.object(
        service, "_apply_dscp_marking"
    ) as mock_apply_dscp:
      conn.connect()
      mock_super_connect.assert_called_once()
      mock_apply_dscp.assert_not_called()

  def test_qos_http_uses_qos_https_connection_for_https(self):
    http = service._QoSHttp(timeout=10, dscp=32)
    with mock.patch.object(httplib2.Http, "request") as mock_super_request:
      http.request("https://roboticsdeveloper.googleapis.com/test")
      mock_super_request.assert_called_once()
      _, kwargs = mock_super_request.call_args
      self.assertEqual(kwargs["connection_type"], service._QoSHTTPSConnection)

  def test_qos_http_does_not_override_connection_for_http(self):
    http = service._QoSHttp(timeout=10, dscp=32)
    with mock.patch.object(httplib2.Http, "request") as mock_super_request:
      http.request("http://roboticsdeveloper.googleapis.com/test")
      mock_super_request.assert_called_once()
      _, kwargs = mock_super_request.call_args
      self.assertIsNone(kwargs["connection_type"])

  def test_qos_http_preserves_explicit_connection_type(self):
    http = service._QoSHttp(timeout=10, dscp=32)
    custom_conn_type = httplib2.HTTPSConnectionWithTimeout
    with mock.patch.object(httplib2.Http, "request") as mock_super_request:
      http.request(
          "https://roboticsdeveloper.googleapis.com/test",
          connection_type=custom_conn_type,
      )
      mock_super_request.assert_called_once()
      _, kwargs = mock_super_request.call_args
      self.assertIs(kwargs["connection_type"], custom_conn_type)


class GetServiceTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.dir.cleanup)
    env_patcher = mock.patch.dict(os.environ)
    env_patcher.start()
    self.addCleanup(env_patcher.stop)
    os.environ.pop("DAPPER_TRACING_COOKIE", None)

  @mock.patch("googleapiclient.discovery.build")
  def test_get_service_with_dscp(self, mock_build):
    result = service.get_service("test_key", timeout=10, dscp=32)
    self.assertEqual(result, mock_build.return_value)
    mock_build.assert_called_once()
    _, kwargs = mock_build.call_args
    self.assertEqual(kwargs["serviceName"], service._DEFAULT_SERVICE_NAME)
    self.assertEqual(kwargs["version"], service._DEFAULT_VERSION)
    self.assertEqual(
        kwargs["discoveryServiceUrl"], service._DEFAULT_DISCOVERY_SERVICE_URL
    )
    self.assertEqual(kwargs["developerKey"], "test_key")
    self.assertIsInstance(kwargs["http"], service._QoSHttp)
    self.assertEqual(kwargs["http"].timeout, 10)
    self.assertEqual(service._QoSHTTPSConnection.dscp, 32)

  @mock.patch("googleapiclient.discovery.build")
  def test_get_service_default_without_dscp(self, mock_build):
    result = service.get_service("test_key")
    self.assertEqual(result, mock_build.return_value)
    mock_build.assert_called_once()
    _, kwargs = mock_build.call_args
    self.assertEqual(kwargs["developerKey"], "test_key")
    self.assertNotIsInstance(kwargs["http"], service._QoSHttp)
    self.assertIsInstance(kwargs["http"], httplib2.Http)
    self.assertEqual(kwargs["http"].timeout, service._DEFAULT_TIMEOUT)


if __name__ == "__main__":
  absltest.main()
