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

"""Builds the discovery service for the Robotics Developer (Safari) API.

Example:

  from safari_sdk import config
  from safari_sdk import service

  _API_KEY_SAFARI = config.define_api_key_safari_config()

  def main(argv):
    safari_service = service.get_service(_API_KEY_SAFARI.get_required_value())
"""

from collections.abc import MutableMapping
import socket
from typing import Any

from absl import logging
from googleapiclient import discovery
import httplib2


# Default service name, version, and discovery service URL for connection API.
_DEFAULT_SERVICE_NAME = "roboticsdeveloper"
_DEFAULT_VERSION = "v1"
_DEFAULT_DISCOVERY_SERVICE_URL = (
    "https://roboticsdeveloper.googleapis.com/$discovery/rest?version=v1"
)
_DEFAULT_TIMEOUT = 30  # 30 seconds


def _apply_dscp_marking(sock: socket.socket | None, dscp: int) -> None:
  """Applies DSCP / QoS marking to a socket."""
  if sock is None or dscp < 0:
    return
  val = dscp << 2
  applied = False
  # Try setting IPv6 Traffic Class
  if hasattr(socket, "IPV6_TCLASS"):
    try:
      sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_TCLASS, val)
      applied = True
    except OSError:
      pass
  # Try setting IPv4 Type of Service
  if hasattr(socket, "IP_TOS"):
    try:
      sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, val)
      applied = True
    except OSError:
      pass
  if applied:
    logging.info(
        "Applied DSCP %d (TOS 0x%02x) QoS marking to socket.", dscp, val
    )
  else:
    logging.warning("Failed to apply DSCP %d QoS marking to socket.", dscp)


class _QoSHTTPSConnection(httplib2.HTTPSConnectionWithTimeout):
  """HTTPS connection with QoS/DSCP socket marking."""

  # Set by `_QoSHttp`. httplib2 constructs the connection itself with a fixed
  # signature, so the value cannot be passed to `__init__`.
  dscp: int = 0

  def connect(self) -> None:
    """See base class."""
    super().connect()
    if self.sock is not None:
      _apply_dscp_marking(self.sock, self.dscp)


class _QoSHttp(httplib2.Http):
  """An Http client that applies QoS (DSCP) marking to outgoing sockets."""

  def __init__(
      self,
      *args,
      dscp: int | None = None,
      **kwargs,
  ):
    """Initializes the instance.

    Args:
      *args: Positional arguments forwarded to `httplib2.Http`.
      dscp: Optional DSCP marking value to apply to outgoing HTTPS sockets. If
        None, no DSCP socket marking is applied.
      **kwargs: Keyword arguments forwarded to `httplib2.Http`.
    """
    super().__init__(*args, **kwargs)
    self._dscp = dscp
    if dscp is not None:
      _QoSHTTPSConnection.dscp = dscp

  def request(
      self,
      uri: str,
      method: str = "GET",
      body: str | bytes | None = None,
      headers: MutableMapping[str, str] | None = None,
      redirections: int = httplib2.DEFAULT_MAX_REDIRECTS,
      connection_type: type[Any] | None = None,
  ) -> tuple[httplib2.Response, bytes]:
    """See base class."""
    if (
        self._dscp is not None
        and connection_type is None
        and not uri.startswith("http://")
    ):
      connection_type = _QoSHTTPSConnection
    return super().request(
        uri,
        method=method,
        body=body,
        headers=headers,
        redirections=redirections,
        connection_type=connection_type,
    )


def get_service(
    api_key: str,
    timeout: int = _DEFAULT_TIMEOUT,
    dscp: int | None = None,
) -> discovery.Resource:
  """Builds the discovery service for the Robotics Developer API.

  Args:
    api_key: The Safari API key (see define_api_key_safari_config in config.py).
    timeout: Optional. The timeout in seconds for the HTTP request.
    dscp: Optional. Differentiated Services Code Point (DSCP) value (0-63) to
      apply QoS marking to outgoing sockets. If None, standard Best Effort
      traffic is used.

  Returns:
    The service as a discovery.Resource object.
  """
  if dscp is not None:
    logging.info("Configuring Robotics Developer API client with DSCP %d", dscp)
    http = _QoSHttp(timeout=timeout, dscp=dscp)
  else:
    http = httplib2.Http(timeout=timeout)
  return discovery.build(
      serviceName=_DEFAULT_SERVICE_NAME,
      version=_DEFAULT_VERSION,
      discoveryServiceUrl=_DEFAULT_DISCOVERY_SERVICE_URL,
      developerKey=api_key,
      http=http,
  )
