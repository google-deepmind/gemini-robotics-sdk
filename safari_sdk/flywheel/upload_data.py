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

"""Upload data library."""

import datetime
import io
import json
import os
import time

import mcap.exceptions as mcap_exceptions
import mcap.reader as mcap_reader
import pytz
import requests

from safari_sdk import config

_API_KEY_SAFARI = config.define_api_key_safari_config()

_SESSION_SIZE_LIMIT_BYTES = 1 * 1024 * 1024
_DEFAULT_CONNECT_TIMEOUT = 30
_DEFAULT_READ_TIMEOUT = 300


def _check_session_size(file_content_bytes):
  """Raises ValueError if any /session message is too big."""
  try:
    reader = mcap_reader.make_reader(io.BytesIO(file_content_bytes))
  except mcap_exceptions.McapError as e:
    raise ValueError(f'File is not a valid MCAP: {e}') from e
  for _, _, message in reader.iter_messages(topics=['/session']):
    size = len(message.data)
    if size > _SESSION_SIZE_LIMIT_BYTES:
      raise ValueError(
          f'/session message is {size:,} bytes'
          f' ({size / 1024 / 1024:.1f} MiB), which exceeds the'
          f' {_SESSION_SIZE_LIMIT_BYTES // 1024 // 1024} MiB limit.'
          ' This is likely caused by inefficient per-pixel image bounds in'
          ' a gym.Box observation space. Use low=-np.inf, high=np.inf for'
          ' image observations, then re-record, or reach out to your TTP'
          ' contact for assistance.'
      )


def _upload_file(
    *,
    api_endpoint,
    agent_id,
    filename,
    file_content_bytes,
    api_key,
    now,
    timeout=(_DEFAULT_CONNECT_TIMEOUT, _DEFAULT_READ_TIMEOUT),
):
  """Calls the data ingestion service to upload the file."""

  def to_multi_part(metadata, body, ct):
    """Returns a multi-part request for the metadata and body."""
    boundary_ = b'BOUNDARY'
    data_ct = b'Content-Type: application/octet-stream'
    payload = b''.join([
        b'--',
        boundary_,
        b'\r\n',
        data_ct,
        b'\r\n\r\n',
        metadata,
        b'\r\n--',
        boundary_,
        b'\r\n',
        data_ct,
        b'\r\n\r\n',
        body,
        b'\r\n--',
        boundary_,
        b'--\r\n',
    ])
    headers = {
        'X-Goog-Upload-Protocol': 'multipart',
        'X-Goog-Upload-Header-Content-Type': ct.decode('utf-8'),
        'Content-Type': (
            'multipart/related; boundary=%s' % boundary_.decode('utf-8')
        ),
    }
    return headers, payload

  request_dict = {
      'date': {'year': now.year, 'month': now.month, 'day': now.day},
      'agentId': agent_id,
      'filename': filename,
  }
  headers, body = to_multi_part(
      json.dumps(request_dict).encode(), file_content_bytes, b'text/plain'
  )
  try:
    r = requests.post(
        api_endpoint,
        params={'key': api_key},
        headers=headers,
        data=body,
        timeout=timeout,
    )
    return (r.status_code, r.reason)
  except requests.exceptions.Timeout:
    return (408, 'Request Timeout')
  except requests.exceptions.ConnectionError:
    return (503, 'Service Unavailable / Connection Failed')
  except requests.exceptions.RequestException as e:
    return (500, f'HTTP Request Failed: {e}')


def upload_data_directory(
    api_endpoint,
    data_directory,
    robot_id,
    timeout=(_DEFAULT_CONNECT_TIMEOUT, _DEFAULT_READ_TIMEOUT),
):
  """Upload data directory."""

  api_key = _API_KEY_SAFARI.get_optional_value()
  if not api_key:
    raise ValueError('No API key found.')

  uploaded_count = 0
  failed_count = 0
  already_uploaded_count = 0

  for root, dirs, files in os.walk(data_directory):
    del dirs
    for file in files:
      if file.endswith('.mcap'):
        file_path = os.path.join(root, file)

        with open(file_path, 'rb') as f:
          file_content_bytes = f.read()
        file_size_mb = len(file_content_bytes) / (1024 * 1024)

        try:
          _check_session_size(file_content_bytes)
        except ValueError as e:
          failed_count += 1
          print(f'Failed to upload {file} ({file_size_mb:.2f} MB): {e}')
          continue

        t_start = time.time()
        status_code, reason = _upload_file(
            api_endpoint=api_endpoint,
            agent_id=robot_id,
            filename=file,
            file_content_bytes=file_content_bytes,
            api_key=api_key,
            now=datetime.datetime.now(pytz.timezone('America/Los_Angeles')),
            timeout=timeout,
        )
        t_end = time.time()

        if status_code == 200:
          uploaded_count += 1
          uploaded_file_path = file_path + '.uploaded'
          os.rename(file_path, uploaded_file_path)

          upload_speed_mb_s = file_size_mb / (t_end - t_start)
          print(
              f'Uploaded {file} ({file_size_mb:.2f} MB) and renamed to'
              f' {uploaded_file_path} in {t_end - t_start:.2f}s'
              f' ({upload_speed_mb_s:.2f} MB/s)'
          )
        else:
          failed_count += 1
          print(f'Failed to upload {file} ({file_size_mb:.2f} MB): {reason}')
      elif file.endswith('.mcap.uploaded'):
        already_uploaded_count += 1

  if not uploaded_count and not failed_count:
    if already_uploaded_count:
      print(
          f'No new .mcap files found in {data_directory}. '
          f'{already_uploaded_count} file(s) were already uploaded.'
      )
    else:
      print(f'No .mcap files found in {data_directory}.')
  return uploaded_count, failed_count, already_uploaded_count


def upload_single_file(
    api_endpoint,
    file_path,
    robot_id,
    timeout=(_DEFAULT_CONNECT_TIMEOUT, _DEFAULT_READ_TIMEOUT),
):
  """Upload a single file."""
  api_key = _API_KEY_SAFARI.get_optional_value()
  if not api_key:
    raise ValueError('No API key found.')

  if not file_path.endswith('.mcap'):
    raise ValueError('File must be an MCAP file.')

  if not os.path.exists(file_path):
    raise FileNotFoundError(f'File not found: {file_path}')

  with open(file_path, 'rb') as f:
    file_content_bytes = f.read()
  file_size_mb = len(file_content_bytes) / (1024 * 1024)

  _check_session_size(file_content_bytes)

  t_start = time.time()
  status_code, reason = _upload_file(
      api_endpoint=api_endpoint,
      agent_id=robot_id,
      filename=os.path.basename(file_path),
      file_content_bytes=file_content_bytes,
      api_key=api_key,
      now=datetime.datetime.now(pytz.timezone('America/Los_Angeles')),
      timeout=timeout,
  )
  t_end = time.time()

  if status_code == 200:
    uploaded_file_path = file_path + '.uploaded'
    os.rename(file_path, uploaded_file_path)
    upload_speed_mb_s = file_size_mb / (t_end - t_start)
    print(
        f'Uploaded {os.path.basename(file_path)} ({file_size_mb:.2f} MB) and'
        f' renamed to {uploaded_file_path} in {t_end - t_start:.2f}s'
        f' ({upload_speed_mb_s:.2f} MB/s)'
    )
    return True, f'Uploaded successfully in {t_end - t_start:.2f}s'
  else:
    print(
        f'Failed to upload {os.path.basename(file_path)}'
        f' ({file_size_mb:.2f} MB): {reason}'
    )
    return False, reason
