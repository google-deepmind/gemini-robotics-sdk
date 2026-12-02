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

"""Unit tests for interface.py."""

from unittest import mock

from absl import flags
from absl.testing import absltest

from safari_sdk.orchestrator.client import interface

FLAGS = flags.FLAGS
FLAGS.mark_as_parsed()


class InterfaceTest(absltest.TestCase):

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          latest_robot_release_configs=[
              interface.robot_job_work_unit.work_unit.KvMsg(
                  key="test_key",
                  type=interface.robot_job_work_unit.work_unit.KvMsgValueType.KV_MSG_VALUE_TYPE_STRING,
                  value=interface.robot_job_work_unit.work_unit.KvMsgValue(
                      stringValue="test_value"
                  ),
              )
          ],
          permitted_job_type_codes=["collection", "evaluation"],
      ),
  )
  def test_connect_robot_id_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)
      self.assertEqual(response.robot_id, "test_robot_id")
      self.assertLen(response.latest_robot_release_configs, 1)
      self.assertEqual(
          response.latest_robot_release_configs[0].key, "test_key"  # pyrefly: ignore[unsupported-operation]
      )
      self.assertEqual(
          response.permitted_job_type_codes, ["collection", "evaluation"]
      )

  def test_create_kv_msg_string(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id", job_type=interface.JOB_TYPE.ALL
    )
    kv_msg = interface_lib.create_kv_msg(
        key="test_key",
        kv_type=interface.KV_MSG_TYPE.KV_MSG_VALUE_TYPE_STRING,
        value="test_value",
    )
    self.assertEqual(kv_msg.key, "test_key")
    self.assertEqual(
        kv_msg.type, interface.KV_MSG_TYPE.KV_MSG_VALUE_TYPE_STRING
    )
    self.assertEqual(kv_msg.value.stringValue, "test_value")  # pyrefly: ignore[missing-attribute]

  def test_create_kv_msg_int_list(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id", job_type=interface.JOB_TYPE.ALL
    )
    kv_msg = interface_lib.create_kv_msg(
        key="test_key",
        kv_type=interface.KV_MSG_TYPE.KV_MSG_VALUE_TYPE_INT_LIST,
        value=[1, 2, 3],
    )
    self.assertEqual(kv_msg.key, "test_key")
    self.assertEqual(
        kv_msg.type, interface.KV_MSG_TYPE.KV_MSG_VALUE_TYPE_INT_LIST
    )
    self.assertEqual(kv_msg.value.intListValue, [1, 2, 3])  # pyrefly: ignore[missing-attribute]

  def test_create_kv_msg_unsupported_type(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id", job_type=interface.JOB_TYPE.ALL
    )
    with self.assertRaises(ValueError):
      interface_lib.create_kv_msg(
          key="test_key",
          kv_type=interface.KV_MSG_TYPE.KV_MSG_VALUE_TYPE_UNSPECIFIED,
          value="test_value",
      )

  def test_job_type_codes_only_valid(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type_codes=["test_code"],
    )
    self.assertEqual(interface_lib._job_type_codes, ["test_code"])
    self.assertIsNone(interface_lib._job_type)

  def test_job_type_only_valid(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.COLLECTION,
    )
    self.assertEqual(interface_lib._job_type, interface.JOB_TYPE.COLLECTION)
    self.assertIsNone(interface_lib._job_type_codes)

  def test_both_job_type_and_job_type_codes_valid(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.EVALUATION,
        job_type_codes=["test_code"],
    )
    self.assertEqual(interface_lib._job_type, interface.JOB_TYPE.EVALUATION)
    self.assertEqual(interface_lib._job_type_codes, ["test_code"])

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          latest_robot_release_configs=[],
      ),
  )
  def test_connect_hostname_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="",
        hostname="test_hostname",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)
      self.assertEqual(response.robot_id, "test_robot_id")
      self.assertEqual(response.latest_robot_release_configs, [])

  def test_connect_bad_connect(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.COLLECTION,
    )

    response = interface_lib.connect()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message,
        "No value found. Set the --api_key_safari or --api_key flag, or the"
        " $API_KEY_SAFARI environment variable, or a API_KEY_SAFARI or API_KEY"
        " file in a Safari SDK config directory.",
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=False,
          error_message="Mock validation error.",
      ),
  )
  def test_connect_bad_validation_robot_id(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.EVALUATION,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertFalse(response.success)
      self.assertEqual(
          response.error_message,
          "Failed to validate connection to orchestrator server with"
          " test_robot_id. Validation failed with error: Mock validation"
          " error.",
      )

    self.assertIsNone(interface_lib._connection)
    self.assertIsNone(interface_lib._robot_job_lib)
    self.assertIsNone(interface_lib._robot_job_work_unit_lib)
    self.assertIsNone(interface_lib._artifact_lib)

  def test_observer_mode_restrictions(self):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
        observer_mode=True,
    )
    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._current_robot_lib = mock.MagicMock(
        spec=interface.current_robot.OrchestratorCurrentRobotInfo
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.set_current_robot_operator_id(
        operator_id="test_operator_id"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_IN_OBSERVER_MODE
    )

    response = interface_lib.add_operator_event(
        operator_event_type=5,  # OPERATOR_EVENT_TYPE_BREAK_OTHER
        operator_id="test_operator_id",
        event_timestamp=123456789,
        resetter_id="test_resetter_id",
        event_note="test_event_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_IN_OBSERVER_MODE
    )

    response = interface_lib.add_robot_event(
        event_type="break_ergo",
        payload={"operator_id": "user123"},
        note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(response.error_message, interface._ERROR_IN_OBSERVER_MODE)

    response = interface_lib.request_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_IN_OBSERVER_MODE
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=False,
          error_message="Mock validation error.",
      ),
  )
  def test_connect_bad_validation_hostname(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="",
        hostname="test_hostname",
        job_type=interface.JOB_TYPE.EVALUATION,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertFalse(response.success)
      self.assertEqual(
          response.error_message,
          "Failed to validate connection to orchestrator server with"
          " test_hostname. Validation failed with error: Mock validation"
          " error.",
      )

    self.assertIsNone(interface_lib._connection)
    self.assertIsNone(interface_lib._robot_job_lib)
    self.assertIsNone(interface_lib._robot_job_work_unit_lib)
    self.assertIsNone(interface_lib._artifact_lib)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  def test_get_current_connection_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.EVALUATION,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.get_current_connection()
    self.assertTrue(response.success)
    self.assertIsInstance(
        response.server_connection, interface.service.discovery.Resource
    )
    self.assertEqual(response.robot_id, "test_robot_id")

  def test_get_current_connection_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None

    response = interface_lib.get_current_connection()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          operator_id="test_operator_id",
          is_operational=True,
      ),
  )
  def test_get_current_robot_info_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.get_current_robot_info()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertTrue(response.is_operational)
    self.assertEqual(response.operator_id, "test_operator_id")

  def test_get_current_robot_info_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._current_robot_lib = mock.MagicMock(
        spec=interface.current_robot.OrchestratorCurrentRobotInfo
    )

    response = interface_lib.get_current_robot_info()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._current_robot_lib = None

    response = interface_lib.get_current_robot_info()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.set_current_robot_operator_id",
      return_value=interface.current_robot._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          operator_id="test_operator_id",
          is_operational=True,
      ),
  )
  def test_set_current_robot_operator_id_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.set_current_robot_operator_id(
        operator_id="test_operator_id"
    )
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertTrue(response.is_operational)
    self.assertEqual(response.operator_id, "test_operator_id")

  def test_set_current_robot_operator_id_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._current_robot_lib = mock.MagicMock(
        spec=interface.current_robot.OrchestratorCurrentRobotInfo
    )

    response = interface_lib.set_current_robot_operator_id(
        operator_id="test_operator_id"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._current_robot_lib = None

    response = interface_lib.set_current_robot_operator_id(
        operator_id="test_operator_id"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.update_robot_hardware_config",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  def test_update_robot_hardware_config_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.update_robot_hardware_config(
        components=[
            interface.ROBOT_HARDWARE_COMPONENT(
                component_name="finger", serial_number="123"
            )
        ]
    )
    self.assertTrue(response.success)

  def test_update_robot_hardware_config_empty_components(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = mock.Mock()
    interface_lib._current_robot_lib = mock.Mock()

    response = interface_lib.update_robot_hardware_config(components=[])
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_EMPTY_COMPONENTS_LIST
    )

  def test_update_robot_hardware_config_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._current_robot_lib = mock.MagicMock(
        spec=interface.current_robot.OrchestratorCurrentRobotInfo
    )

    response = interface_lib.update_robot_hardware_config(
        components=[
            interface.ROBOT_HARDWARE_COMPONENT(
                component_name="finger", serial_number="123"
            )
        ]
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._current_robot_lib = None

    response = interface_lib.update_robot_hardware_config(
        components=[
            interface.ROBOT_HARDWARE_COMPONENT(
                component_name="finger", serial_number="123"
            )
        ]
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  def test_add_operator_event(self, *_):
    # Mock service.get_service
    self.enter_context(
        mock.patch.object(
            interface._API_KEY_SAFARI,
            "get_required_value",
            return_value="test_key",
        )
    )
    mock_get_service = self.enter_context(
        mock.patch.object(interface.service, "get_service", autospec=True)
    )
    mock_connection = mock.MagicMock()
    mock_get_service.return_value = mock_connection

    # Mock operator_event.OrchestratorOperatorEvent
    mock_operator_event_class = self.enter_context(
        mock.patch.object(
            interface.operator_event, "OrchestratorOperatorEvent", autospec=True
        )
    )
    mock_operator_event = mock_operator_event_class.return_value
    mock_operator_event.add_operator_event.return_value = interface._SUCCESS

    # Create OrchestratorInterface instance
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    # Connect
    interface_lib.connect()

    # Call add_operator_event
    response = interface_lib.add_operator_event(
        operator_event_type=5,  # OPERATOR_EVENT_TYPE_BREAK_OTHER
        operator_id="test_operator_id",
        event_timestamp=123456789,
        resetter_id="test_resetter_id",
        event_note="test_event_note",
    )

    # Assertions
    self.assertTrue(response.success)
    mock_operator_event.add_operator_event.assert_called_once_with(
        operator_event_type=5,  # OPERATOR_EVENT_TYPE_BREAK_OTHER
        operator_id="test_operator_id",
        event_timestamp=123456789,
        resetter_id="test_resetter_id",
        event_note="test_event_note",
    )

  def test_add_operator_event_no_connection(self):
    # Create OrchestratorInterface instance
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    # Call add_operator_event without connect
    response = interface_lib.add_operator_event(
        operator_event_type=5,  # OPERATOR_EVENT_TYPE_BREAK_OTHER
        operator_id="test_operator_id",
        event_timestamp=123456789,
        resetter_id="test_resetter_id",
        event_note="test_event_note",
    )

    # Assertions
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  def test_add_robot_event(self, *_):
    # Mock service.get_service
    self.enter_context(
        mock.patch.object(
            interface._API_KEY_SAFARI,
            "get_required_value",
            return_value="test_key",
        )
    )
    mock_get_service = self.enter_context(
        mock.patch.object(interface.service, "get_service", autospec=True)
    )
    mock_connection = mock.MagicMock()
    mock_get_service.return_value = mock_connection

    # Mock robot_event.OrchestratorRobotEvent
    mock_robot_event_class = self.enter_context(
        mock.patch.object(
            interface.robot_event, "OrchestratorRobotEvent", autospec=True
        )
    )
    mock_robot_event = mock_robot_event_class.return_value
    mock_robot_event.add_robot_event.return_value = interface._SUCCESS

    # Create OrchestratorInterface instance
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    # Connect
    interface_lib.connect()

    # Call add_robot_event
    response = interface_lib.add_robot_event(
        event_type="break_ergo",
        payload={"operator_id": "user123"},
        event_timestamp="2026-05-29T17:11:46Z",
    )

    # Assertions
    self.assertTrue(response.success)
    mock_robot_event.add_robot_event.assert_called_once_with(
        event_type="break_ergo",
        payload={"operator_id": "user123"},
        event_timestamp="2026-05-29T17:11:46Z",
    )

  def test_add_robot_event_no_connection(self):
    # Create OrchestratorInterface instance
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    # Call add_robot_event without connect
    response = interface_lib.add_robot_event(
        event_type="break_ergo",
        payload={"operator_id": "user123"},
        event_timestamp="2026-05-29T17:11:46Z",
    )

    # Assertions
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          robot_job_priority="test_priority",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.request_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_request_robot_job_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.request_robot_job_work_unit()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.launch_command, "test_launch_command")
    self.assertEqual(response.robot_job_priority, "test_priority")
    assert interface_lib._robot_job_work_unit_lib is not None
    self.assertEqual(
        interface_lib._robot_job_work_unit_lib._priority, "test_priority"
    )
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_request_robot_job_work_unit_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.request_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.request_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.request_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=False, error_message="Error from request robot job."
      ),
  )
  def test_request_robot_job_work_unit_bad_request_robot_job(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.request_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(response.error_message, "Error from request robot job.")

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          no_more_robot_job=True,
          error_message="No more robot job.",
      ),
  )
  def test_request_robot_job_work_unit_no_more_robot_job(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.request_robot_job_work_unit()
    self.assertTrue(response.success)
    self.assertTrue(response.no_more_robot_job)
    self.assertEqual(response.error_message, "No more robot job.")

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          robot_job_priority="test_priority",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_get_current_robot_job_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.get_current_robot_job_work_unit()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.launch_command, "test_launch_command")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_get_current_robot_job_work_unit_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.get_current_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.get_current_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.get_current_robot_job_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      sceneObjects=[
                          interface.robot_job_work_unit.work_unit.SceneObject(
                              objectId="test_object_id",
                              overlayTextLabels=interface.robot_job_work_unit.work_unit.OverlayTextLabel(
                                  labels=[
                                      interface.robot_job_work_unit.work_unit.OverlayText(
                                          text="test_overlay_text_label",
                                      )
                                  ],
                              ),
                              evaluationLocation=interface.robot_job_work_unit.work_unit.FixedLocation(
                                  overlayIcon=interface.robot_job_work_unit.work_unit.OverlayObjectIcon.OVERLAY_OBJECT_ICON_CIRCLE,
                                  layerOrder=1,
                                  rgbHexColorValue="FF0000",
                                  location=interface.robot_job_work_unit.work_unit.PixelVector(
                                      coordinate=interface.robot_job_work_unit.work_unit.PixelLocation(
                                          x=10,
                                          y=10,
                                      )
                                  ),
                              ),
                              sceneReferenceImageArtifactId="test_artifact_id",
                          ),
                      ],
                      referenceImages=[
                          interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                              artifactId="test_artifact_id",
                              sourceTopic="test_source_topic",
                              rawImageWidth=100,
                              rawImageHeight=100,
                              renderedCanvasWidth=100,
                              renderedCanvasHeight=100,
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_is_visual_overlay_in_current_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertTrue(response.success)
    self.assertTrue(response.is_visual_overlay_found)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      referenceImages=[
                          interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                              artifactId="test_artifact_id",
                              sourceTopic="test_source_topic",
                              rawImageWidth=100,
                              rawImageHeight=100,
                              renderedCanvasWidth=100,
                              renderedCanvasHeight=100,
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_is_visual_overlay_in_current_work_unit_good_with_no_scene_objects(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertTrue(response.success)
    self.assertTrue(response.is_visual_overlay_found)

  def test_is_visual_overlay_in_current_work_unit_bad_active_connection(
      self
  ):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_is_visual_overlay_in_current_work_unit_with_no_context(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertTrue(response.success)
    self.assertFalse(response.is_visual_overlay_found)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
              ),
          ),
      ),
  )
  def test_is_visual_overlay_in_current_work_unit_with_no_scene_preset_details(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertTrue(response.success)
    self.assertFalse(response.is_visual_overlay_found)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      sceneObjects=[
                          interface.robot_job_work_unit.work_unit.SceneObject(
                              objectId="test_object_id",
                              overlayTextLabels=interface.robot_job_work_unit.work_unit.OverlayTextLabel(
                                  labels=[
                                      interface.robot_job_work_unit.work_unit.OverlayText(
                                          text="test_overlay_text_label",
                                      )
                                  ],
                              ),
                              evaluationLocation=interface.robot_job_work_unit.work_unit.FixedLocation(
                                  overlayIcon=interface.robot_job_work_unit.work_unit.OverlayObjectIcon.OVERLAY_OBJECT_ICON_CIRCLE,
                                  layerOrder=1,
                                  rgbHexColorValue="FF0000",
                                  location=interface.robot_job_work_unit.work_unit.PixelVector(
                                      coordinate=interface.robot_job_work_unit.work_unit.PixelLocation(
                                          x=10,
                                          y=10,
                                      )
                                  ),
                              ),
                              sceneReferenceImageArtifactId="test_artifact_id",
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_is_visual_overlay_in_current_work_unit_with_no_reference_images(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.is_visual_overlay_in_current_work_unit()
    self.assertTrue(response.success)
    self.assertFalse(response.is_visual_overlay_found)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      sceneObjects=[
                          interface.robot_job_work_unit.work_unit.SceneObject(
                              objectId="test_object_id",
                              overlayTextLabels=interface.robot_job_work_unit.work_unit.OverlayTextLabel(
                                  labels=[
                                      interface.robot_job_work_unit.work_unit.OverlayText(
                                          text="test_overlay_text_label",
                                      )
                                  ],
                              ),
                              evaluationLocation=interface.robot_job_work_unit.work_unit.FixedLocation(
                                  overlayIcon=interface.robot_job_work_unit.work_unit.OverlayObjectIcon.OVERLAY_OBJECT_ICON_CIRCLE,
                                  layerOrder=1,
                                  rgbHexColorValue="FF0000",
                                  location=interface.robot_job_work_unit.work_unit.PixelVector(
                                      coordinate=interface.robot_job_work_unit.work_unit.PixelLocation(
                                          x=10,
                                          y=10,
                                      )
                                  ),
                              ),
                              sceneReferenceImageArtifactId="test_artifact_id",
                          ),
                      ],
                      referenceImages=[
                          interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                              artifactId="test_artifact_id",
                              sourceTopic="test_source_topic",
                              rawImageWidth=100,
                              rawImageHeight=100,
                              renderedCanvasWidth=100,
                              renderedCanvasHeight=100,
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_create_visual_overlays_for_current_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_source_topic", interface_lib._visual_overlay)
    self.assertIsInstance(
        interface_lib._visual_overlay["test_source_topic"],
        interface.visual_overlay.OrchestratorRenderer,
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      referenceImages=[
                          interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                              artifactId="test_artifact_id",
                              sourceTopic="test_source_topic",
                              rawImageWidth=100,
                              rawImageHeight=100,
                              renderedCanvasWidth=100,
                              renderedCanvasHeight=100,
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_create_visual_overlays_for_current_work_unit_good_with_no_scene_objects(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_source_topic", interface_lib._visual_overlay)
    self.assertIsInstance(
        interface_lib._visual_overlay["test_source_topic"],
        interface.visual_overlay.OrchestratorRenderer,
    )

  def test_create_visual_overlays_for_current_work_unit_bad_active_connection(
      self
  ):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_create_visual_overlays_for_current_work_unit_with_no_context(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_WORK_UNIT_CONTEXT
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
              ),
          ),
      ),
  )
  def test_create_visual_overlays_for_current_work_unit_with_no_scene_preset_details(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_SCENE_PRESET_DETAILS
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.get_current_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          launch_command="test_launch_command",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
              context=interface.robot_job_work_unit.work_unit.WorkUnitContext(
                  scenePresetId="test_scene_preset_id",
                  sceneEpisodeIndex=1,
                  scenePresetDetails=interface.robot_job_work_unit.work_unit.ScenePresetDetails(
                      sceneObjects=[
                          interface.robot_job_work_unit.work_unit.SceneObject(
                              objectId="test_object_id",
                              overlayTextLabels=interface.robot_job_work_unit.work_unit.OverlayTextLabel(
                                  labels=[
                                      interface.robot_job_work_unit.work_unit.OverlayText(
                                          text="test_overlay_text_label",
                                      )
                                  ],
                              ),
                              evaluationLocation=interface.robot_job_work_unit.work_unit.FixedLocation(
                                  overlayIcon=interface.robot_job_work_unit.work_unit.OverlayObjectIcon.OVERLAY_OBJECT_ICON_CIRCLE,
                                  layerOrder=1,
                                  rgbHexColorValue="FF0000",
                                  location=interface.robot_job_work_unit.work_unit.PixelVector(
                                      coordinate=interface.robot_job_work_unit.work_unit.PixelLocation(
                                          x=10,
                                          y=10,
                                      )
                                  ),
                              ),
                              sceneReferenceImageArtifactId="test_artifact_id",
                          ),
                      ],
                  ),
              ),
          ),
      ),
  )
  def test_create_visual_overlays_for_current_work_unit_with_no_reference_images(
      self, *_
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.create_visual_overlays_for_current_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_REFERENCE_IMAGES
    )

  def test_list_visual_overlay_renderer_keys_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
        "test_renderer_key_3": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_3",
                    sourceTopic="test_renderer_key_3",
                    rawImageWidth=30,
                    rawImageHeight=30,
                    renderedCanvasWidth=30,
                    renderedCanvasHeight=30,
                )
            )
        ),
        "test_renderer_key_4": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_4",
                    sourceTopic="test_renderer_key_4",
                    rawImageWidth=40,
                    rawImageHeight=40,
                    renderedCanvasWidth=40,
                    renderedCanvasHeight=40,
                )
            )
        ),
    }

    response = interface_lib.list_visual_overlay_renderer_keys()
    self.assertTrue(response.success)
    self.assertLen(response.visual_overlay_renderer_keys, 4)
    self.assertSameElements(
        response.visual_overlay_renderer_keys,
        [
            "test_renderer_key_1",
            "test_renderer_key_2",
            "test_renderer_key_3",
            "test_renderer_key_4",
        ],
    )

  def test_list_visual_overlay_renderer_keys_no_visual_overlay_found(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    response = interface_lib.list_visual_overlay_renderer_keys()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  def test_get_visual_overlay_image_as_pil_image_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_pil_image(
        renderer_key="test_renderer_key_1"
    )
    self.assertTrue(response.success)
    image = response.visual_overlay_image
    self.assertIsNotNone(image)
    self.assertIsInstance(image, interface.visual_overlay.Image.Image)
    self.assertEqual(image.width, 10)
    self.assertEqual(image.height, 10)

    response = interface_lib.get_visual_overlay_image_as_pil_image(
        renderer_key="test_renderer_key_2"
    )
    self.assertTrue(response.success)
    image = response.visual_overlay_image
    self.assertIsNotNone(image)
    self.assertIsInstance(image, interface.visual_overlay.Image.Image)
    self.assertEqual(image.width, 20)
    self.assertEqual(image.height, 20)

  def test_get_visual_overlay_image_as_pil_image_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_pil_image(
        renderer_key="test_renderer_key_2"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  def test_get_visual_overlay_image_as_np_array_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_np_array(
        renderer_key="test_renderer_key_1"
    )
    self.assertTrue(response.success)
    image = response.visual_overlay_image
    self.assertIsNotNone(image)
    self.assertIsInstance(image, interface.visual_overlay.np.ndarray)
    self.assertEqual(image.shape, (10, 10, 3))

    response = interface_lib.get_visual_overlay_image_as_np_array(
        renderer_key="test_renderer_key_2"
    )
    self.assertTrue(response.success)
    image = response.visual_overlay_image
    self.assertIsNotNone(image)
    self.assertIsInstance(image, interface.visual_overlay.np.ndarray)
    self.assertEqual(image.shape, (20, 20, 3))

  def test_get_visual_overlay_image_as_np_array_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_np_array(
        renderer_key="test_renderer_key_2"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  def test_get_visual_overlay_image_as_bytes_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_bytes(
        renderer_key="test_renderer_key_1"
    )
    self.assertTrue(response.success)
    image = response.visual_overlay_image
    self.assertIsNotNone(image)
    self.assertIsInstance(image, bytes)

    response = interface_lib.get_visual_overlay_image_as_bytes(
        renderer_key="test_renderer_key_2",
        img_format=interface.visual_overlay.ImageFormat.PNG,
    )
    self.assertTrue(response.success)
    image_png = response.visual_overlay_image
    self.assertIsNotNone(image_png)
    self.assertIsInstance(image_png, bytes)

    response = interface_lib.get_visual_overlay_image_as_bytes(
        renderer_key="test_renderer_key_2",
        img_format=interface.visual_overlay.ImageFormat.JPEG,
    )
    self.assertTrue(response.success)
    image_jpeg = response.visual_overlay_image
    self.assertIsNotNone(image_jpeg)
    self.assertIsInstance(image_jpeg, bytes)

    self.assertNotEqual(image_png, image_jpeg)

  def test_get_visual_overlay_image_as_bytes_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
    }

    response = interface_lib.get_visual_overlay_image_as_bytes(
        renderer_key="test_renderer_key_2"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  def test_reset_visual_overlay_renderer_good_individual(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
    }

    renderer_1: interface.visual_overlay.OrchestratorRenderer = (
        interface_lib._visual_overlay["test_renderer_key_1"]
    )
    renderer_1_init_image_np = renderer_1._overlay_image_np.copy()
    renderer_1._overlay_image = interface.visual_overlay.Image.new(
        mode="RGB", size=(10, 10), color="black",
    )
    renderer_1._overlay_image_np = interface.visual_overlay.np.array(
        renderer_1._overlay_image
    )
    renderer_1._workunit_objects = [
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
    ]
    renderer_1._overlay_objects = [
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    ]

    renderer_2 = interface_lib._visual_overlay["test_renderer_key_2"]
    renderer_2_init_image_np = renderer_2._overlay_image_np.copy()
    renderer_2._overlay_image = interface.visual_overlay.Image.new(
        mode="RGB", size=(20, 20), color="black",
    )
    renderer_2._overlay_image_np = interface.visual_overlay.np.array(
        renderer_2._overlay_image
    )
    renderer_2._workunit_objects = [
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
    ]
    renderer_2._overlay_objects = [
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    ]

    response = interface_lib.reset_visual_overlay_renderer(
        renderer_key="test_renderer_key_1"
    )
    self.assertTrue(response.success)
    self.assertEqual(
        renderer_1._overlay_image_np.shape, renderer_1_init_image_np.shape
    )
    self.assertTrue(
        interface.visual_overlay.np.array_equal(
            renderer_1._overlay_image_np, renderer_1_init_image_np
        )
    )
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertEmpty(renderer_1._overlay_objects)

    self.assertEqual(
        renderer_2._overlay_image_np.shape, renderer_2_init_image_np.shape
    )
    self.assertFalse(
        interface.visual_overlay.np.array_equal(
            renderer_2._overlay_image_np, renderer_2_init_image_np
        )
    )
    self.assertLen(renderer_2._workunit_objects, 1)
    self.assertLen(renderer_2._overlay_objects, 1)

  def test_reset_visual_overlay_renderer_good_all(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
        "test_renderer_key_2": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_2",
                    sourceTopic="test_renderer_key_2",
                    rawImageWidth=20,
                    rawImageHeight=20,
                    renderedCanvasWidth=20,
                    renderedCanvasHeight=20,
                )
            )
        ),
    }

    renderer_1: interface.visual_overlay.OrchestratorRenderer = (
        interface_lib._visual_overlay["test_renderer_key_1"]
    )
    renderer_1_init_image_np = renderer_1._overlay_image_np.copy()
    renderer_1._overlay_image = interface.visual_overlay.Image.new(
        mode="RGB", size=(10, 10), color="black",
    )
    renderer_1._overlay_image_np = interface.visual_overlay.np.array(
        renderer_1._overlay_image
    )
    renderer_1._workunit_objects = [
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
    ]
    renderer_1._overlay_objects = [
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    ]

    renderer_2 = interface_lib._visual_overlay["test_renderer_key_2"]
    renderer_2_init_image_np = renderer_2._overlay_image_np.copy()
    renderer_2._overlay_image = interface.visual_overlay.Image.new(
        mode="RGB", size=(20, 20), color="black",
    )
    renderer_2._overlay_image_np = interface.visual_overlay.np.array(
        renderer_2._overlay_image
    )
    renderer_2._workunit_objects = [
        mock.Mock(spec=interface.robot_job_work_unit.work_unit.SceneObject),
    ]
    renderer_2._overlay_objects = [
        mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    ]

    response = interface_lib.reset_visual_overlay_renderer(
        renderer_key="", reset_all_renderers=True,
    )
    self.assertTrue(response.success)
    self.assertEqual(
        renderer_1._overlay_image_np.shape, renderer_1_init_image_np.shape
    )
    self.assertTrue(
        interface.visual_overlay.np.array_equal(
            renderer_1._overlay_image_np, renderer_1_init_image_np
        )
    )
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertEmpty(renderer_1._overlay_objects)

    self.assertEqual(
        renderer_2._overlay_image_np.shape, renderer_2_init_image_np.shape
    )
    self.assertTrue(
        interface.visual_overlay.np.array_equal(
            renderer_2._overlay_image_np, renderer_2_init_image_np
        )
    )
    self.assertEmpty(renderer_2._workunit_objects)
    self.assertEmpty(renderer_2._overlay_objects)

  def test_reset_visual_overlay_renderer_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._visual_overlay = {
        "test_renderer_key_1": interface.visual_overlay.OrchestratorRenderer(
            scene_reference_image_data=(
                interface.robot_job_work_unit.work_unit.SceneReferenceImage(
                    artifactId="test_artifact_id_1",
                    sourceTopic="test_renderer_key_1",
                    rawImageWidth=10,
                    rawImageHeight=10,
                    renderedCanvasWidth=10,
                    renderedCanvasHeight=10,
                )
            )
        ),
    }
    response = interface_lib.reset_visual_overlay_renderer(
        renderer_key="test_renderer_key_2"
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  def test_create_single_visual_overlay_renderer_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=10,
        image_pixel_height=10,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)
    renderer_1 = interface_lib._visual_overlay["test_renderer_key_1"]
    self.assertEqual(renderer_1._overlay_image_np.shape, (10, 10, 3))

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_2",
        image_pixel_width=20,
        image_pixel_height=20,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 2)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)
    renderer_1 = interface_lib._visual_overlay["test_renderer_key_1"]
    self.assertEqual(renderer_1._overlay_image_np.shape, (10, 10, 3))
    self.assertIn("test_renderer_key_2", interface_lib._visual_overlay)
    renderer_2 = interface_lib._visual_overlay["test_renderer_key_2"]
    self.assertEqual(renderer_2._overlay_image_np.shape, (20, 20, 3))

  def test_create_single_visual_overlay_renderer_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=10,
        image_pixel_height=10,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=40,
        image_pixel_height=40,
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_RENDERER_ALREADY_EXISTS
    )
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)

  def test_add_single_overlay_object_to_visual_overlay_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=10,
        image_pixel_height=10,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)
    renderer_1 = interface_lib._visual_overlay["test_renderer_key_1"]
    self.assertEqual(renderer_1._overlay_image_np.shape, (10, 10, 3))
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertEmpty(renderer_1._overlay_objects)

    response = interface_lib.add_single_overlay_object_to_visual_overlay(
        renderer_key="test_renderer_key_1",
        overlay_object=mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    )
    self.assertTrue(response.success)
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertLen(renderer_1._overlay_objects, 1)

    response = interface_lib.add_single_overlay_object_to_visual_overlay(
        renderer_key="test_renderer_key_1",
        overlay_object=mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawContainer
        ),
    )
    self.assertTrue(response.success)
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertLen(renderer_1._overlay_objects, 2)

  def test_add_single_overlay_object_to_visual_overlay_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=10,
        image_pixel_height=10,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)

    response = interface_lib.add_single_overlay_object_to_visual_overlay(
        renderer_key="test_renderer_key_2",
        overlay_object=mock.Mock(
            spec=interface.visual_overlay.visual_overlay_icon.DrawCircleIcon
        ),
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )
    renderer_1 = interface_lib._visual_overlay["test_renderer_key_1"]
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertEmpty(renderer_1._overlay_objects)

  def test_render_visual_overlay_good(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=50,
        image_pixel_height=50,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)

    renderer_1 = interface_lib._visual_overlay["test_renderer_key_1"]
    init_image_np = renderer_1._overlay_image_np.copy()
    self.assertEqual(renderer_1._overlay_image_np.shape, (50, 50, 3))
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertEmpty(renderer_1._overlay_objects)

    response = interface_lib.add_single_overlay_object_to_visual_overlay(
        renderer_key="test_renderer_key_1",
        overlay_object=(
            interface.visual_overlay.visual_overlay_icon.DrawCircleIcon(
                object_id="test_object_id_1",
                overlay_text_label="test_overlay_text_label_1",
                rgb_hex_color_value="FF0000",
                layer_order=1,
                x=25,
                y=25,
            )
        ),
    )
    self.assertTrue(response.success)
    self.assertEmpty(renderer_1._workunit_objects)
    self.assertLen(renderer_1._overlay_objects, 1)

    response = interface_lib.render_visual_overlay(
        renderer_key="test_renderer_key_1"
    )
    self.assertTrue(response.success)
    self.assertFalse(
        interface.visual_overlay.np.array_equal(
            init_image_np, renderer_1._overlay_image_np
        )
    )

  def test_render_visual_overlay_bad_renderer_key(self):
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    self.assertEmpty(interface_lib._visual_overlay)

    response = interface_lib.create_single_visual_overlay_renderer(
        renderer_key="test_renderer_key_1",
        image_pixel_width=10,
        image_pixel_height=10,
    )
    self.assertTrue(response.success)
    self.assertLen(interface_lib._visual_overlay, 1)
    self.assertIn("test_renderer_key_1", interface_lib._visual_overlay)

    response = interface_lib.render_visual_overlay(
        renderer_key="test_renderer_key_2",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

    response = interface_lib.render_visual_overlay(
        renderer_key="test_renderer_key_2",
        new_image=mock.Mock(spec=interface.visual_overlay.Image.Image),
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_RENDERER_FOUND
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.start_work_unit_software_asset_prep",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_robot_job_work_unit_start_software_asset_prep_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.robot_job_work_unit_start_software_asset_prep()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_robot_job_work_unit_start_software_asset_prep_bad_active_connection(
      self,
  ):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_software_asset_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_software_asset_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.robot_job_work_unit_start_software_asset_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.start_work_unit_scene_prep",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_robot_job_work_unit_start_scene_prep_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.robot_job_work_unit_start_scene_prep()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_robot_job_work_unit_start_scene_prep_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_scene_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_scene_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.robot_job_work_unit_start_scene_prep()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.start_work_unit_execution",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_robot_job_work_unit_start_execution_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.robot_job_work_unit_start_execution()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_robot_job_work_unit_start_execution_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_execution()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_start_execution()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.robot_job_work_unit_start_execution()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.request_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.insert_session_info",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_robot_job_work_unit_insert_session_info_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.robot_job_work_unit_insert_session_info(
        session_log_type="test_session_log_type",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_note="test_note",
    )
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_robot_job_work_unit_insert_session_info_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_insert_session_info(
        session_log_type="test_session_log_type",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_insert_session_info(
        session_log_type="test_session_log_type",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.robot_job_work_unit_insert_session_info(
        session_log_type="test_session_log_type",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(
          success=True, robot_id="test_robot_id"
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.complete_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          robot_job_priority="test_priority",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_robot_job_work_unit_complete_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.robot_job_work_unit_complete_work_unit(
        outcome=interface.WORK_UNIT_OUTCOME.WORK_UNIT_OUTCOME_SUCCESS,
        success_score=0.5,
        success_score_definition="test_success_score_definition",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_log_type="test_session_log_type",
        response_to_questions=[
            interface.WORK_UNIT_QUESTION(
                question="test_question_1",
                whenToAsk=[
                    interface.QUESTION_CONDITION.QUESTION_CONDITION_ALWAYS,
                ],
                answerFormat=interface.QUESTION_ANSWER_TYPE.ANSWER_TYPE_SINGLE_CHOICE,
                allowedAnswers=[
                    "test_allowed_answer_1",
                    "test_allowed_answer_2",
                ],
                userAnswers=["test_user_answer_1"],
                wasDisplayed=True,
            ),
        ],
        note="test_note",
        session_note="test_session_note",
        request_retry_bypass=False,
        client_overrides=None,
    )
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.robot_job_priority, "test_priority")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_robot_job_work_unit_complete_work_unit_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_complete_work_unit(
        outcome=interface.WORK_UNIT_OUTCOME.WORK_UNIT_OUTCOME_SUCCESS,
        success_score=0.5,
        success_score_definition="test_success_score_definition",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_log_type="test_session_log_type",
        response_to_questions=None,
        note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.robot_job_work_unit_complete_work_unit(
        outcome=interface.WORK_UNIT_OUTCOME.WORK_UNIT_OUTCOME_SUCCESS,
        success_score=0.5,
        success_score_definition="test_success_score_definition",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_log_type="test_session_log_type",
        response_to_questions=None,
        note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_lib = mock.MagicMock(
        spec=interface.robot_job.OrchestratorRobotJob
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.robot_job_work_unit_complete_work_unit(
        outcome=interface.WORK_UNIT_OUTCOME.WORK_UNIT_OUTCOME_SUCCESS,
        success_score=0.5,
        success_score_definition="test_success_score_definition",
        session_start_time_ns=1764547200000000001,
        session_end_time_ns=1764547210000000002,
        session_log_type="test_session_log_type",
        response_to_questions=None,
        note="test_note",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.artifact.OrchestratorArtifact.get_artifact",
      return_value=interface.RESPONSE(
          success=True,
          artifact=interface.api_response.artifact_data.Artifact(
              uri="test_artifact_uri",
              artifactId="test_artifact_id",
              name="test_name",
              desc="test_description",
              artifactObjectType="ARTIFACT_OBJECT_TYPE_IMAGE",  # pyrefly: ignore[bad-argument-type]
              commitTime="2025-01-01T00:00:00Z",
              tags=["tag1", "tag2"],
              version="1",
              isZipped=False,
          ),
      ),
  )
  def test_load_artifact_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.get_artifact(artifact_id="test_artifact_id")
    self.assertTrue(response.success)
    self.assertEqual(response.artifact.uri, "test_artifact_uri")
    self.assertEqual(response.artifact.artifactId, "test_artifact_id")
    self.assertEqual(response.artifact.name, "test_name")
    self.assertEqual(response.artifact.desc, "test_description")
    self.assertEqual(
        response.artifact.artifactObjectType,
        "ARTIFACT_OBJECT_TYPE_IMAGE",
    )
    self.assertEqual(response.artifact.commitTime, "2025-01-01T00:00:00Z")
    self.assertEqual(response.artifact.tags, ["tag1", "tag2"])
    self.assertEqual(response.artifact.version, "1")
    self.assertFalse(response.artifact.isZipped)

  def test_load_artifact_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._artifact_lib = mock.MagicMock(
        spec=interface.artifact.OrchestratorArtifact
    )

    response = interface_lib.get_artifact(artifact_id="test_artifact_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._artifact_lib = None

    response = interface_lib.get_artifact(artifact_id="test_artifact_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.rui_workcell_state.OrchestratorRuiWorkcellState.load_rui_workcell_state",
      return_value=interface.rui_workcell_state._RESPONSE(
          success=True, workcell_state="RUI_WORKCELL_STATE_AVAILABLE"
      ),
  )
  def test_rui_workcell_state_load_rui_workcell_state_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.load_rui_workcell_state(robot_id="test_robot_id")
    self.assertTrue(response.success)
    self.assertEqual(response.workcell_state, "RUI_WORKCELL_STATE_AVAILABLE")

  def test_rui_workcell_state_load_rui_workcell_state_bad_active_connection(
      self, *_
  ):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._rui_workcell_state_lib = mock.MagicMock(
        spec=interface.rui_workcell_state.OrchestratorRuiWorkcellState
    )

    response = interface_lib.load_rui_workcell_state(robot_id="test_robot_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._rui_workcell_state_lib = None

    response = interface_lib.load_rui_workcell_state(robot_id="test_robot_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.rui_workcell_state.OrchestratorRuiWorkcellState.set_rui_workcell_state",
      return_value=interface.rui_workcell_state._RESPONSE(
          success=True,
      ),
  )
  def test_rui_workcell_state_set_rui_workcell_state_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.set_rui_workcell_state(
        robot_id="test_robot_id",
        workcell_state_type=10,
    )
    self.assertTrue(response.success)

  def test_rui_workcell_state_set_rui_workcell_state_bad_active_connection(
      self, *_
  ):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._rui_workcell_state_lib = mock.MagicMock(
        spec=interface.rui_workcell_state.OrchestratorRuiWorkcellState
    )

    response = interface_lib.set_rui_workcell_state(
        robot_id="test_robot_id", workcell_state_type=10
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._rui_workcell_state_lib = None

    response = interface_lib.set_rui_workcell_state(
        robot_id="test_robot_id", workcell_state_type=10
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job_work_unit.OrchestratorRobotJobWorkUnit.observe_latest_work_unit",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
          work_unit_id="test_work_unit_id",
          work_unit=interface.robot_job_work_unit.work_unit.WorkUnit(
              robotJobId="test_robot_job_id",
              workUnitId="test_work_unit_id",
          ),
      ),
  )
  def test_observe_latest_work_unit_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
        observer_mode=True,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.observe_latest_work_unit()
    self.assertTrue(response.success)
    self.assertEqual(response.robot_id, "test_robot_id")
    self.assertEqual(response.robot_job_id, "test_robot_job_id")
    self.assertEqual(response.work_unit_id, "test_work_unit_id")
    self.assertIsInstance(
        response.work_unit, interface.robot_job_work_unit.work_unit.WorkUnit
    )

  def test_observe_latest_work_unit_bad_observer_mode(self):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
        observer_mode=False,
    )
    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.observe_latest_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_OBSERVER_MODE_ONLY
    )

  def test_observe_latest_work_unit_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
        observer_mode=True,
    )
    interface_lib._connection = None
    interface_lib._robot_job_work_unit_lib = mock.MagicMock(
        spec=interface.robot_job_work_unit.OrchestratorRobotJobWorkUnit
    )

    response = interface_lib.observe_latest_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._robot_job_work_unit_lib = None

    response = interface_lib.observe_latest_work_unit()
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  def test_disconnect(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    self.assertIsNotNone(interface_lib._connection)
    interface_lib.disconnect()
    self.assertIsNone(interface_lib._connection)
    self.assertIsNone(interface_lib._robot_job_lib)
    self.assertIsNone(interface_lib._robot_job_work_unit_lib)

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.artifact.OrchestratorArtifact.get_artifact_uri",
      return_value=interface.RESPONSE(
          success=True,
          artifact_uri="test_artifact_uri",
      ),
  )
  def test_get_artifact_uri_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.get_artifact_uri(artifact_id="test_artifact_id")
    self.assertTrue(response.success)
    self.assertEqual(response.artifact_uri, "test_artifact_uri")

  def test_get_artifact_uri_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._artifact_lib = mock.MagicMock(
        spec=interface.artifact.OrchestratorArtifact
    )

    response = interface_lib.get_artifact_uri(artifact_id="test_artifact_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._artifact_lib = None

    response = interface_lib.get_artifact_uri(artifact_id="test_artifact_id")
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.get_current_robot_job",
      return_value=interface.robot_job_work_unit._RESPONSE(
          success=True,
          robot_id="test_robot_id",
          robot_job_id="test_robot_job_id",
      ),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.artifact.OrchestratorArtifact.upload_text_log_artifact",
      return_value=interface.RESPONSE(
          success=True,
          artifact_id="test_uploaded_artifact_id",
      ),
  )
  def test_upload_text_log_artifact_good(self, *_):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.upload_text_log_artifact(
        source_file_name="test_log.txt",
        text_file_bytes=b"test log content",
    )
    self.assertTrue(response.success)
    self.assertEqual(response.artifact_id, "test_uploaded_artifact_id")

  @mock.patch(
      "safari_sdk.orchestrator.client.libs.current_robot.OrchestratorCurrentRobotInfo.get_current_robot_info",
      return_value=interface.current_robot._RESPONSE(success=True),
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.robot_job.OrchestratorRobotJob.get_current_robot_job",
  )
  @mock.patch(
      "safari_sdk.orchestrator.client.libs.artifact.OrchestratorArtifact.upload_text_log_artifact",
      return_value=interface.RESPONSE(
          success=True,
          artifact_id="test_uploaded_artifact_id",
      ),
  )
  def test_upload_text_log_artifact_with_job_id_good(
      self, mock_upload, mock_get_job, _
  ):
    FLAGS.api_key = "mock_test_key"
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )

    with mock.patch("googleapiclient.discovery.build") as mock_build:
      mock_build.return_value = mock.Mock(
          spec=interface.service.discovery.Resource
      )
      response = interface_lib.connect()
      self.assertTrue(response.success)

    response = interface_lib.upload_text_log_artifact(
        source_file_name="test_log.txt",
        text_file_bytes=b"test log content",
        robot_job_id="explicit_robot_job_id",
    )
    self.assertTrue(response.success)
    self.assertEqual(response.artifact_id, "test_uploaded_artifact_id")

    # Verify get_current_robot_job was NOT called
    mock_get_job.assert_not_called()

    # Verify upload was called with the correct robot_job_id
    mock_upload.assert_called_once_with(
        robot_job_id="explicit_robot_job_id",
        robot_id="test_robot_id",
        source_file_name="test_log.txt",
        text_file_bytes=b"test log content",
    )

  def test_upload_text_log_artifact_bad_active_connection(self):
    FLAGS.api_key = None
    interface_lib = interface.OrchestratorInterface(
        robot_id="test_robot_id",
        job_type=interface.JOB_TYPE.ALL,
    )
    interface_lib._connection = None
    interface_lib._artifact_lib = mock.MagicMock(
        spec=interface.artifact.OrchestratorArtifact
    )

    response = interface_lib.upload_text_log_artifact(
        source_file_name="test_log.txt",
        text_file_bytes=b"test log content",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )

    interface_lib._connection = mock.Mock(
        spec=interface.service.discovery.Resource
    )
    interface_lib._artifact_lib = None

    response = interface_lib.upload_text_log_artifact(
        source_file_name="test_log.txt",
        text_file_bytes=b"test log content",
    )
    self.assertFalse(response.success)
    self.assertEqual(
        response.error_message, interface._ERROR_NO_ACTIVE_CONNECTION
    )


if __name__ == "__main__":
  absltest.main()
