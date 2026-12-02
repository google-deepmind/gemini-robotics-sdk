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

"""Unit tests for config.py."""

from collections.abc import Sequence
import os
import tempfile
from unittest import mock

from absl import flags
from absl.testing import absltest

from safari_sdk import config


def _write_file(directory: str, filename: str, content: str) -> None:
  with open(os.path.join(directory, filename), "w", encoding="utf-8") as f:
    f.write(content)


class ConfigDirectoriesTest(absltest.TestCase):

  def test_default_directories_order(self):
    # The first entry is $SAFARI_CONFIG (read at import time).
    self.assertEqual(
        config._SAFARI_CONFIG_DIRECTORIES[1:],
        ("~/.config/safari_sdk/", "/opt/safari_sdk/"),
    )


class _ConfigTestCase(absltest.TestCase):
  """Isolates config directories, env vars, and flags for each test."""

  def setUp(self):
    super().setUp()
    self.dir1 = tempfile.TemporaryDirectory()
    self.dir2 = tempfile.TemporaryDirectory()
    self.addCleanup(self.dir1.cleanup)
    self.addCleanup(self.dir2.cleanup)
    # Empty entries (e.g. unset $SAFARI_CONFIG) must be skipped.
    self.config_directories = ["", self.dir1.name, "", self.dir2.name]
    for cfg in (
        config._API_KEY_SAFARI_CONFIG,
        config._API_KEY_GEMINI_CONFIG,
        config._ROBOT_ID_CONFIG,
    ):
      dirs_patcher = mock.patch.dict(
          cfg, {"config_directories": self.config_directories}
      )
      dirs_patcher.start()
      self.addCleanup(dirs_patcher.stop)
    env_patcher = mock.patch.dict(os.environ, {}, clear=True)
    env_patcher.start()
    self.addCleanup(env_patcher.stop)
    # Use private FlagValues rather than the global FLAGS so the helpers don't
    # register global flags.
    self.flag_values = flags.FlagValues()
    flags_patcher = mock.patch.object(flags, "FLAGS", self.flag_values)
    flags_patcher.start()
    self.addCleanup(flags_patcher.stop)


class ConfigHelperTest(_ConfigTestCase):

  def _make_helper(
      self,
      default_value: str | None = None,
      config_directories: Sequence[str] | None = None,
  ) -> config.ConfigHelper:
    if config_directories is None:
      config_directories = self.config_directories
    helper = config.ConfigHelper(
        flag_names_and_help=[("flag_a", "Flag A."), ("flag_b", "Flag B.")],
        env_vars=["ENV_A", "ENV_B"],
        file_names=["FILE_A", "FILE_B"],
        default_value=default_value,
        config_directories=config_directories,
    )
    self.flag_values.mark_as_parsed()
    return helper

  def test_defines_string_flags_with_none_default(self):
    self._make_helper()
    for name, help_string in (("flag_a", "Flag A."), ("flag_b", "Flag B.")):
      self.assertIsNone(self.flag_values[name].default)
      self.assertEqual(self.flag_values[name].flag_type(), "string")
      self.assertEqual(self.flag_values[name].help, help_string)

  def test_does_not_redefine_existing_flag(self):
    flags.DEFINE_string(
        "flag_a", "existing", "Existing.", flag_values=self.flag_values
    )
    helper = self._make_helper()
    self.assertEqual(self.flag_values["flag_a"].help, "Existing.")
    self.assertEqual(helper.get_optional_value(), "existing")

  def test_multiple_helpers_for_same_flag(self):
    helper1 = self._make_helper()
    helper2 = self._make_helper()
    self.flag_values.flag_a = "flag_value"
    self.assertEqual(helper1.get_optional_value(), "flag_value")
    self.assertEqual(helper2.get_optional_value(), "flag_value")

  def test_flags_take_precedence_in_order(self):
    helper = self._make_helper()
    self.flag_values.flag_a = " flag_a_value "
    self.flag_values.flag_b = "flag_b_value"
    os.environ["ENV_A"] = "env_value"
    _write_file(self.dir1.name, "FILE_A", "file_value")
    self.assertEqual(helper.get_optional_value(), "flag_a_value")
    self.flag_values.flag_a = "  "
    self.assertEqual(helper.get_optional_value(), "flag_b_value")

  def test_env_vars_take_precedence_in_order(self):
    helper = self._make_helper()
    os.environ["ENV_A"] = "  "
    os.environ["ENV_B"] = " env_b_value\n"
    _write_file(self.dir1.name, "FILE_A", "file_value")
    self.assertEqual(helper.get_optional_value(), "env_b_value")

  def test_file_strips_whitespace(self):
    helper = self._make_helper()
    _write_file(self.dir1.name, "FILE_A", "  my_value \n\t ")
    self.assertEqual(helper.get_optional_value(), "my_value")

  def test_file_reads_from_first_directory_with_file(self):
    helper = self._make_helper()
    _write_file(self.dir1.name, "FILE_A", "dir1_value")
    _write_file(self.dir2.name, "FILE_A", "dir2_value")
    self.assertEqual(helper.get_optional_value(), "dir1_value")

  def test_file_skips_empty_files(self):
    helper = self._make_helper()
    _write_file(self.dir1.name, "FILE_A", "  \n")
    _write_file(self.dir2.name, "FILE_A", "dir2_value")
    self.assertEqual(helper.get_optional_value(), "dir2_value")

  def test_file_expands_user(self):
    helper = self._make_helper(config_directories=["~/sub"])
    os.mkdir(os.path.join(self.dir1.name, "sub"))
    _write_file(os.path.join(self.dir1.name, "sub"), "FILE_A", "home_value")
    with mock.patch.dict(os.environ, {"HOME": self.dir1.name}):
      self.assertEqual(helper.get_optional_value(), "home_value")

  def test_files_take_precedence_in_order(self):
    helper = self._make_helper()
    _write_file(self.dir1.name, "FILE_A", "dir1_file_a")
    _write_file(self.dir1.name, "FILE_B", "dir1_file_b")
    self.assertEqual(helper.get_optional_value(), "dir1_file_a")

  def test_checks_all_files_in_directory_before_next_directory(self):
    helper = self._make_helper()
    _write_file(self.dir1.name, "FILE_B", "dir1_file_b\n")
    _write_file(self.dir2.name, "FILE_A", "dir2_file_a")
    self.assertEqual(helper.get_optional_value(), "dir1_file_b")

  def test_non_string_flag_raises_type_error(self):
    flags.DEFINE_list(
        "flag_a", ["a", "b"], "Flag A.", flag_values=self.flag_values
    )
    helper = self._make_helper()
    with self.assertRaisesWithLiteralMatch(
        TypeError, "Flag --flag_a must be a string, got list."
    ):
      helper.get_optional_value()

  def test_directory_as_config_file_raises_is_a_directory_error(self):
    helper = self._make_helper()
    dir_as_file = os.path.join(self.dir1.name, "FILE_A")
    os.mkdir(dir_as_file)
    with self.assertRaises(IsADirectoryError):
      helper.get_optional_value()

  def test_permission_error_on_open_raises(self):
    helper = self._make_helper()
    with mock.patch(
        "builtins.open", side_effect=PermissionError("Permission denied")
    ):
      with self.assertRaisesRegex(
          PermissionError,
          r"Permission denied accessing .* \(uid=\d+, gid=\d+\)\. This could"
          r" be due to running in a Docker container\.",
      ):
        helper.get_optional_value()

  def test_get_optional_value_returns_none_when_not_found(self):
    self.assertIsNone(self._make_helper().get_optional_value())

  def test_get_required_value_returns_value(self):
    helper = self._make_helper()
    os.environ["ENV_B"] = "env_value"
    self.assertEqual(helper.get_required_value(), "env_value")

  def test_get_required_value_raises_when_not_found(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "No value found. Set the --flag_a or --flag_b flag, or the $ENV_A or"
        " $ENV_B environment variable, or a FILE_A or FILE_B file in a Safari"
        " SDK config directory.",
    ):
      self._make_helper().get_required_value()

  def test_default_value_used_when_not_found(self):
    helper = self._make_helper(default_value="default")
    self.assertEqual(helper.get_optional_value(), "default")
    self.assertEqual(helper.get_required_value(), "default")

  def test_default_value_has_lowest_precedence(self):
    helper = self._make_helper(default_value="default")
    _write_file(self.dir2.name, "FILE_B", "file_value")
    self.assertEqual(helper.get_optional_value(), "file_value")


class DefineRobotIdConfigTest(_ConfigTestCase):

  def setUp(self):
    super().setUp()
    self.robot_id_config = config.define_robot_id_config()
    self.flag_values.mark_as_parsed()

  def test_flag_takes_precedence(self):
    self.flag_values.robot_id = "flag_robot"
    os.environ["SAFARI_ROBOT_ID"] = "env_robot"
    _write_file(self.dir1.name, "ROBOT_ID", "file_robot")
    self.assertEqual(self.robot_id_config.get_optional_value(), "flag_robot")

  def test_safari_robot_id_takes_precedence_over_ga_robot_id(self):
    os.environ["SAFARI_ROBOT_ID"] = "safari_robot"
    os.environ["GA_ROBOT_ID"] = "ga_robot"
    self.assertEqual(self.robot_id_config.get_optional_value(), "safari_robot")

  def test_falls_back_to_ga_robot_id_then_file(self):
    _write_file(self.dir1.name, "ROBOT_ID", "file_robot\n")
    os.environ["GA_ROBOT_ID"] = "ga_robot"
    self.assertEqual(self.robot_id_config.get_optional_value(), "ga_robot")
    del os.environ["GA_ROBOT_ID"]
    self.assertEqual(self.robot_id_config.get_optional_value(), "file_robot")

  def test_get_required_value_raises_when_not_found(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "No value found. Set the --robot_id flag, or the $SAFARI_ROBOT_ID or"
        " $GA_ROBOT_ID environment variable, or a ROBOT_ID file in a Safari"
        " SDK config directory.",
    ):
      self.robot_id_config.get_required_value()


class DefineApiKeyConfigTest(_ConfigTestCase):

  def setUp(self):
    super().setUp()
    self.api_key_safari = config.define_api_key_safari_config()
    self.api_key_gemini = config.define_api_key_gemini_config()
    self.flag_values.mark_as_parsed()

  def test_own_flag_takes_precedence_over_default_flag(self):
    self.flag_values.api_key = "default_key"
    self.flag_values.api_key_safari = "safari_flag_key"
    self.flag_values.api_key_gemini = "gemini_flag_key"
    self.assertEqual(
        self.api_key_safari.get_optional_value(), "safari_flag_key"
    )
    self.assertEqual(
        self.api_key_gemini.get_optional_value(), "gemini_flag_key"
    )

  def test_default_flag_takes_precedence_over_env_var_and_file(self):
    self.flag_values.api_key = "default_key"
    os.environ["API_KEY_SAFARI"] = "env_safari_key"
    _write_file(self.dir1.name, "API_KEY_GEMINI", "file_gemini_key")
    self.assertEqual(self.api_key_safari.get_optional_value(), "default_key")
    self.assertEqual(self.api_key_gemini.get_optional_value(), "default_key")

  def test_env_var_takes_precedence_over_file(self):
    os.environ["API_KEY_SAFARI"] = " env_safari_key\n"
    os.environ["API_KEY_GEMINI"] = "env_gemini_key"
    _write_file(self.dir1.name, "API_KEY_SAFARI", "file_safari_key")
    _write_file(self.dir1.name, "API_KEY_GEMINI", "file_gemini_key")
    _write_file(self.dir1.name, "API_KEY", "default_file_key")
    self.assertEqual(self.api_key_safari.get_optional_value(), "env_safari_key")
    self.assertEqual(self.api_key_gemini.get_optional_value(), "env_gemini_key")

  def test_own_file_takes_precedence_over_default_file(self):
    _write_file(self.dir1.name, "API_KEY", "default_file_key")
    self.assertEqual(
        self.api_key_safari.get_optional_value(), "default_file_key"
    )
    self.assertEqual(
        self.api_key_gemini.get_optional_value(), "default_file_key"
    )
    _write_file(self.dir1.name, "API_KEY_SAFARI", "safari_file_key")
    _write_file(self.dir1.name, "API_KEY_GEMINI", "gemini_file_key")
    self.assertEqual(
        self.api_key_safari.get_optional_value(), "safari_file_key"
    )
    self.assertEqual(
        self.api_key_gemini.get_optional_value(), "gemini_file_key"
    )

  def test_default_file_in_first_directory_takes_precedence(self):
    _write_file(self.dir1.name, "API_KEY", "dir1_default_key")
    _write_file(self.dir2.name, "API_KEY_SAFARI", "dir2_safari_key")
    self.assertEqual(
        self.api_key_safari.get_optional_value(), "dir1_default_key"
    )

  def test_get_required_value_raises_when_not_found(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        "No value found. Set the --api_key_safari or --api_key flag, or the"
        " $API_KEY_SAFARI environment variable, or a API_KEY_SAFARI or API_KEY"
        " file in a Safari SDK config directory.",
    ):
      self.api_key_safari.get_required_value()


if __name__ == "__main__":
  absltest.main()
