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

"""Looks up Safari SDK config values from flags, env vars, or config files.

Example (this should go in the file with the main() function):

  from safari_sdk import config

  _ROBOT_ID = config.define_robot_id_config()
  _API_KEY_SAFARI = config.define_api_key_safari_config()

  def main(argv):
    robot_id = _ROBOT_ID.get_required_value()
    api_key_safari = _API_KEY_SAFARI.get_required_value()
"""

from collections.abc import Sequence
import os

from absl import flags

# Name and help for the flag holding the API key for both Safari and Gemini.
_DEFAULT_API_KEY_FLAG = (
    "api_key",
    "API key to use for the Safari and Gemini APIs.",
)

# Directories to search for config files, in priority order. Entries may start
# with "~" and may be empty (e.g. if $SAFARI_CONFIG is unset).
_SAFARI_CONFIG_DIRECTORIES = (
    os.environ.get("SAFARI_CONFIG", ""),
    "~/.config/safari_sdk/",
    "/opt/safari_sdk/",  # Deprecated: prefer the user config directory.
)

# Arguments to `ConfigHelper` for looking up the Safari API key.
_API_KEY_SAFARI_CONFIG = {
    "flag_names_and_help": [
        ("api_key_safari", "API key to use for the Safari API."),
        _DEFAULT_API_KEY_FLAG,
    ],
    "env_vars": ["API_KEY_SAFARI"],
    "file_names": ["API_KEY_SAFARI", "API_KEY"],
    "config_directories": _SAFARI_CONFIG_DIRECTORIES,
}

# Arguments to `ConfigHelper` for looking up the Gemini API key.
_API_KEY_GEMINI_CONFIG = {
    "flag_names_and_help": [
        ("api_key_gemini", "API key to use for the Gemini API."),
        _DEFAULT_API_KEY_FLAG,
    ],
    "env_vars": ["API_KEY_GEMINI"],
    "file_names": ["API_KEY_GEMINI", "API_KEY"],
    "config_directories": _SAFARI_CONFIG_DIRECTORIES,
}

# Arguments to `ConfigHelper` for looking up the robot ID.
_ROBOT_ID_CONFIG = {
    "flag_names_and_help": [("robot_id", "The robot ID.")],
    "env_vars": ["SAFARI_ROBOT_ID", "GA_ROBOT_ID"],
    "file_names": ["ROBOT_ID"],
    "config_directories": _SAFARI_CONFIG_DIRECTORIES,
}


class ConfigHelper:
  """Looks up a config value from flags, the environment, or config files.

  Like `absl.flags.DEFINE_*()`, this should be constructed at module level when
  a library is imported, and assigned to a module level variable. Any flags
  not already defined are defined as string flags with a default of None, so
  multiple `ConfigHelpers` may be defined for the same flags.

  Each source is checked in the order below, and values are stripped of
  surrounding whitespace. Empty values are skipped.
    1. The override value, if set with `set_value()`.
    2. Each flag, in order.
    3. Each environment variable, in order.
    4. Each file, in order, in each of these config directories in order:
         - $SAFARI_CONFIG/ (if the env var is set)
         - $HOME/.config/safari_sdk/
         - /opt/safari_sdk/
       All files are checked in a directory before moving on to the next
       directory.
    5. The default value, if not None.
  """

  def __init__(
      self,
      flag_names_and_help: Sequence[tuple[str, str]] = (),
      env_vars: Sequence[str] = (),
      file_names: Sequence[str] = (),
      default_value: str | None = None,
      config_directories: Sequence[str] = _SAFARI_CONFIG_DIRECTORIES,
  ):
    """Initializes the helper, defining any flags that are not yet defined.

    Args:
      flag_names_and_help: (name, help) for each flag, in priority order.
      env_vars: Environment variable names, in priority order.
      file_names: Names of files in the config directories, in priority order.
      default_value: Value to use if no other source has a value.
      config_directories: Directories to search for config files, in priority
        order. Entries may start with "~" and may be empty.
    """
    self._flag_names = tuple(name for name, _ in flag_names_and_help)
    self._env_vars = tuple(env_vars)
    self._file_names = tuple(file_names)
    self._default_value = default_value
    self._config_directories = tuple(config_directories)
    for name, help_string in flag_names_and_help:
      if name not in flags.FLAGS:
        flags.DEFINE_string(name, None, help_string, flag_values=flags.FLAGS)

  def get_optional_value(self) -> str | None:
    """Returns the first non-empty value found, otherwise None."""
    for name in self._flag_names:
      value = flags.FLAGS[name].value
      if value is None:
        continue
      if not isinstance(value, str):
        raise TypeError(
            f"Flag --{name} must be a string, got {type(value).__name__}."
        )
      value = value.strip()
      if value:
        return value

    for var_name in self._env_vars:
      value = os.environ.get(var_name, "").strip()
      if value:
        return value

    for dir_path in self._config_directories:
      if not dir_path:
        continue
      for file_name in self._file_names:
        full_file_path = os.path.join(os.path.expanduser(dir_path), file_name)
        try:
          with open(full_file_path, "r") as f:
            value = f.read().strip()
        except FileNotFoundError:
          continue
        except PermissionError as e:
          raise PermissionError(
              f"Permission denied accessing {full_file_path!r}"
              f" (uid={os.getuid()}, gid={os.getgid()}). This could be due to"
              " running in a Docker container."
          ) from e
        if value:
          return value

    return self._default_value

  def get_required_value(self) -> str:
    """Returns the first non-empty value found.

    Raises:
      ValueError: If no value is found.
    """
    value = self.get_optional_value()
    if value is not None:
      return value
    sources = []
    if self._flag_names:
      names = " or ".join(f"--{name}" for name in self._flag_names)
      sources.append(f"the {names} flag")
    if self._env_vars:
      names = " or ".join(f"${var_name}" for var_name in self._env_vars)
      sources.append(f"the {names} environment variable")
    if self._file_names:
      names = " or ".join(self._file_names)
      sources.append(f"a {names} file in a Safari SDK config directory")
    raise ValueError(f"No value found. Set {', or '.join(sources)}.")


def define_api_key_safari_config() -> ConfigHelper:
  """Returns a `ConfigHelper` for the Safari API key.

  Like `absl.flags.DEFINE_*()`, call this at module level, assign the result
  to a module level variable, and then call `get_required_value()` or
  `get_optional_value()` on that variable. The resolution order is:
    1. By flag, "--api_key_safari", then "--api_key"
    2. By environment variable, "$API_KEY_SAFARI"
    3. By file, "API_KEY_SAFARI" then "API_KEY", in each config directory
  """
  return ConfigHelper(**_API_KEY_SAFARI_CONFIG)


def define_api_key_gemini_config() -> ConfigHelper:
  """Returns a `ConfigHelper` for the Gemini API key.

  Like `absl.flags.DEFINE_*()`, call this at module level, assign the result
  to a module level variable, and then call `get_required_value()` or
  `get_optional_value()` on that variable. The resolution order is:
    1. By flag, "--api_key_gemini", then "--api_key"
    2. By environment variable, "$API_KEY_GEMINI"
    3. By file, "API_KEY_GEMINI" then "API_KEY", in each config directory
  """
  return ConfigHelper(**_API_KEY_GEMINI_CONFIG)


def define_robot_id_config() -> ConfigHelper:
  """Returns a `ConfigHelper` for the robot ID.

  Like `absl.flags.DEFINE_*()`, call this at module level, assign the result
  to a module level variable, and then call `get_required_value()` or
  `get_optional_value()` on that variable. The resolution order is:
    1. By flag, "--robot_id"
    2. By environment variable, $SAFARI_ROBOT_ID then $GA_ROBOT_ID
    3. By file, "ROBOT_ID", in each config directory
  """
  return ConfigHelper(**_ROBOT_ID_CONFIG)
