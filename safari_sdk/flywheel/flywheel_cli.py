# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The main file for the Robotics SDK training CLI."""

import argparse
import copy
import datetime
import itertools
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence
import urllib

from absl import app
from absl import flags
from absl.flags import argparse_flags
import googleapiclient.errors

from safari_sdk import _version
from safari_sdk import config
from safari_sdk import service
from safari_sdk.flywheel import upload_data


_COMMANDS_LIST = [
    "train",
    "list",
    "download",
    "data_stats",
    "list_serve",
    "serve",
    "help",
    "upload_data",
    "status",
    "version",
]

_API_KEY_SAFARI = config.define_api_key_safari_config()

_UPLOAD_DATA_ROBOT_ID_REGEX = re.compile(r"[a-zA-Z][\w-]{0,62}")
# The constraints for artifact IDs come from the backend proto definition.
_ARTIFACT_ID_REGEX = re.compile(r"^[a-zA-Z0-9][\w-]{1,63}$")
_DEFAULT_TIMEOUT = 900  # 15 minutes

# Mapping from recipe name to training type.
_RECIPE_TO_TYPE_MAP = {
    "narrow": "TRAINING_TYPE_NARROW",
    "gemini_robotics_v1": "TRAINING_TYPE_GEMINI_ROBOTICS_V1",
    "gemini_robotics_on_device_v1": (
        "TRAINING_TYPE_GEMINI_ROBOTICS_ON_DEVICE_V1"
    ),
    "gemini_robotics_on_device_v2": (
        "TRAINING_TYPE_GEMINI_ROBOTICS_ON_DEVICE_V2"
    ),
}

_CHECKPOINT_TYPE_MAP = {
    "aloha": "CHECKPOINT_TYPE_ALOHA",
    "franka_duo": "CHECKPOINT_TYPE_FRANKA_DUO",
}

# Training parameter limits. These must match the backend validation rules.
_MAX_TRAINING_STEPS_LIMIT = 50000
_MIN_CHECKPOINT_INTERVAL = 100

_TRAINING_JOB_ID = flags.DEFINE_string(
    name="training_job_id", default=None, help="The training job id to use."
)

_MODEL_CHECKPOINT_NUMBER = flags.DEFINE_integer(
    name="model_checkpoint_number",
    default=None,
    help="The model checkpoint number to use.",
)

_MODEL_CHECKPOINT_PATH = flags.DEFINE_string(
    name="model_checkpoint_path",
    default=None,
    help="The local gemini_robotics_on_device model checkpoint path to use.",
)

_LICENSE_PATH = flags.DEFINE_string(
    name="license_path",
    default=None,
    help="The local path to the base64 encoded license file.",
)

_SHM_SIZE = flags.DEFINE_string(
    name="shm_size",
    default="8g",
    help="Size of /dev/shm inside the docker container.",
)
flags.register_validator(
    "shm_size",
    lambda value: value is not None
    and re.fullmatch(r"^[1-9]\d*[mg]b?$", value, re.IGNORECASE) is not None,
    message=(
        "--shm_size must be a positive integer followed by a unit 'm', 'mb',"
        " 'g', or 'gb' (case-insensitive) (e.g., '16g', '1024m')."
    ),
)

_SERVE_PORT = flags.DEFINE_integer(
    name="serve_port",
    default=60061,
    help="The port to use for serving.",
)

_GPU_MEM_FRACTION = flags.DEFINE_float(
    name="gpu_mem_fraction",
    default=0.8,
    help="The GPU memory fraction to use for serving.",
)

_TRAINING_RECIPE = flags.DEFINE_enum(
    name="training_recipe",
    default=None,
    enum_values=list(_RECIPE_TO_TYPE_MAP.keys()),
    help="The training recipe to use.",
)

_TASK_ID = flags.DEFINE_list(
    name="task_id", default=None, help="The task id to use."
)

_ROBOT_ID = flags.DEFINE_list(
    name="robot_id", default=None, help="The robot id to use."
)

_INCLUDE_TAGS = flags.DEFINE_list(
    name="include_tags",
    default=None,
    help="The tags to filter training data.",
)

_EXCLUDE_TAGS = flags.DEFINE_list(
    name="exclude_tags",
    default=None,
    help="The tags to exclude from training data.",
)


def _is_valid_date(date: str | None) -> bool:
  """Checks if the date is None or in YYYYMMDD format."""
  if date is None:
    return True
  try:
    datetime.datetime.strptime(date, "%Y%m%d")
    return True
  except (ValueError, TypeError):
    return False


def _is_valid_start_end_date_pair(start_date: str, end_date: str) -> bool:
  """Checks if start_date is earlier than or equal to end_date."""
  try:
    start = datetime.datetime.strptime(start_date, "%Y%m%d")
    end = datetime.datetime.strptime(end_date, "%Y%m%d")
    return start <= end
  except (ValueError, TypeError):
    return True


_START_DATE = flags.DEFINE_string(
    name="start_date",
    default=None,
    help="The start date (inclusive) for training data. Format: YYYYMMDD.",
)
flags.register_validator(
    "start_date",
    lambda d: d is None or _is_valid_date(d),
    message="--start_date must be in the format YYYYMMDD.",
)

_END_DATE = flags.DEFINE_string(
    name="end_date",
    default=None,
    help=(
        "The end date (inclusive) for training data. Format: YYYYMMDD."
        " Can be the same as start_date to train on a single day."
    ),
)
flags.register_validator(
    "end_date",
    lambda d: d is None or _is_valid_date(d),
    message="--end_date must be in the format YYYYMMDD.",
)
flags.register_multi_flags_validator(
    ["start_date", "end_date"],
    lambda f: (
        not f["start_date"]
        or not f["end_date"]
        or _is_valid_start_end_date_pair(f["start_date"], f["end_date"])
    ),
    message="--start_date must be earlier than or equal to --end_date.",
)

_MAX_TRAINING_STEPS = flags.DEFINE_integer(
    name="max_training_steps",
    default=10000,
    help="The maximum number of training steps to use.",
)
flags.register_validator(
    "max_training_steps",
    lambda value: 0 <= value <= _MAX_TRAINING_STEPS_LIMIT,
    message=(
        "--max_training_steps must be between 0 and "
        f"{_MAX_TRAINING_STEPS_LIMIT}."
    ),
)

_CHECKPOINT_EVERY_N_STEPS = flags.DEFINE_integer(
    name="checkpoint_every_n_steps",
    default=0,
    help=(
        "The number of steps between checkpoints. 0 means system managed /"
        " auto-calculated (defaults to max_training_steps // 25)."
    ),
)
flags.register_validator(
    "checkpoint_every_n_steps",
    lambda value: value == 0 or value >= _MIN_CHECKPOINT_INTERVAL,
    message=(
        "--checkpoint_every_n_steps must be 0 or at least "
        f"{_MIN_CHECKPOINT_INTERVAL}."
    ),
)


def _validate_training_steps_combination(flags_dict):
  max_steps = flags_dict["max_training_steps"]
  checkpoint_steps = flags_dict["checkpoint_every_n_steps"]
  if max_steps is not None and max_steps < _MIN_CHECKPOINT_INTERVAL:
    if checkpoint_steps is not None and checkpoint_steps > 0:
      return False
  return True


flags.register_multi_flags_validator(
    ["max_training_steps", "checkpoint_every_n_steps"],
    _validate_training_steps_combination,
    message=(
        f"When --max_training_steps is less than {_MIN_CHECKPOINT_INTERVAL},"
        " custom checkpointing is not supported because the minimum checkpoint"
        f" interval is {_MIN_CHECKPOINT_INTERVAL} steps. Please leave"
        " --checkpoint_every_n_steps as 0."
    ),
)


_CHECKPOINT_TYPE = flags.DEFINE_enum(
    name="checkpoint_type",
    default="aloha",
    enum_values=list(_CHECKPOINT_TYPE_MAP.keys()),
    help="The checkpoint type to use.",
)

_IMAGE_KEYS = flags.DEFINE_list(
    name="image_keys",
    default=[],
    help=(
        "The image keys to use for training. They should be a subset of the"
        " available image_observation_keys logged by EpisodicLogger."
    ),
)

_PROPRIOCEPTION_KEYS = flags.DEFINE_list(
    name="proprioception_keys",
    default=[],
    help=(
        "The proprioception keys to use for training. Required for the"
        " gemini_robotics_on_device_v1 training recipe. They should be a"
        " subset of the proprioceptive_observation_keys logged by"
        " EpisodicLogger."
    ),
)

_EMBODIMENT = flags.DEFINE_enum(
    name="embodiment",
    default=None,
    enum_values=["trossen", "so101", "dexmate", "fr3_duo"],
    help="Required for gemini_robotics_on_device_v2 to specify the embodiment.",
)
flags.register_validator(
    "embodiment",
    lambda value: value is None or value in flags.FLAGS["embodiment"].parser.enum_values,  # pyrefly: ignore[missing-attribute]
    message=(
        # pyrefly: ignore[missing-attribute]
        "--embodiment must be one of: "
        f"{', '.join(flags.FLAGS['embodiment'].parser.enum_values)}"
    ),
)

_IDENTIFIER_REGEX = re.compile(r"[a-zA-Z0-9_\-./ ]+")


def _validate_identifiers(value: list[str] | None) -> bool:
  """Validates that a list flag contains only valid identifiers."""
  if value is None:
    return True
  return all(bool(_IDENTIFIER_REGEX.fullmatch(val.strip())) for val in value)


flags.register_validator(
    "task_id",
    _validate_identifiers,
    message=(
        "--task_id must contain only alphanumeric characters, spaces,"
        " underscores, hyphens, slashes, and dots."
    ),
)
flags.register_validator(
    "robot_id",
    _validate_identifiers,
    message=(
        "--robot_id must contain only alphanumeric characters, spaces,"
        " underscores, hyphens, slashes, and dots."
    ),
)
flags.register_validator(
    "image_keys",
    _validate_identifiers,
    message=(
        "--image_keys must contain only alphanumeric characters, spaces,"
        " underscores, hyphens, slashes, and dots."
    ),
)
flags.register_validator(
    "proprioception_keys",
    _validate_identifiers,
    message=(
        "--proprioception_keys must contain only alphanumeric characters,"
        " spaces, underscores, hyphens, slashes, and dots."
    ),
)


flags.register_validator(
    "image_keys",
    lambda val: (
        _TRAINING_RECIPE.value != "gemini_robotics_on_device_v2"
        or not val
        or all("." not in v for v in val)
    ),
    message=(
        "--image_keys cannot contain dots when using the"
        " gemini_robotics_on_device_v2 recipe."
    ),
)
flags.register_validator(
    "proprioception_keys",
    lambda val: (
        _TRAINING_RECIPE.value != "gemini_robotics_on_device_v2"
        or not val
        or all("." not in v for v in val)
    ),
    message=(
        "--proprioception_keys cannot contain dots when using the"
        " gemini_robotics_on_device_v2 recipe."
    ),
)

_JSON_OUTPUT = flags.DEFINE_bool(
    name="json_output",
    default=False,
    help="Whether to output the response in json format.",
)

_ONLY_SUCCESSFUL_EPISODES = flags.DEFINE_bool(
    name="only_successful_episodes",
    default=False,
    help=(
        "Whether to train only on successful episodes. Default false, which"
        " means train on all episodes, whether it is marked success / failure"
        " or not marked."
    ),
)

_MAX_EPISODES = flags.DEFINE_integer(
    name="max_episodes",
    default=None,
    help=(
        "The maximum number of demonstration episodes to use for training."
        " If not set, all available episodes will be used."
    ),
)

_SEED = flags.DEFINE_integer(
    name="seed",
    default=None,
    help=(
        "Optional seed for deterministic random sampling when max_episodes is"
        " set. If not set, a random seed will be generated."
    ),
)

_UPLOAD_DATA_API_ENDPOINT = flags.DEFINE_string(
    "upload_data_api_endpoint",
    "https://roboticsdeveloper.googleapis.com/upload/v1/dataIngestion:uploadData",
    "Data ingestion service endpoint.",
)

_UPLOAD_DATA_ROBOT_ID = flags.DEFINE_string(
    "upload_data_robot_id",
    None,
    "Typically the identifier of the robot or human collector. Must start with"
    " a letter and contain only letters, numbers, dashes, and underscores. Must"
    " be 63 characters or fewer.",
)
flags.register_validator(
    "upload_data_robot_id",
    lambda value: value is None or _UPLOAD_DATA_ROBOT_ID_REGEX.fullmatch(value),
    message=(
        "--upload_data_robot_id must start with a letter and contain only"
        " alphanumeric characters, underscores, or dashes, and must be at most"
        " 63 characters long."
    ),
)

_UPLOAD_DATA_DIRECTORY = flags.DEFINE_string(
    "upload_data_directory",
    None,
    "Directory where the data files are stored.",
)

_ARTIFACT_ID = flags.DEFINE_string(
    "artifact_id",
    None,
    "Artifact id to download. This comes from the 'train' and 'list' commands.",
)

_USE_CPU = flags.DEFINE_bool(
    "use_cpu",
    False,
    "Whether to use CPU for serving. If False, GPU will be used.",
)

_DOCKER_TAG = flags.DEFINE_string(
    name="docker_tag",
    default="latest",
    help="The docker tag to use for serving.",
)
flags.register_validator(
    "docker_tag",
    lambda value: value is not None
    and (
        value == "latest"
        or re.fullmatch(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", value)
    ),
    message='--docker_tag must be in semver form (e.g. 1.0.0) or "latest".',
)

_HELP_STRING = f"""Usage: flywheel-cli command --api_key=api_key <additional flags>

Commands:
  train: Train a model, need flags:
    --robot_id: The robot id to use. (Optional)
    --task_id: The task id to use.
    --start_date: The start date to use. Format: YYYYMMDD.
    --end_date: The end date to use. Format: YYYYMMDD.
    --training_recipe: The training recipe to use, one of [{', '.join(_RECIPE_TO_TYPE_MAP.keys())}]
    --max_episodes: The maximum number of demonstration episodes to use for training. (Optional) Episodes are randomly selected.
    --seed: Seed for deterministic episode sampling. Auto-generated if not set. Only applies to gemini_robotics_on_device_v1/v2. (Optional)
    --only_successful_episodes: Whether to train only on successful episodes. (Optional)
  For gemini_robotics_on_device_v1/v2 recipes, the following flags are also available:
     --max_training_steps: The maximum number of training steps to use. (Optional)
     --checkpoint_every_n_steps: The number of steps between checkpoints. 0 means system managed / auto-calculated (defaults to max_training_steps // 25). (Optional)
     --checkpoint_type: The checkpoint type to use, one of [{', '.join(_CHECKPOINT_TYPE_MAP.keys())}] (Optional)
     --image_keys: The image keys to use for training. (Optional)
     --proprioception_keys: The proprioception keys to use for training.
       Required for gemini_robotics_on_device_v1/v2. Must be a subset of the
       proprioceptive_observation_keys logged by EpisodicLogger.
     --embodiment: Required for gemini_robotics_on_device_v2 to specify the embodiment.

  data_stats: Show data stats currently available for training.

  list: List available models.

  status: Get the status of a training job.
    --training_job_id: The training job id to use.

  list_serve: List available serving jobs.

  serve: Serve a model.
    For gemini_robotics_v1 recipe:
      --training_job_id: The training job id to use.
      --model_checkpoint_number: The model checkpoint number to use.
    For gemini_robotics_on_device_v1/v2 recipes (requires Docker):
      --training_job_id: The training job id to use. (Optional, defaults to base model)
      --model_checkpoint_path: The local gemini_robotics_on_device model
        checkpoint path to use if you have downloaded the checkpoint and saved
        it locally. (Optional)
      --license_path: Absolute path to license file corresponding to model checkpoint.
      --serve_port: The port to use for serving. (Optional)
      --gpu_mem_fraction: The GPU memory fraction to use for serving. (Optional)
      --use_cpu: Whether to use CPU for serving. If False, GPU will be used. (Optional)
      --image_keys: The image keys to use for serving. (Optional)
      --proprioception_keys: The proprioception keys to use for serving. (Optional)
      --docker_tag: The docker tag to use for serving. (Optional, default: latest)
      --shm_size: Size of /dev/shm inside the docker container. (Optional, default: 8g)

      This will download the model and start a serving docker container.

  download: Download artifacts from a training job. This is an interactive command.
    --training_job_id: Lists artifacts from this training job to download.
    or --artifact_id: Download a specific artifact. If it is a docker image,
      you will be prompted to load it.
      Artifacts are saved to a temporary directory by default.

  upload_data: Upload data to the data ingestion service.
    --upload_data_robot_id: The robot id to use.
    --upload_data_directory: The directory where the data files are stored.

  help: Show this help message.

  version: Show the version of the SDK.

Note: The API key can be specified with the --api_key flag or in a file named
"api_key.json" in one of the paths specified in the config module."""


def _strip_whitespace_from_flags() -> None:
  """Strips leading/trailing whitespace from all string identifier flags."""
  # List flags (identifiers used for data lookups).
  for flag in [_TASK_ID, _ROBOT_ID, _INCLUDE_TAGS, _EXCLUDE_TAGS]:
    if flag.value:
      stripped = [v.strip() for v in flag.value if v.strip()]
      if stripped != flag.value:
        print(
            f"WARNING: --{flag.name} contained leading/trailing whitespace."
            f" Auto-corrected: {flag.value} -> {stripped}"
        )
        setattr(flags.FLAGS, flag.name, stripped)

  # String flags.
  for flag in [
      _TRAINING_JOB_ID,
      _UPLOAD_DATA_ROBOT_ID,
      _ARTIFACT_ID,
      _LICENSE_PATH,
      _MODEL_CHECKPOINT_PATH,
  ]:
    value = flag.value
    if value is not None and value != value.strip():
      stripped = value.strip()
      print(
          f"WARNING: --{flag.name} contained leading/trailing whitespace."
          f" Auto-corrected: {value!r} -> {stripped!r}"
      )
      setattr(flags.FLAGS, flag.name, stripped)


def _natural_sort_key(s: str) -> tuple[int | str, ...]:
  """Returns a sort key for sorting strings with embedded numbers naturally."""
  parts = re.split(r"(\d+)", s)
  key = []
  for part in parts:
    if part.isdigit():
      key.append(int(part))
    else:
      key.append(part)
  return tuple(key)


def _resolve_non_existent_path(p: pathlib.Path) -> pathlib.Path:
  """Resolves a path safely even if target files or directories do not exist."""
  normalized = pathlib.Path(os.path.normpath(p))
  curr = normalized
  missing_parts = []
  while not curr.exists() and curr != curr.parent:
    missing_parts.append(curr.name)
    curr = curr.parent

  try:
    resolved_parent = curr.resolve()
  except (OSError, RuntimeError):
    resolved_parent = curr

  for part in reversed(missing_parts):
    resolved_parent = resolved_parent / part

  return pathlib.Path(os.path.normpath(resolved_parent))


def _safe_tar_extract(tar: tarfile.TarFile, path: str | pathlib.Path) -> None:
  """Extracts all members of a tarfile safely to prevent Directory Traversal."""
  try:
    tar.extractall(path=path, filter="data")
    return
  except TypeError:
    pass

  # Fallback for Python versions before 3.12
  resolved_base = pathlib.Path(path).resolve()
  for member in tar.getmembers():
    target_path = pathlib.Path(resolved_base, member.name)
    try:
      resolved_target = _resolve_non_existent_path(target_path)
    except Exception as e:
      raise PermissionError(
          "Blocked path traversal attempt in tar archive (failed to resolve):"
          f" {member.name}"
      ) from e
    if not resolved_target.is_relative_to(resolved_base):
      raise PermissionError(
          f"Blocked path traversal attempt in tar archive: {member.name}"
      )
    if member.issym() or member.islnk():
      member_dir = target_path.parent
      link_target_path = pathlib.Path(member_dir, member.linkname)
      try:
        resolved_link_target = _resolve_non_existent_path(link_target_path)
      except Exception as e:
        raise PermissionError(
            "Blocked link traversal attempt in tar archive (failed to resolve"
            f" link target): {member.name} -> {member.linkname}"
        ) from e
      if not resolved_link_target.is_relative_to(resolved_base):
        raise PermissionError(
            f"Blocked link traversal attempt in tar archive: {member.name} ->"
            f" {member.linkname}"
        )
  tar.extractall(path=path)


class FlywheelCli:
  """The training CLI."""

  def __init__(self):
    self._service = service.get_service(
        _API_KEY_SAFARI.get_required_value(), timeout=_DEFAULT_TIMEOUT
    )
    self._base_request_body = {}

  def _has_error(self, response: Any) -> bool:
    """Checks if response contains an error and pretty-prints it if json_output=False."""
    if not isinstance(response, dict):
      return False
    error = response.get("error")
    if not error:
      return False
    if not _JSON_OUTPUT.value:
      if isinstance(error, dict):
        msg = error.get("message", str(error))
      else:
        msg = str(error)
      print(f"ERROR: {msg}")
      return True
    return False

  def handle_train(self) -> None:
    """Handles the train commands.

    Trains a model.

    Needs task_id, start_date, end_date flags.
    """
    body = copy.deepcopy(self._base_request_body)
    training_data_filters = {
        "robot_id": _ROBOT_ID.value,
        "task_id": _TASK_ID.value,
        "start_date": _START_DATE.value,
        "end_date": _END_DATE.value,
    }
    if _SEED.value is not None and _MAX_EPISODES.value is None:
      raise ValueError(
          "--seed requires --max_episodes to be set. The seed is used for"
          " deterministic episode sampling, which only applies when"
          " --max_episodes limits the number of episodes."
      )
    if _ONLY_SUCCESSFUL_EPISODES.value:
      training_data_filters["only_successful_episodes"] = True  # pyrefly: ignore[bad-assignment]
    if _MAX_EPISODES.value is not None:
      training_data_filters["max_episode_count"] = _MAX_EPISODES.value  # pyrefly: ignore[bad-assignment]

      if _TRAINING_RECIPE.value in (
          "gemini_robotics_on_device_v1",
          "gemini_robotics_on_device_v2",
      ):
        seed = _SEED.value
        if seed is None:
          seed = random.randint(0, 9007199254740991)
          print(
              f"Using generated random seed: {seed}. To reproduce, pass"
              f" --seed={seed}"
          )
        else:
          print(f"Using provided seed: {seed}")

        training_data_filters["seed"] = seed  # pyrefly: ignore[bad-assignment]

    if _INCLUDE_TAGS.value and _EXCLUDE_TAGS.value:
      overlap = set(_INCLUDE_TAGS.value) & set(_EXCLUDE_TAGS.value)
      if overlap:
        raise ValueError(
            "The following tags cannot be in both --include_tags and"
            f" --exclude_tags: {', '.join(overlap)}"
        )

    if _INCLUDE_TAGS.value:
      training_data_filters["include_tags"] = _INCLUDE_TAGS.value
    if _EXCLUDE_TAGS.value:
      training_data_filters["exclude_tags"] = _EXCLUDE_TAGS.value

    body |= {
        "training_data_filters": training_data_filters,
        "training_type": _RECIPE_TO_TYPE_MAP[_TRAINING_RECIPE.value],  # pyrefly: ignore[bad-index]
        "tracer": time.time_ns(),
    }
    if _TRAINING_RECIPE.value in (
        "gemini_robotics_on_device_v1",
        "gemini_robotics_on_device_v2",
    ):
      checkpoint_every_n_steps = _CHECKPOINT_EVERY_N_STEPS.value
      if checkpoint_every_n_steps == 0:
        if _MAX_TRAINING_STEPS.value < _MIN_CHECKPOINT_INTERVAL:
          # For small runs, let the backend decide. Setting to 0 means "use
          # system default".
          checkpoint_every_n_steps = 0
        else:
          checkpoint_every_n_steps = max(
              _MIN_CHECKPOINT_INTERVAL,
              _MAX_TRAINING_STEPS.value // 25,
          )
      if _TRAINING_RECIPE.value == "gemini_robotics_on_device_v2":
        training_config_v2 = {
            "max_training_steps": _MAX_TRAINING_STEPS.value,
            "checkpoint_every_n_steps_count": checkpoint_every_n_steps,
            "image_keys": _IMAGE_KEYS.value,
            "proprioception_keys": _PROPRIOCEPTION_KEYS.value,
            "embodiment": _EMBODIMENT.value,
        }
        body |= {"training_config_v2": training_config_v2}
      else:
        body |= {
            "training_config": {
                "max_training_steps": _MAX_TRAINING_STEPS.value,
                "checkpoint_every_n_steps": checkpoint_every_n_steps,
                "checkpoint_type": _CHECKPOINT_TYPE_MAP[_CHECKPOINT_TYPE.value],
                "image_keys": _IMAGE_KEYS.value,
                "proprioception_keys": _PROPRIOCEPTION_KEYS.value,
            }
        }
    response = self._service.orchestrator().startTraining(body=body).execute()

    if self._has_error(response):
      return
    print(json.dumps(response, indent=4))

  def handle_status(self) -> None:
    """Handles the status command.

    Gets the status of a training job.
    """
    body = copy.deepcopy(self._base_request_body)
    body |= {
        "trainingJobId": _TRAINING_JOB_ID.value,
        "tracer": time.time_ns(),
    }
    response = (
        self._service.orchestrator().trainingJobStatus(body=body).execute()
    )

    if self._has_error(response):
      return
    print(json.dumps(response, indent=4))

  def handle_data_stats(self) -> None:
    """Handles the data stats commands."""
    body = copy.deepcopy(self._base_request_body)
    body |= {"tracer": time.time_ns()}
    response = (
        self._service.orchestrator().trainingDataDetails(body=body).execute()
    )

    if _JSON_OUTPUT.value:
      print(json.dumps(response, indent=4))
    elif self._has_error(response):
      return
    elif response.get("taskDates"):
      headers = ["Robot id", "Task id", "Date", "Count"]
      rows = []
      for task_date in response.get("taskDates"):
        robot_id = task_date.get("robotId")
        task_id = task_date.get("taskId")
        dates = task_date.get("dates")
        daily_counts = task_date.get("dailyCounts")
        for date, daily_count in itertools.zip_longest(
            dates or [], daily_counts or [], fillvalue=None
        ):
          rows.append([
              str(robot_id),
              str(task_id),
              _format_date(date),
              str(daily_count),
          ])
      _print_responsive_table(headers, rows)
    else:
      print("No data stats found.")

  def handle_list_training_jobs(self) -> None:
    """Handles the list commands.

    List all training jobs.
    """
    body = copy.deepcopy(self._base_request_body)
    body |= {"tracer": time.time_ns()}
    response = self._service.orchestrator().trainingJobs(body=body).execute()

    if _JSON_OUTPUT.value:
      print(json.dumps(response, indent=4))
    elif self._has_error(response):
      return
    elif response.get("trainingJobs"):
      headers = [
          "Training jobs id",
          "Status",
          "Training type",
          "Task id",
          "Robot id",
          "Start date",
          "End date",
      ]
      # Relative weights for columns.
      rows = []
      for training_job in response.get("trainingJobs"):
        training_data_filters = training_job.get("trainingDataFilters")
        if training_data_filters:
          robot_id = training_data_filters.get("robotId")
          task_id = training_data_filters.get("taskId")
          start_date = training_data_filters.get("startDate")
          end_date = training_data_filters.get("endDate")
        else:
          robot_id = task_id = start_date = end_date = None
        rows.append([
            str(training_job.get("trainingJobId")),
            str(training_job.get("stage")),
            str(training_job.get("trainingType")),
            str(task_id),
            str(robot_id),
            str(start_date),
            str(end_date),
        ])
      _print_responsive_table(headers, rows)
    else:
      print("No training jobs found.")

  def handle_list_serving_jobs(self) -> None:
    """Handles the serving jobs commands.

    List all serving jobs.
    """
    body = copy.deepcopy(self._base_request_body)
    body |= {"tracer": time.time_ns()}
    response = self._service.orchestrator().servingJobs(body=body).execute()

    if _JSON_OUTPUT.value:
      print(json.dumps(response, indent=4))
    elif self._has_error(response):
      return
    elif response.get("servingJobs"):
      headers = [
          "Serving jobs id",
          "Training job id",
          "Model chkpt #",
          "Status",
          "Task id",
          "Robot id",
          "Start date",
          "End date",
      ]
      # Relative weights for columns.
      rows = []
      for serving_job in response.get("servingJobs"):
        training_job_id = serving_job.get("trainingJobId")
        training_data_filters = serving_job.get("trainingDataFilters")
        if training_data_filters:
          robot_id = training_data_filters.get("robotId")
          task_id = training_data_filters.get("taskId")
          start_date = training_data_filters.get("startDate")
          end_date = training_data_filters.get("endDate")
        else:
          robot_id = task_id = start_date = end_date = None
        rows.append([
            str(serving_job.get("servingJobId")),
            str(training_job_id),
            str(serving_job.get("modelCheckpointNumber")),
            str(serving_job.get("stage")),
            str(task_id),
            str(robot_id),
            str(start_date),
            str(end_date),
        ])
      _print_responsive_table(headers, rows)
    else:
      print("No serving jobs found.")

  def _handle_serve_gemini_robotics_v1(self) -> None:
    """Handles the serve commands for gemini_robotics_v1."""
    body = copy.deepcopy(self._base_request_body)
    body |= {
        "training_job_id": _TRAINING_JOB_ID.value,
        "model_checkpoint_number": _MODEL_CHECKPOINT_NUMBER.value,
        "tracer": time.time_ns(),
    }
    response = self._service.orchestrator().serveModel(body=body).execute()

    if self._has_error(response):
      return
    print(json.dumps(response, indent=4))

  def _run_serving_docker(
      self,
      mounts: Sequence[tuple[str, str]],
      docker_args: Sequence[str],
      checkpoint_display_path: str | pathlib.Path,
      is_v2: bool,
  ) -> None:
    """Runs the serving docker container with the specified mounts and args."""
    try:
      print(
          "\nStarting serving docker with checkpoint:"
          f" {checkpoint_display_path} ..."
      )
      commands = [
          "docker",
          "run",
          "-it",
          "--rm",
      ]

      if is_v2:
        commands.extend([
            f"--shm-size={_SHM_SIZE.value}",
            "--cap-add=IPC_LOCK",
            "--ulimit",
            "memlock=-1",
        ])
        if os.name == "posix":
          commands.extend([
              "--user",
              f"{os.getuid()}:{os.getgid()}",
          ])

      if not _USE_CPU.value:
        commands.extend([
            "--gpus",
            "device=0",
            "-e",
            "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "-e",
            f"XLA_PYTHON_CLIENT_MEM_FRACTION={_GPU_MEM_FRACTION.value}",
            "-e",
            "XLA_FLAGS=--xla_gpu_enable_command_buffer=",
        ])

      commands.extend([
          "-p",
          f"{_SERVE_PORT.value}:60061",
      ])

      for host_path, container_path in mounts:
        commands.extend([
            "-v",
            f"{host_path}:{container_path}",
        ])

      commands.append(
          f"google-deepmind/gemini_robotics_on_device:{_DOCKER_TAG.value}"
      )
      commands.extend(docker_args)

      if _IMAGE_KEYS.value:
        commands.append(f"--image_keys={','.join(_IMAGE_KEYS.value)}")
      if _PROPRIOCEPTION_KEYS.value:
        commands.append(
            f"--proprio_keys={','.join(_PROPRIOCEPTION_KEYS.value)}"
        )

      print(f"Running commands: {' '.join(commands)}")
      subprocess.run(
          commands,
          check=True,
          text=True,
      )
    except subprocess.CalledProcessError as e:
      sys.stderr.write(
          "\n[ERROR] Failed to run serving docker (exit code:"
          f" {e.returncode}).\n"
      )
      if _DOCKER_TAG.value == "latest":
        sys.stderr.write(
            "\nHint: Did you forget to load the docker image? Try `flywheel-cli"
            " download --artifact_id=grod_model_server_docker`.\n"
        )
      else:
        artifact_id = (
            f"grod_model_server_docker_v{_DOCKER_TAG.value.replace('.', '_')}"
        )
        sys.stderr.write(
            "\nHint: To use a versioned docker image, be sure to load it first."
            f" Try `flywheel-cli download --artifact_id={artifact_id}` or"
            " consider running flywheel-cli serve without the --docker_tag"
            " flag to use the image tagged as 'latest'.\n"
        )
      sys.exit(e.returncode)

  def _resolve_and_download_checkpoint(
      self, default_job_id: str | None = None
  ) -> str | None:
    """Resolves model checkpoint path from flags or downloads it."""
    if _MODEL_CHECKPOINT_PATH.value:
      return _MODEL_CHECKPOINT_PATH.value
    elif _ARTIFACT_ID.value:
      return self.handle_download_artifact_id()
    elif _TRAINING_JOB_ID.value:
      return self.handle_download_training_artifacts()
    elif default_job_id:
      print(
          "No checkpoint source provided. Using default base model "
          f"job: {default_job_id}"
      )
      return self.handle_download_training_artifacts(
          training_job_id_override=default_job_id
      )
    else:
      raise ValueError(
          "Serving requires one of --model_checkpoint_path, --training_job_id, "
          "or --artifact_id."
      )

  def _handle_serve_gemini_robotics_on_device_v1(self) -> None:
    """Handles the serve commands for gemini_robotics_on_device_v1."""
    checkpoint_path = self._resolve_and_download_checkpoint(
        default_job_id="grod-chkpt-aloha-v1"
    )
    if checkpoint_path is None:
      print("No checkpoint path provided. Exiting...")
      return
    checkpoint_path = pathlib.Path(checkpoint_path).resolve()
    if not checkpoint_path.exists():
      raise FileNotFoundError(
          f"Checkpoint path does not exist: {checkpoint_path}"
      )
    file_dir = checkpoint_path.parent
    file_name = checkpoint_path.name

    mounts = [(str(file_dir), "/checkpoint")]
    docker_args = [f"--checkpoint_path=/checkpoint/{file_name}"]

    if _LICENSE_PATH.value:
      license_path = pathlib.Path(_LICENSE_PATH.value).resolve()
      if not license_path.is_file():
        raise FileNotFoundError(f"License file not found: {license_path}")
      license_dir = license_path.parent
      license_name = license_path.name
      mounts.append((str(license_dir), "/license"))
      docker_args.append(f"--license_path=/license/{license_name}")

    self._run_serving_docker(mounts, docker_args, checkpoint_path, is_v2=False)

  def _handle_serve_gemini_robotics_on_device_v2(self) -> None:
    """Handles the serve commands for gemini_robotics_on_device_v2."""
    checkpoint_path = self._resolve_and_download_checkpoint()
    if checkpoint_path is None:
      print("No checkpoint path provided. Exiting...")
      return

    checkpoint_path = pathlib.Path(checkpoint_path).resolve()
    if not checkpoint_path.exists():
      raise FileNotFoundError(
          f"Checkpoint path does not exist: {checkpoint_path}"
      )

    if checkpoint_path.is_dir():
      serve_dir = checkpoint_path
    elif checkpoint_path.is_file() and (
        checkpoint_path.suffix == ".tar"
        or tarfile.is_tarfile(str(checkpoint_path))
    ):
      base_temp_dir = pathlib.Path(tempfile.gettempdir()) / "grodv2"
      base_temp_dir.mkdir(parents=True, exist_ok=True)
      serve_dir_path = base_temp_dir / checkpoint_path.name

      if serve_dir_path.exists():
        print(f"Reusing existing directory {serve_dir_path} ...")
      else:
        serve_dir_path.mkdir(parents=True, exist_ok=True)
        os.chmod(serve_dir_path, 0o755)
        print(f"Extracting {checkpoint_path} to {serve_dir_path} ...")
        with tarfile.open(checkpoint_path, "r") as tar:
          _safe_tar_extract(tar, serve_dir_path)
      serve_dir = serve_dir_path
    else:
      raise ValueError(
          f"Invalid model path: {checkpoint_path}. Must be a .tar file or a"
          " directory."
      )

    encrypted_checkpoint = serve_dir / "checkpoint.encrypted"
    unencrypted_checkpoint = serve_dir / "checkpoint"

    docker_args = []
    if encrypted_checkpoint.is_file():
      encrypted_config = serve_dir / "config.encrypted"
      license_file = serve_dir / "license"
      if not encrypted_config.exists():
        raise FileNotFoundError(f"Encrypted config not found in {serve_dir}")
      if not license_file.exists():
        raise FileNotFoundError(f"License file not found in {serve_dir}")
      docker_args.extend([
          "--checkpoint_path=/model/checkpoint.encrypted",
          "--config_path=/model/config.encrypted",
          "--license_path=/model/license",
      ])
    elif unencrypted_checkpoint.is_dir():
      unencrypted_config = serve_dir / "config"
      if not unencrypted_config.exists():
        raise FileNotFoundError(f"Config folder not found in {serve_dir}")
      docker_args.extend([
          "--checkpoint_path=/model/checkpoint",
          "--config_path=/model/config",
      ])
    else:
      raise FileNotFoundError(
          f"Could not find valid checkpoint files in {serve_dir}. "
          "Expected either checkpoint.encrypted file or checkpoint directory."
      )

    mounts = [(str(serve_dir), "/model")]
    self._run_serving_docker(mounts, docker_args, checkpoint_path, is_v2=True)

  def handle_serve(self) -> None:
    """Handles the serve commands.

    Serve a model.
    """
    if _TRAINING_RECIPE.value == "gemini_robotics_v1":
      self._handle_serve_gemini_robotics_v1()
    elif _TRAINING_RECIPE.value == "gemini_robotics_on_device_v1":
      self._handle_serve_gemini_robotics_on_device_v1()
    elif _TRAINING_RECIPE.value == "gemini_robotics_on_device_v2":
      self._handle_serve_gemini_robotics_on_device_v2()
    # else conditions are checked in parse_flag() and should not be reached.

  def handle_upload_data(self) -> None:
    """Handles the upload data commands."""
    upload_data.upload_data_directory(
        api_endpoint=_UPLOAD_DATA_API_ENDPOINT.value,
        data_directory=_UPLOAD_DATA_DIRECTORY.value,
        robot_id=_UPLOAD_DATA_ROBOT_ID.value,
    )

  def handle_download_training_artifacts(
      self, training_job_id_override: str | None = None
  ) -> str | None:
    """Handles the download commands.

    Download artifacts from a training job.

    Args:
      training_job_id_override: An optional override for the training job ID.

    Returns:
      The name of the downloaded file or None if no file was downloaded.
    """
    training_job_id = training_job_id_override or _TRAINING_JOB_ID.value
    body = copy.deepcopy(self._base_request_body)
    body |= {
        "training_job_id": training_job_id,
        "tracer": time.time_ns(),
    }
    try:
      response = (
          self._service.orchestrator().trainingArtifact(body=body).execute()
      )
    except Exception as e:
      if (
          isinstance(e, googleapiclient.errors.HttpError)
          and e.resp.status == 404
      ):
        print(
            f"\n[Warning] Training job '{training_job_id}' not found "
            "via trainingArtifact endpoint. Attempting to load as an artifact "
            "ID..."
        )
        return self.handle_download_artifact_id(
            artifact_id_override=training_job_id
        )
      raise

    if _JSON_OUTPUT.value:
      print(json.dumps(response, indent=4))
    elif self._has_error(response):
      return None
    else:
      uris = response.get("urls") or response.get("uris")
      if not uris:
        print("No artifacts found.")
        return
      print("\nAvailable artifacts to download:")
      artifact_names = []
      uri_from_name = {}
      seen_names = {}
      for uri in uris:
        parsed_uri = urllib.parse.urlparse(uri)
        # Clean double and trailing slashes.
        path_str = re.sub(r"/+", "/", parsed_uri.path).rstrip("/")
        path = pathlib.PurePosixPath(path_str)
        if path.name.startswith("orca_checkpoint") or path.name.endswith(
            ".tar"
        ):
          match = re.search(r"_(\d+)$", path.stem)
          if match:
            name = f"checkpoint_{match.group(1)}"
          else:
            name = f"checkpoint_{path.stem}"
        else:
          # Try to find a descriptive name like 'checkpoint_...'
          match = re.search(r"(checkpoint_[\w.-]+)", uri)
          if match:
            name = match.group(1)
          else:
            name = path.name if path.name else "artifact.tar"

        if name in seen_names:
          seen_names[name] += 1
          base_name, ext = os.path.splitext(name)
          unique_name = f"{base_name}_{seen_names[name]}{ext}"
        else:
          seen_names[name] = 1
          unique_name = name

        artifact_names.append(unique_name)
        uri_from_name[unique_name] = uri

      # Sort the artifact names naturally.
      artifact_names = sorted(artifact_names, key=_natural_sort_key)

      for i, name in enumerate(artifact_names):
        print(f"  [{i}] {name}")

      try:
        artifact_number_str = input(
            "\n> Enter artifact # to download (or press Enter to cancel): "
        )
        if not artifact_number_str:
          return
        artifact_number = int(artifact_number_str)
        if not 0 <= artifact_number < len(uris):
          print("Invalid artifact number.")
          return
        selected_name = artifact_names[artifact_number]
        default_basename = (
            f"{_TRAINING_JOB_ID.value}_{selected_name}.chkpt".replace(
                ".chkpt.chkpt", ".chkpt"
            )
        )
        default_full_path = os.path.join(
            tempfile.gettempdir(),
            "grod",
            default_basename,
        )
        file_name = input(
            f"> Save artifact as (default: {default_full_path}): "
        )
        file_name = _resolve_download_path(file_name, default_full_path)
        if os.path.exists(file_name):
          overwrite = input(f"> File '{file_name}' exists. Overwrite? (y/n): ")
          if overwrite.lower() != "y":
            print("Download cancelled.")
            return file_name
        _download_url_to_file(uri_from_name[selected_name], file_name)
        return file_name
      except ValueError:
        print("Invalid input. Please enter a number.")
        return
      except KeyboardInterrupt:
        print("\nDownload cancelled.")
        return

  def handle_download_artifact_id(
      self, artifact_id_override: str | None = None
  ) -> str | None:
    """Handles the download commands."""
    artifact_id = artifact_id_override or _ARTIFACT_ID.value
    body = copy.deepcopy(self._base_request_body)
    body |= {
        "artifact_id": artifact_id,
        "tracer": time.time_ns(),
    }
    response = self._service.orchestrator().loadArtifact(body=body).execute()
    if self._has_error(response):
      return None
    artifact = response.get("artifact")
    if not artifact:
      print("No artifact found.")
      return
    uri = artifact.get("uri")
    if not uri:
      print(f"URI is not specified for artifact: {artifact_id}.")
      return

    container_dir = os.path.join(tempfile.gettempdir(), "grod")
    default_basename = f"{artifact_id}.tar"
    default_full_path = os.path.join(container_dir, default_basename)
    filename = input(f"\n> Save artifact as (default: {default_full_path}): ")
    print(f"Filename: {filename}")
    filename = _resolve_download_path(filename, default_full_path)
    _download_url_to_file(uri, filename)

    if "docker" in artifact_id:  # pyrefly: ignore[not-iterable]
      load_docker_image = input(
          "\n> This artifact appears to be a docker image. Load it? (y/n): "
      )
      if load_docker_image.lower() == "y":
        try:
          print("\nLoading docker image...")
          result = subprocess.run(
              ["docker", "load", "-i", filename],
              capture_output=True,
              check=True,
              text=True,
          )
          print(result.stdout)
        except subprocess.CalledProcessError as e:
          print(f"\n[ERROR] Failed to load docker image: {e.stderr}")
    return filename

  def parse_flag(self, command: str) -> None:
    """Parses command flags."""
    if not _API_KEY_SAFARI.get_optional_value():
      raise ValueError("API key is required.")

    _strip_whitespace_from_flags()

    match command:
      case "train":
        if not _TRAINING_RECIPE.value:
          raise ValueError("Training recipe is required.")
        if not _TASK_ID.value:
          raise ValueError("Task id is required.")
        if not _ROBOT_ID.value:
          print("No Robot id is specified. Using data from all robots...")
        if not _START_DATE.value:
          raise ValueError("Start date is required.")
        if not _is_valid_date(_START_DATE.value):
          raise ValueError(
              "Start date is not in the correct format YYYYMMDD. Got:"
              f" {_START_DATE.value}"
          )
        if not _END_DATE.value:
          raise ValueError("End date is required.")
        if not _is_valid_date(_END_DATE.value):
          raise ValueError(
              "End date is not in the correct format YYYYMMDD. Got:"
              f" {_END_DATE.value}"
          )
        if not _is_valid_start_end_date_pair(
            _START_DATE.value, _END_DATE.value
        ):
          raise ValueError(
              "Start date must be before or equal to end date."
              f" Start date: {_START_DATE.value} End date: {_END_DATE.value}"
          )
        if _MAX_EPISODES.value is not None and _MAX_EPISODES.value <= 0:
          raise ValueError(
              "Max episodes must be a positive integer. Got:"
              f" {_MAX_EPISODES.value}"
          )
        if _TRAINING_RECIPE.value in (
            "gemini_robotics_on_device_v1",
            "gemini_robotics_on_device_v2",
        ):
          if not _PROPRIOCEPTION_KEYS.value:
            raise ValueError(
                "proprioception_keys is required for the"
                f" {_TRAINING_RECIPE.value} training recipe. Set"
                " --proprioception_keys to a subset of the proprioceptive"
                " observation keys logged by EpisodicLogger."
            )
        is_v2 = _TRAINING_RECIPE.value == "gemini_robotics_on_device_v2"
        if is_v2:
          if flags.FLAGS["checkpoint_type"].present:
            raise ValueError(
                "--checkpoint_type is not supported for the"
                " gemini_robotics_on_device_v2 recipe. Use --embodiment"
                " instead to specify the robot embodiment."
            )
          if not _EMBODIMENT.value:
            raise ValueError(
                "--embodiment is required for the gemini_robotics_on_device_v2"
                " recipe. Must be one of: "
                + ", ".join(flags.FLAGS["embodiment"].parser.enum_values)  # pyrefly: ignore[missing-attribute]
            )
        elif _EMBODIMENT.value is not None:
          raise ValueError(
              "--embodiment is only supported for the"
              " gemini_robotics_on_device_v2 recipe."
          )
        self.handle_train()
      case "status":
        if not _TRAINING_JOB_ID.value:
          raise ValueError("Training job id is required.")
        self.handle_status()
      case "serve":
        checkpoint_sources = [
            bool(_MODEL_CHECKPOINT_PATH.value),
            bool(_TRAINING_JOB_ID.value),
            bool(_ARTIFACT_ID.value),
        ]
        if sum(checkpoint_sources) > 1:
          raise ValueError(
              "Only one of --model_checkpoint_path, --training_job_id, or "
              "--artifact_id can be specified for serve."
          )
        if _ARTIFACT_ID.value and not _ARTIFACT_ID_REGEX.fullmatch(
            _ARTIFACT_ID.value
        ):
          raise ValueError(
              "Invalid artifact_id. Must start with alphanumeric, contain only "
              "alphanumeric characters, underscores, or hyphens, and be 2-64 "
              f"characters long. Got: {_ARTIFACT_ID.value}"
          )
        support_training_recipes = [
            "gemini_robotics_v1",
            "gemini_robotics_on_device_v1",
            "gemini_robotics_on_device_v2",
        ]
        if _TRAINING_RECIPE.value not in support_training_recipes:
          raise ValueError(
              "Serving is only supported for training recipe:"
              f" {support_training_recipes}. Got: {_TRAINING_RECIPE.value}"
          )
        if _TRAINING_RECIPE.value == "gemini_robotics_v1":
          if not _TRAINING_JOB_ID.value:
            raise ValueError("Training job id is required.")
          if not _MODEL_CHECKPOINT_NUMBER.value:
            raise ValueError("Model checkpoint number is required.")
          if _MODEL_CHECKPOINT_NUMBER.value < 0:
            raise ValueError(
                "Model checkpoint number must be positive non-zero number. Got:"
                f" {_MODEL_CHECKPOINT_NUMBER.value}"
            )
        elif _TRAINING_RECIPE.value in (
            "gemini_robotics_on_device_v1",
            "gemini_robotics_on_device_v2",
        ):
          if _MODEL_CHECKPOINT_NUMBER.value:
            raise ValueError(
                "Model checkpoint number is not supported for training recipe:"
                f" {_TRAINING_RECIPE.value}"
            )
        self.handle_serve()
      case "list":
        self.handle_list_training_jobs()
      case "list_serve":
        self.handle_list_serving_jobs()
      case "data_stats":
        self.handle_data_stats()
      case "download":
        if _TRAINING_JOB_ID.value:
          self.handle_download_training_artifacts()
        elif _ARTIFACT_ID.value:
          if not _ARTIFACT_ID_REGEX.fullmatch(_ARTIFACT_ID.value):
            raise ValueError(
                "Invalid artifact_id. Must start with alphanumeric, contain "
                "only alphanumeric characters, underscores, or hyphens, and "
                f"be 2-64 characters long. Got: {_ARTIFACT_ID.value}"
            )
          self.handle_download_artifact_id()
        else:
          raise ValueError(
              "Download command requires either training_job_id or artifact_id."
          )
      case "upload_data":
        if not _UPLOAD_DATA_ROBOT_ID.value:
          raise ValueError("Upload data robot id is required.")
        if not _UPLOAD_DATA_DIRECTORY.value:
          raise ValueError("Upload data directory is required.")
        self.handle_upload_data()
      case _:
        show_help()


def _print_responsive_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> None:
  """Prints a table with column widths that adapt to content."""
  if not rows and not headers:
    return
  num_columns = len(headers)
  col_widths = [len(h) for h in headers]
  for row in rows:
    for i, cell in enumerate(row):
      col_widths[i] = max(col_widths[i], len(str(cell)))

  separator = "  "
  terminal_width = shutil.get_terminal_size((120, 24)).columns
  min_widths = [max(len(h), 10) for h in headers]
  for i, h in enumerate(headers):
    if "id" in h.lower():
      min_widths[i] = col_widths[i]

  total_width = sum(col_widths) + len(separator) * (num_columns - 1)
  while total_width > terminal_width:
    shrinkable = [
        i for i in range(num_columns) if col_widths[i] > min_widths[i]
    ]
    if not shrinkable:
      break
    widest_idx = max(shrinkable, key=lambda i: col_widths[i])
    col_widths[widest_idx] -= 1
    total_width = sum(col_widths) + len(separator) * (num_columns - 1)

  def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
      return text
    return text[: width - 3] + "..." if width >= 4 else text[:width]

  def _print_line(items, widths, pad_last=True):
    parts = []
    for i, item in enumerate(items):
      cell = _truncate(str(item), widths[i])
      if i < len(items) - 1 or pad_last:
        cell = f"{cell:<{widths[i]}}"
      parts.append(cell)
    print(separator.join(parts))

  def _print_hr(widths):
    total = sum(widths) + len(separator) * (num_columns - 1)
    print("-" * total)

  _print_hr(col_widths)
  _print_line(headers, col_widths, pad_last=False)
  _print_hr(col_widths)
  for row in rows:
    _print_line(row, col_widths, pad_last=False)


def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
  """A reporthook for urlretrieve to print a progress bar."""
  downloaded = block_num * block_size
  if total_size > 0:
    percent = min(100, 100 * downloaded / total_size)
    bar = "█" * int(percent / 2)
    sys.stdout.write(f"\r|{bar:<50}| {percent:.1f}%")
    sys.stdout.flush()
  else:
    # Total size not known.
    sys.stdout.write(f"\rDownloaded {downloaded / (1024*1024):.2f} MB")
    sys.stdout.flush()


def _download_url_to_file(url: str, filename: str) -> None:
  """Downloads content from a URL and saves it to a file."""
  try:
    dirname = os.path.dirname(filename)
    if dirname:
      os.makedirs(dirname, exist_ok=True)
    print(f"\nDownloading artifact to {filename} ...")
    urllib.request.urlretrieve(url, filename, reporthook=_reporthook)
    print()  # New line after progress bar.
    print("Download complete!")
  except urllib.error.URLError as e:
    sys.stderr.write(f"\n[ERROR] Error downloading artifact {url}: {e}\n")
    sys.exit(1)


def _resolve_download_path(
    user_input_path: str | None, default_full_path: str
) -> str:
  """Resolves and validates a download destination path.

  Handles tilde expansion and directory paths by appending the basename of
  the default_full_path.

  Args:
    user_input_path: The path provided by the user. If None or empty, returns
      default_full_path.
    default_full_path: The full path to use if user_input_path is empty or if
      user_input_path is a directory.

  Returns:
    Absolute path string.
  """
  # Handle empty input by using the default full path.
  if not user_input_path:
    return default_full_path

  # Expand ~ to user's home directory.
  resolved_path = pathlib.Path(user_input_path).expanduser()

  # Check if path is an existing directory.
  if resolved_path.is_dir():
    # Append the basename of the default file path to the directory.
    default_basename = os.path.basename(default_full_path)
    resolved_path = resolved_path / default_basename

  # Return as string for compatibility with other libraries (e.g., urllib).
  return str(resolved_path)


def _format_date(date_str: str | None) -> str:
  """Normalizes a date string to YYYY-MM-DD for display."""
  if not date_str:
    return str(date_str)
  s = str(date_str)
  if len(s) == 8 and s.isdigit():
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"
  return s


def _handle_http_error(e: googleapiclient.errors.HttpError) -> None:
  """Formats and prints googleapiclient HttpError cleanly to stderr."""
  resp = getattr(e, "resp", None)
  status_code = (
      getattr(resp, "status", None) or "Unknown"
      if resp is not None
      else "Unknown"
  )
  reason = (
      getattr(resp, "reason", None) or "HTTP Error"
      if resp is not None
      else "HTTP Error"
  )

  message = str(e)
  content = getattr(e, "content", None)
  if content:
    try:
      match content:
        case bytes():
          content_str = content.decode("utf-8")
        case str():
          content_str = content
        case _:
          content_str = str(content)
      content_json = json.loads(content_str)
      if isinstance(content_json, dict) and "error" in content_json:
        err = content_json["error"]
        if isinstance(err, dict):
          err_msg = err.get("message")
          if err_msg:
            message = str(err_msg)
          err_status = err.get("status")
          if err_status:
            reason = str(err_status)
        elif isinstance(err, str) and err:
          message = err
    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
    ):
      pass
  sys.stderr.write(
      f"\n[ERROR] API request failed (HTTP {status_code} - {reason}):"
      f" {message}\n"
  )


def _create_parser() -> argparse_flags.ArgumentParser:
  """Creates the argument parser."""
  parser = argparse_flags.ArgumentParser(
      description=_HELP_STRING,
      formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument(
      "command", nargs="?", choices=_COMMANDS_LIST, help="Command to run"
  )
  return parser


_PARSER = _create_parser()


def show_help() -> None:
  """Shows the help message."""
  _PARSER.print_help()


def cli_main() -> None:
  """The main function for the CLI."""
  app.run(main, flags_parser=lambda argv: _PARSER.parse_args(argv[1:]))


def main(args: argparse.Namespace) -> None:

  if not args.command or args.command == "help":
    show_help()
    return

  if args.command == "version":
    print(f"Version: {_version.__version__}")
    return

  command = args.command
  flywheel_cli = FlywheelCli()
  try:
    flywheel_cli.parse_flag(command)
  except googleapiclient.errors.HttpError as e:
    _handle_http_error(e)
    sys.exit(1)


if __name__ == "__main__":
  cli_main()
