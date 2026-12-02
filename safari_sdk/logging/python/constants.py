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

"""Constants for logging."""


# Reserved topic names.
FILE_METADATA_TOPIC_NAME: str = '/file_metadata'
SESSION_TOPIC_NAME: str = '/session'
SYNC_TOPIC_NAME: str = '/sync'
TIMESTEP_TOPIC_NAME: str = '/timestep'
ACTION_TOPIC_NAME: str = '/action'
POLICY_EXTRA_TOPIC_NAME: str = '/policy_extra'
DEFAULT_FILE_SHARD_SIZE_LIMIT_BYTES: int = 1 * 1024 * 1024 * 1024
DEFAULT_MCAP_CHUNK_SIZE_BYTES: int = 8 * 1024 * 1024
DEFAULT_SINGLE_FILE_EPISODE_MAX_BYTES: int = 5 * 1024 * 1024 * 1024

# Session label keys for single-file episode mode.
SINGLE_FILE_EPISODE_FEATURE_GROUP_LABEL_KEY: str = (
    'single_file_episode_feature_group'
)
SINGLE_FILE_EPISODE_OVERFLOW_LABEL_KEY: str = 'single_file_episode_overflow'

# Key prefixes used for the episode dictionary and metadata spec keys.
OBSERVATION_KEY_PREFIX = 'observation'
ACTION_KEY_PREFIX = 'action'
STEP_TYPE_KEY = 'step_type'
REWARD_KEY = 'reward'
DISCOUNT_KEY = 'discount'
POLICY_EXTRA_PREFIX = 'extra/policy_extra'
# Prefer using `TASK_INSTRUCTION_KEY` ('task_instruction') over the legacy
# 'instruction' observation key.
TASK_INSTRUCTION_KEY = 'task_instruction'

# Key templates used for the episode dictionary and metadata spec keys.
OBSERVATION_KEY_TEMPLATE = 'observation/{}'
ACTION_KEY_TEMPLATE = 'action/{}'
REWARD_KEY_TEMPLATE = 'reward/{}'
DISCOUNT_KEY_TEMPLATE = 'discount/{}'
POLICY_EXTRA_KEY_TEMPLATE = 'extra/policy_extra/{}'

# Prefix for the mcap file name.
MCAP_FILE_NAME_PREFIX = 'episode'

# Minimum batch size for the episodic logger.
MIN_BATCH_SIZE = 2
# Default number of workers for the thread pool log writer.
DEFAULT_NUM_WORKERS = 3

# Keys for labels stored in the session.
NUMBER_OF_TIMESTEPS_LABEL_KEY = 'number_of_timesteps'
PROPRIOCEPTIVE_OBSERVATION_KEYS_LABEL_KEY = 'proprioceptive_observation_keys'
IMAGE_OBSERVATION_KEYS_LABEL_KEY = 'image_observation_keys'
