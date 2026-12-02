// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SAFARI_LOGGING_CC_MCAP_WRITE_OP_H_
#define SAFARI_LOGGING_CC_MCAP_WRITE_OP_H_

#include <cstdint>
#include <string>
#include <vector>

#include <google/protobuf/descriptor.h>

namespace safari::logging {

// Default MCAP chunk size (8 MiB), matching python/constants.py.
constexpr uint64_t kDefaultMcapChunkSizeBytes = 8 * 1024 * 1024;

// Pre-serialized schema metadata for arbitrary protobuf messages from Python.
struct TopicSchema {
  std::string schema_name;
  std::string serialized_descriptor_set;
};

// This struct is used to encapsulate the information required to write a
// message to an MCAP file.
struct McapWriteOp {
  // The unique identifier for the episode.
  std::string episode_uuid;
  // Serialized protobuf message bytes.
  std::string serialized_message;
  // The message descriptor of the serialized proto message (used by C++ callers
  // when topic_schema is nullptr).
  const google::protobuf::Descriptor* descriptor = nullptr;
  // Optional pre-serialized schema metadata (used by Python bytes callers when
  // descriptor is nullptr).
  const TopicSchema* topic_schema = nullptr;
  // Topic to write the message to.
  std::string topic;
  // Observation timestamp of the raw data in nanoseconds.
  // This is important for ordering the data in SSOT.
  int64_t publish_time_ns = 0;
  // Log timestamp of the raw data in nanoseconds.
  int64_t log_time_ns = 0;
  // If true, writing this message never rolls the file over to a new shard,
  // even if it would exceed `McapFileConfig::file_shard_size_limit_bytes`.
  // Used for the session proto so that a single MCAP file contains the full
  // episode instead of rolling over just to write the session.
  bool exempt_from_shard_size_limit = false;
};

// Configuration for creating an MCAP file.
struct McapFileConfig {
  // The output directory for the MCAP files.
  // The files will be written to a subdirectory of this directory.
  std::string output_dir;
  // The prefix of the filename to use for each MCAP file.
  std::string filename_prefix;
  // The topic to use when writing the file metadata proto.
  std::string file_metadata_topic;
  // The agent id to use when writing the file metadata proto.
  std::string agent_id;
  // The maximum size of a single MCAP file in bytes.
  // If a message is larger than this size, it will be written to a new file.
  // If <= 0, no shard size limit is enforced.
  int64_t file_shard_size_limit_bytes = 0;
  // Target uncompressed MCAP chunk size in bytes before Zstd compression.
  uint64_t mcap_chunk_size_bytes = kDefaultMcapChunkSizeBytes;
  // If true, names files "{prefix}-shard{N}.mcap" in tmp/ and final directory.
  bool use_hyphen_shard_naming = false;
  // Initial topics configured for the logger session/file, included in
  // FileMetadata.stream_coverages.
  std::vector<std::string> initial_topics;
};

}  // namespace safari::logging

#endif  // SAFARI_LOGGING_CC_MCAP_WRITE_OP_H_
