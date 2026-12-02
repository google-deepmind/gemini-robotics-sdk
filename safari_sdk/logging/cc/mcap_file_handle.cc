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

#include "safari_sdk/logging/cc/mcap_file_handle.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <memory>
#include <queue>
#include <string>
#include <system_error>  // NOLINT
#include <utility>

#include <google/protobuf/descriptor.pb.h>
#include <absl/base/attributes.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/log/log.h>
#include <absl/memory/memory.h>
#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/string_view.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <mcap/errors.hpp>
#include <mcap/types.hpp>
#include <mcap/writer.hpp>
#include <google/protobuf/descriptor.h>
#include "safari_sdk/logging/cc/mcap_write_op.h"
#include "safari_sdk/protos/logging/metadata.pb.h"

namespace safari::logging {
namespace {
// Helper function to get the file descriptor set for a given message
// descriptor.
std::string GetFileDescriptorSetString(
    const google::protobuf::Descriptor* msg_descriptor) {
  google::protobuf::FileDescriptorSet descriptor_set;
  const google::protobuf::FileDescriptor* file_descriptor = msg_descriptor->file();

  std::queue<const google::protobuf::FileDescriptor*> files_to_add;
  files_to_add.push(file_descriptor);
  absl::flat_hash_set<const google::protobuf::FileDescriptor*> added_files;
  added_files.insert(file_descriptor);

  while (!files_to_add.empty()) {
    const google::protobuf::FileDescriptor* current_file = files_to_add.front();
    files_to_add.pop();
    current_file->CopyTo(descriptor_set.add_file());

    for (int i = 0; i < current_file->dependency_count(); ++i) {
      const google::protobuf::FileDescriptor* dep = current_file->dependency(i);
      if (added_files.find(dep) == added_files.end()) {
        files_to_add.push(dep);
        added_files.insert(dep);
      }
    }
  }
  return descriptor_set.SerializeAsString();
}

// Helper function to create a directory if it does not exist.
absl::Status CreateDirectoryIfNotExist(absl::string_view directory) {
  std::error_code error_code;
  if (!std::filesystem::exists(directory)) {
    VLOG(1) << "Creating directory: " << directory;
    std::filesystem::create_directories(directory, error_code);
  }
  if (error_code) {
    return absl::InternalError(absl::StrCat(
        "Failed to create directory '", directory, "': ", error_code.message(),
        " (error code ", error_code.value(), ")"));
  }
  return absl::OkStatus();
}
}  // namespace

std::string GetFinalDirectory(absl::string_view output_dir) {
  absl::Time now = absl::Now();
  absl::TimeZone tz = absl::LocalTimeZone();
  std::string year = absl::FormatTime("%Y", now, tz);
  std::string month = absl::FormatTime("%m", now, tz);
  std::string day = absl::FormatTime("%d", now, tz);

  // Create the final directory for the file.
  std::string final_dir =
      absl::StrCat(output_dir, "/", year, "/", month, "/", day);
  return final_dir;
}

absl::StatusOr<std::unique_ptr<McapFileHandle>> McapFileHandle::Create(
    absl::string_view episode_uuid, int64_t start_nsec,
    const McapFileConfig* config ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  auto handle =
      absl::WrapUnique(new McapFileHandle(episode_uuid, start_nsec, config));
  absl::Status open_status = handle->OpenCurrentShardFile();
  if (!open_status.ok()) {
    return open_status;
  }
  return handle;
}

McapFileHandle::McapFileHandle(absl::string_view episode_uuid,
                               int64_t start_nsec, const McapFileConfig* config)
    : episode_uuid_(episode_uuid), config_(config) {
  segments_builder_.Reset(start_nsec, config_->initial_topics);
}

McapFileHandle::~McapFileHandle() { FinalizeAndCloseCurrentShard(); }

absl::Status McapFileHandle::OpenCurrentShardFile() {
  // Create a temporary file path to write to.
  std::string tmp_dir = absl::StrCat(config_->output_dir, "/tmp/");
  absl::Status status = CreateDirectoryIfNotExist(tmp_dir);
  if (!status.ok()) {
    return absl::InternalError(
        absl::StrCat("Failed to create directory: ", tmp_dir,
                     " with status: ", status.message()));
  }
  if (config_->use_hyphen_shard_naming) {
    absl::string_view prefix = episode_uuid_.empty()
                                   ? absl::string_view(config_->filename_prefix)
                                   : absl::string_view(episode_uuid_);
    filename_ = absl::StrCat(prefix, "-shard", shard_index_, ".mcap");
  } else {
    filename_ = absl::StrCat(config_->filename_prefix, "_", episode_uuid_,
                             "_shard", shard_index_, ".mcap.tmp");
  }

  tmp_file_path_ = absl::StrCat(tmp_dir, filename_);

  // Create a writer for the MCAP file.
  auto writer = std::make_unique<mcap::McapWriter>();
  mcap::McapWriterOptions writer_options("");
  if (config_->mcap_chunk_size_bytes > 0) {
    writer_options.chunkSize = config_->mcap_chunk_size_bytes;
  }
  mcap::Status open_status = writer->open(tmp_file_path_, writer_options);
  if (!open_status.ok()) {
    return absl::InternalError(
        absl::StrCat("Failed to open MCAP file: ", tmp_file_path_,
                     " with status: ", open_status.message));
  }
  writer_ = std::move(writer);
  return absl::OkStatus();
}

void McapFileHandle::FinalizeAndCloseCurrentShard() {
  if (writer_ == nullptr) {
    return;
  }
  // Create the file metadata proto and write it to the MCAP file before
  // closing the writer and the file.
  CreateFileMetadataProto();

  // Destroy the flat hash map first before the writer destroys the channels.
  // The map stores channel ids which are owned by the writer.
  topic_to_channel_id_map_.clear();

  // Closes the writer, flushing any pending messages to the file, and moves
  // the file to the final location.
  Close();
  writer_.reset();
}

absl::Status McapFileHandle::RolloverShard() {
  FinalizeAndCloseCurrentShard();
  total_messages_size_bytes_ = 0;
  next_sequence_number_ = 0;
  shard_index_ += 1;
  return OpenCurrentShardFile();
}

mcap::ChannelId McapFileHandle::RegisterSchemaAndChannels(
    const McapWriteOp& op) {
  std::string schema_name;
  std::string schema_data;
  if (op.descriptor != nullptr) {
    schema_name = op.descriptor->full_name();
    schema_data = GetFileDescriptorSetString(op.descriptor);
  } else if (op.topic_schema != nullptr) {
    schema_name = op.topic_schema->schema_name;
    schema_data = op.topic_schema->serialized_descriptor_set;
  }
  mcap::Schema schema(schema_name, "protobuf", schema_data);

  writer_->addSchema(schema);

  // Create a channel for the topic.
  mcap::Channel channel(op.topic, "protobuf", schema.id);
  writer_->addChannel(channel);
  // Channel must be added to the writer before we can get the channel id.
  topic_to_channel_id_map_[op.topic] = channel.id;

  return channel.id;
}

void McapFileHandle::CreateFileMetadataProto() {
  safari_sdk::protos::logging::FileMetadata file_metadata;
  file_metadata.set_agent_id(config_->agent_id);

  const int64_t metadata_publish_time_ns =
      segments_builder_.next_stop_timestamp_ns();
  for (safari_sdk::protos::logging::KeyRange& key_range : segments_builder_.Cut()) {
    *file_metadata.add_stream_coverages() = std::move(key_range);
  }

  McapWriteOp write_op = {
      .serialized_message = file_metadata.SerializeAsString(),
      .descriptor = safari_sdk::protos::logging::FileMetadata::descriptor(),
      .topic = config_->file_metadata_topic,
      .publish_time_ns = metadata_publish_time_ns,
      .log_time_ns = metadata_publish_time_ns,
  };
  absl::Status status = WriteMessage(write_op);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to write file metadata to MCAP file: " << filename_
               << " with status: " << status;
  }
}

void McapFileHandle::Close() {
  if (writer_ != nullptr) {
    writer_->close();
  }

  // Create the final directory for the file.
  std::string final_dir = GetFinalDirectory(config_->output_dir);
  absl::Status status = CreateDirectoryIfNotExist(final_dir);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to create directory: " << final_dir
               << " with status: " << status;
    return;
  }

  std::error_code error_code;
  // Move the file to the final location.
  std::filesystem::path final_filename(filename_);
  if (final_filename.extension() == ".tmp") {
    final_filename.replace_extension();  // Removes .tmp
  }
  std::string final_file_path =
      std::filesystem::path(final_dir) / final_filename;
  // Never replace an existing final file. This happens if a file handle for
  // the same episode and shard was already closed earlier (e.g. the episode was
  // finalized and then written to again). Replacing the earlier file would
  // silently drop its data, so keep the new data in the temporary file instead.
  if (std::filesystem::exists(final_file_path, error_code)) {
    LOG(ERROR) << "Final file already exists: " << final_file_path
               << ". Not replacing it; the new data is kept in: "
               << tmp_file_path_;
    return;
  }
  if (error_code) {
    LOG(ERROR) << "Failed to check whether final file exists: "
               << final_file_path << " with status: " << error_code.message()
               << " (error code: " << error_code.value()
               << "). Keeping the data in: " << tmp_file_path_;
    return;
  }
  std::filesystem::rename(tmp_file_path_, final_file_path, error_code);
  if (error_code) {
    LOG(ERROR) << "Failed to move file: " << tmp_file_path_
               << " to final location: " << final_file_path
               << " with status: " << error_code.message()
               << " (error code: " << error_code.value() << ")";
    return;
  }

  // Create a mask to remove write permissions for all users.
  std::filesystem::perms current_perms =
      std::filesystem::status(final_file_path).permissions();
  std::filesystem::perms new_perms =
      current_perms & ~(std::filesystem::perms::owner_write |
                        std::filesystem::perms::group_write |
                        std::filesystem::perms::others_write);

  // Set new permissions
  if (new_perms != current_perms) {
    std::filesystem::permissions(final_file_path, new_perms, error_code);
  }
  if (error_code) {
    LOG(ERROR) << "Failed to set permissions for file: " << final_file_path
               << " with status: " << error_code.message()
               << " (error code: " << error_code.value() << ")";
  }
}

absl::Status McapFileHandle::WriteMessage(const McapWriteOp& op) {
  if (writer_ == nullptr) {
    return absl::InternalError(
        absl::StrCat("Failed to write message to MCAP file ", filename_,
                     ": The Mcap writer for file is null."));
  }

  if (op.descriptor == nullptr && op.topic_schema == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("McapWriteOp for topic ", op.topic,
                     " has neither google::protobuf::Descriptor nor TopicSchema."));
  }

  // Automatically roll over to a new shard file if adding this non-metadata,
  // non-exempt message would exceed `file_shard_size_limit_bytes` on a
  // non-empty shard.
  const int64_t msg_size = static_cast<int64_t>(op.serialized_message.size());
  if (op.topic != config_->file_metadata_topic &&
      !op.exempt_from_shard_size_limit &&
      config_->file_shard_size_limit_bytes > 0) {
    if (msg_size > config_->file_shard_size_limit_bytes) {
      LOG(WARNING) << "Writing message with size=" << msg_size
                   << " which is greater than the file_shard_size_limit_bytes: "
                   << config_->file_shard_size_limit_bytes
                   << " for episode: " << episode_uuid_;
    }
    if (total_messages_size_bytes_ > 0 &&
        total_messages_size_bytes_ + msg_size >
            config_->file_shard_size_limit_bytes) {
      absl::Status rollover_status = RolloverShard();
      if (!rollover_status.ok()) {
        return rollover_status;
      }
    }
  }

  mcap::ChannelId channel_id;
  // Find the corresponding channel id for the topic.
  // If the topic is not found, register the schema and corresponding channel.
  auto it = topic_to_channel_id_map_.find(op.topic);
  if (it == topic_to_channel_id_map_.end()) {
    channel_id = RegisterSchemaAndChannels(op);
  } else {
    channel_id = it->second;
  }

  // Create a message for the channel.
  mcap::Message msg;
  // Must be initialized because this is not done so by default in the MCAP
  // implementation.
  msg.sequence = next_sequence_number_++;
  msg.channelId = channel_id;
  msg.publishTime = op.publish_time_ns;
  msg.logTime = op.log_time_ns;
  msg.data = reinterpret_cast<const std::byte*>(op.serialized_message.data());
  msg.dataSize = op.serialized_message.size();

  // Write the message to the MCAP file.
  mcap::Status write_status = writer_->write(msg);
  if (!write_status.ok()) {
    return absl::InternalError(
        absl::StrCat("Failed to write message to MCAP file: ", filename_,
                     " with status: ", write_status.message,
                     " for topic: ", op.topic, " with channel id: ", channel_id,
                     " and publish time: ", op.publish_time_ns));
  }

  if (op.topic != config_->file_metadata_topic) {
    segments_builder_.Observe(op.topic, op.publish_time_ns);
  }

  // Update the file size.
  total_messages_size_bytes_ += msg.dataSize;

  VLOG(1) << "Wrote message to MCAP file: " << filename_
          << " for topic: " << op.topic
          << " with sequence number: " << msg.sequence
          << " with channel id: " << msg.channelId
          << " and log time: " << msg.logTime
          << " and publish time: " << msg.publishTime
          << " with size: " << msg.dataSize;

  return absl::OkStatus();
}

void McapFileHandle::UpdateStopTimeNs(int64_t stop_time_ns) {
  segments_builder_.AdvanceMaxToStopTime(stop_time_ns);
}

int64_t McapFileHandle::total_messages_size_bytes() const {
  return total_messages_size_bytes_;
}

int64_t McapFileHandle::shard_index() const { return shard_index_; }

}  // namespace safari::logging
