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

#include "safari_sdk/logging/cc/stream_log_writer.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <thread>  // NOLINT
#include <utility>

#include <absl/base/thread_annotations.h>
#include <absl/log/log.h>
#include <absl/memory/memory.h>
#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/string_view.h>
#include <absl/synchronization/mutex.h>
#include <absl/synchronization/notification.h>
#include <absl/time/time.h>
#include "safari_sdk/logging/cc/base_mcap_file_handle_factory.h"
#include "safari_sdk/logging/cc/mcap_file_handle.h"
#include "safari_sdk/logging/cc/mcap_file_handle_factory.h"
#include "safari_sdk/logging/cc/mcap_write_op.h"

namespace safari::logging {

namespace {
// Default timeout for waiting for the worker thread to finish, shorter than
// Python default value of Python version (2 minutes) as C++ implementation much
// faster.
constexpr absl::Duration kDefaultStopTimeout = absl::Seconds(30);
}  // namespace

absl::StatusOr<std::unique_ptr<StreamLogWriter>> StreamLogWriter::Create(
    StreamLogWriterConfig config) {
  if (config.mcap_file_config.output_dir.empty()) {
    return absl::InvalidArgumentError("Output directory is empty.");
  }
  if (config.mcap_file_config.file_metadata_topic.empty()) {
    return absl::InvalidArgumentError("File metadata topic is empty.");
  }
  config.mcap_file_config.use_hyphen_shard_naming = true;
  auto factory = std::make_unique<McapFileHandleFactory>();
  return absl::WrapUnique(
      new StreamLogWriter(std::move(config), std::move(factory)));
}

StreamLogWriter::StreamLogWriter(
    StreamLogWriterConfig config,
    std::unique_ptr<BaseMcapFileHandleFactory> file_handle_factory)
    : config_(std::move(config)),
      file_handle_factory_(std::move(file_handle_factory)) {}

StreamLogWriter::~StreamLogWriter() {
  StopAndFinalizeFile(/*stop_nsec=*/0, kDefaultStopTimeout).IgnoreError();
}

absl::Status StreamLogWriter::StartFile(absl::string_view output_file_prefix,
                                        int64_t start_nsec) {
  if (worker_thread_.joinable()) {
    StopAndFinalizeFile(start_nsec, kDefaultStopTimeout).IgnoreError();
  }

  {
    absl::MutexLock file_lock(file_mutex_);
    absl::StatusOr<std::unique_ptr<BaseMcapFileHandle>> handle =
        file_handle_factory_->Create(std::string(output_file_prefix),
                                     start_nsec, &config_.mcap_file_config);
    if (!handle.ok()) {
      return handle.status();
    }
    current_file_handle_ = std::move(*handle);
  }

  {
    absl::MutexLock lock(mu_);
    queue_.clear();
    topic_schemas_.clear();
    worker_status_ = absl::OkStatus();
    stop_requested_ = false;
    is_active_ = true;
  }

  worker_done_ = std::make_unique<absl::Notification>();
  worker_thread_ = std::thread(&StreamLogWriter::WorkerLoop, this);
  return absl::OkStatus();
}

absl::Status StreamLogWriter::RegisterChannel(
    absl::string_view topic, absl::string_view schema_name,
    absl::string_view serialized_descriptor_set) {
  absl::MutexLock lock(mu_);
  if (auto it = topic_schemas_.find(topic); it != topic_schemas_.end()) {
    if (it->second->schema_name != schema_name) {
      return absl::InvalidArgumentError(
          absl::StrCat("topic '", topic, "' has type ", it->second->schema_name,
                       ", cannot write a ", schema_name));
    }
    return absl::OkStatus();
  }
  auto schema = std::make_unique<TopicSchema>();
  schema->schema_name = std::string(schema_name);
  schema->serialized_descriptor_set = std::string(serialized_descriptor_set);
  topic_schemas_.emplace(std::string(topic), std::move(schema));
  return absl::OkStatus();
}

absl::Status StreamLogWriter::WriteSerializedMessage(
    absl::string_view topic, std::string serialized_message,
    int64_t publish_time_ns, int64_t log_time_ns) {
  absl::MutexLock lock(mu_);
  if (!worker_status_.ok()) {
    return absl::InternalError(absl::StrCat(
        "Log writer thread has failed. Cannot write new messages: ",
        worker_status_.message()));
  }
  if (!is_active_) {
    return absl::OkStatus();
  }

  auto it = topic_schemas_.find(topic);
  if (it == topic_schemas_.end()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Topic '", topic, "' must be registered before writing messages."));
  }
  const TopicSchema* schema_ptr = it->second.get();

  if (config_.max_queue_size > 0) {
    auto can_enqueue = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      return stop_requested_ || !worker_status_.ok() ||
             static_cast<int64_t>(queue_.size()) < config_.max_queue_size;
    };
    mu_.Await(absl::Condition(&can_enqueue));
    if (!worker_status_.ok()) {
      return absl::InternalError(absl::StrCat(
          "Log writer thread has failed. Cannot write new messages: ",
          worker_status_.message()));
    }
    if (stop_requested_ || !is_active_) {
      return absl::OkStatus();
    }
  }

  queue_.push_back(McapWriteOp{
      .serialized_message = std::move(serialized_message),
      .topic_schema = schema_ptr,
      .topic = std::string(topic),
      .publish_time_ns = publish_time_ns,
      .log_time_ns = log_time_ns,
  });
  return absl::OkStatus();
}

void StreamLogWriter::WorkerLoop() {
  std::deque<McapWriteOp> batch;
  while (true) {
    {
      auto has_work = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
        return stop_requested_ || !queue_.empty();
      };
      absl::MutexLock lock(mu_, absl::Condition(&has_work));
      if (stop_requested_ && queue_.empty()) {
        break;
      }
      if (!worker_status_.ok()) {
        queue_.clear();
        if (stop_requested_) {
          break;
        }
        continue;
      }
      batch.swap(queue_);
    }

    {
      absl::MutexLock file_lock(file_mutex_);
      for (const McapWriteOp& op : batch) {
        absl::Status st = ProcessWriteOp(op);
        if (!st.ok()) {
          absl::MutexLock lock(mu_);
          if (worker_status_.ok()) {
            worker_status_ = st;
          }
          break;
        }
      }
    }
    batch.clear();
  }
  if (worker_done_ != nullptr) {
    worker_done_->Notify();
  }
}

absl::Status StreamLogWriter::ProcessWriteOp(const McapWriteOp& op) {
  if (current_file_handle_ == nullptr) {
    return absl::OkStatus();
  }
  return current_file_handle_->WriteMessage(op);
}

absl::Status StreamLogWriter::StopAndFinalizeFile(int64_t stop_nsec,
                                                  absl::Duration timeout) {
  {
    absl::MutexLock lock(mu_);
    is_active_ = false;
    stop_requested_ = true;
  }

  bool joined = true;
  if (worker_thread_.joinable()) {
    if (worker_done_ != nullptr &&
        !worker_done_->WaitForNotificationWithTimeout(timeout)) {
      joined = false;
    } else {
      worker_thread_.join();
      worker_done_.reset();
    }
  }

  absl::Status recorded_status;
  {
    absl::MutexLock lock(mu_);
    recorded_status = worker_status_;
    worker_status_ = absl::OkStatus();
    queue_.clear();
  }

  if (joined) {
    absl::MutexLock file_lock(file_mutex_);
    if (current_file_handle_ != nullptr) {
      current_file_handle_->UpdateStopTimeNs(stop_nsec);
      current_file_handle_.reset();
    }
  }

  if (!recorded_status.ok()) {
    return absl::InternalError(
        absl::StrCat("Log writer thread failed with an exception: ",
                     recorded_status.message()));
  }
  if (!joined) {
    return absl::DeadlineExceededError(
        absl::StrCat("Failed to stop log writer thread within ",
                     absl::FormatDuration(timeout), "."));
  }
  return absl::OkStatus();
}

size_t StreamLogWriter::QueueSize() {
  absl::MutexLock lock(mu_);
  return queue_.size();
}

bool StreamLogWriter::HasActiveFileHandle() {
  absl::MutexLock file_lock(file_mutex_);
  return current_file_handle_ != nullptr;
}

void StreamLogWriter::InjectWorkerErrorForTesting(absl::Status status) {
  absl::MutexLock lock(mu_);
  worker_status_ = std::move(status);
}

}  // namespace safari::logging
