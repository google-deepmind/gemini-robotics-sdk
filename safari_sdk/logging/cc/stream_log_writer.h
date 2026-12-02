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

#ifndef SAFARI_LOGGING_CC_STREAM_LOG_WRITER_H_
#define SAFARI_LOGGING_CC_STREAM_LOG_WRITER_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <thread>  // NOLINT

#include <absl/base/thread_annotations.h>
#include <absl/container/flat_hash_map.h>
#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <absl/strings/string_view.h>
#include <absl/synchronization/mutex.h>
#include <absl/synchronization/notification.h>
#include <absl/time/time.h>
#include "safari_sdk/logging/cc/base_mcap_file_handle_factory.h"
#include "safari_sdk/logging/cc/mcap_file_handle.h"
#include "safari_sdk/logging/cc/mcap_write_op.h"

namespace safari::logging {

// Configuration for creating a StreamLogWriter.
struct StreamLogWriterConfig {
  McapFileConfig mcap_file_config;
  // Maximum number of queued messages before WriteSerializedMessage applies
  // backpressure. 0 means unbounded.
  int64_t max_queue_size = 0;
};

// Single-worker asynchronous MCAP stream writer with consumer-side std::swap
// batch draining. Preserves strict FIFO message ordering across topics and
// performs all MCAP chunking, Zstd compression, CRC calculation, shard
// rotation, and FileMetadata finalization in C++ without holding the Python
// GIL.
class StreamLogWriter {
 public:
  static absl::StatusOr<std::unique_ptr<StreamLogWriter>> Create(
      StreamLogWriterConfig config);

  ~StreamLogWriter();

  StreamLogWriter(const StreamLogWriter&) = delete;
  StreamLogWriter& operator=(const StreamLogWriter&) = delete;

  // Resets state, creates shard 0 in tmp/, and starts the C++ background worker
  // thread.
  absl::Status StartFile(absl::string_view output_file_prefix,
                         int64_t start_nsec)
      ABSL_LOCKS_EXCLUDED(mu_, file_mutex_);

  // Registers a protobuf schema for a topic so McapFileHandle can write the
  // schema and channel into the current shard and any future rotated shards.
  absl::Status RegisterChannel(absl::string_view topic,
                               absl::string_view schema_name,
                               absl::string_view serialized_descriptor_set)
      ABSL_LOCKS_EXCLUDED(mu_);

  // Enqueues a pre-serialized protobuf message to be written by the background
  // worker thread. Thread-safe.
  absl::Status WriteSerializedMessage(absl::string_view topic,
                                      std::string serialized_message,
                                      int64_t publish_time_ns,
                                      int64_t log_time_ns)
      ABSL_LOCKS_EXCLUDED(mu_);

  // Flushes all queued messages, stops the worker thread (waiting up to
  // `timeout`), and always finalizes and closes the active MCAP file handle.
  absl::Status StopAndFinalizeFile(int64_t stop_nsec,
                                   absl::Duration timeout = absl::Minutes(2))
      ABSL_LOCKS_EXCLUDED(mu_, file_mutex_);

  // Returns the current number of queued messages waiting to be written.
  size_t QueueSize() ABSL_LOCKS_EXCLUDED(mu_);

  // Returns true if an active file handle is currently open.
  bool HasActiveFileHandle() ABSL_LOCKS_EXCLUDED(file_mutex_);

  // Returns the configured MCAP chunk size in bytes.
  uint64_t mcap_chunk_size_bytes() const {
    return config_.mcap_file_config.mcap_chunk_size_bytes;
  }

  int64_t max_queue_size() const { return config_.max_queue_size; }

  // Injects a worker failure status for testing error propagation and recovery.
  void InjectWorkerErrorForTesting(absl::Status status)
      ABSL_LOCKS_EXCLUDED(mu_);

 private:
  friend class StreamLogWriterTestPeer;

  StreamLogWriter(
      StreamLogWriterConfig config,
      std::unique_ptr<BaseMcapFileHandleFactory> file_handle_factory);

  void WorkerLoop() ABSL_LOCKS_EXCLUDED(mu_, file_mutex_);

  absl::Status ProcessWriteOp(const McapWriteOp& op)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(file_mutex_);

  StreamLogWriterConfig config_;
  std::unique_ptr<BaseMcapFileHandleFactory> file_handle_factory_;

  absl::Mutex mu_;
  std::deque<McapWriteOp> queue_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::unique_ptr<TopicSchema>> topic_schemas_
      ABSL_GUARDED_BY(mu_);
  bool is_active_ ABSL_GUARDED_BY(mu_) = false;
  bool stop_requested_ ABSL_GUARDED_BY(mu_) = false;
  absl::Status worker_status_ ABSL_GUARDED_BY(mu_) = absl::OkStatus();

  std::thread worker_thread_;
  std::unique_ptr<absl::Notification> worker_done_;

  absl::Mutex file_mutex_;
  std::unique_ptr<BaseMcapFileHandle> current_file_handle_
      ABSL_GUARDED_BY(file_mutex_);
};

}  // namespace safari::logging

#endif  // SAFARI_LOGGING_CC_STREAM_LOG_WRITER_H_
