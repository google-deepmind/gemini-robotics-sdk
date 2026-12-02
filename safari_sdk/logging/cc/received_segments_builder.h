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

#ifndef SAFARI_LOGGING_CC_RECEIVED_SEGMENTS_BUILDER_H_
#define SAFARI_LOGGING_CC_RECEIVED_SEGMENTS_BUILDER_H_

#include <cstdint>
#include <string>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <absl/strings/string_view.h>
#include <absl/types/span.h>
#include "safari_sdk/protos/logging/metadata.pb.h"

namespace safari::logging {

// Generates per-shard stream_coverages (KeyRange protos) for continuous MCAP
// file logging by observing (topic, publish_time_ns) across shards.
class ReceivedSegmentsBuilder {
 public:
  ReceivedSegmentsBuilder() = default;

  // Resets state for a new continuous log file, optionally seeding
  // `initial_topics` at `start_nsec` (when `start_nsec > 0`).
  void Reset(int64_t start_nsec = 0,
             absl::Span<const std::string> initial_topics = {});

  // Observes a message on `topic` with publish timestamp `timestamp_ns`.
  void Observe(absl::string_view topic, int64_t timestamp_ns);

  // Ensures `max_` is at least `stop_nsec - 1` when finalizing a file at an
  // explicit `stop_nsec` (so `Cut()` produces `stop_nsec = max_ + 1`).
  void AdvanceMaxToStopTime(int64_t stop_nsec);

  // Generates received segments for the current file shard and updates
  // per-topic low watermarks to `max_ + 1` for the next shard.
  std::vector<safari_sdk::protos::logging::KeyRange> Cut();

  int64_t min_timestamp_ns() const { return min_; }
  int64_t max_timestamp_ns() const { return max_; }
  int64_t next_stop_timestamp_ns() const { return max_ > 0 ? max_ + 1 : min_; }

 private:
  // Per-topic low watermark on the current shard.
  absl::flat_hash_map<std::string, int64_t> batch_min_;
  // All-time min and max timestamp across shards of the current continuous file
  // to generate aligned and well-covered segments even with sparse streams.
  int64_t min_ = 0;
  int64_t max_ = 0;
};

}  // namespace safari::logging

#endif  // SAFARI_LOGGING_CC_RECEIVED_SEGMENTS_BUILDER_H_
