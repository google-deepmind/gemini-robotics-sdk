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

#include "safari_sdk/logging/cc/received_segments_builder.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <absl/strings/string_view.h>
#include <absl/types/span.h>
#include "safari_sdk/protos/label.pb.h"
#include "safari_sdk/protos/logging/metadata.pb.h"

namespace safari::logging {

void ReceivedSegmentsBuilder::Reset(
    int64_t start_nsec, absl::Span<const std::string> initial_topics) {
  batch_min_.clear();
  min_ = start_nsec > 0 ? start_nsec : 0;
  max_ = 0;
  if (min_ > 0) {
    for (const std::string& topic : initial_topics) {
      batch_min_[topic] = min_;
    }
  }
}

void ReceivedSegmentsBuilder::Observe(absl::string_view topic,
                                      int64_t timestamp_ns) {
  if (timestamp_ns <= 0) {
    return;
  }
  if (min_ == 0) {
    min_ = timestamp_ns;
    max_ = timestamp_ns;
  } else {
    min_ = std::min(min_, timestamp_ns);
    max_ = std::max(max_, timestamp_ns);
  }
  int64_t& low = batch_min_[topic];
  if (low == 0) {
    // A new stream: assume we observed everything from the very beginning.
    low = min_;
  } else {
    low = std::min(low, timestamp_ns);
  }
}

void ReceivedSegmentsBuilder::AdvanceMaxToStopTime(int64_t stop_nsec) {
  if (stop_nsec > 0 && min_ > 0 && stop_nsec > min_) {
    max_ = std::max(max_, stop_nsec - 1);
  }
}

std::vector<safari_sdk::protos::logging::KeyRange> ReceivedSegmentsBuilder::Cut() {
  std::vector<safari_sdk::protos::logging::KeyRange> result;
  if (max_ <= 0) {
    return result;
  }
  result.reserve(batch_min_.size());
  for (auto& [topic, low] : batch_min_) {
    if (max_ >= low) {
      safari_sdk::protos::logging::KeyRange key_range;
      key_range.set_topic(topic);
      key_range.mutable_interval()->set_start_nsec(low);
      key_range.mutable_interval()->set_stop_nsec(max_ + 1);
      result.push_back(std::move(key_range));
      low = max_ + 1;
    }
  }
  return result;
}

}  // namespace safari::logging
