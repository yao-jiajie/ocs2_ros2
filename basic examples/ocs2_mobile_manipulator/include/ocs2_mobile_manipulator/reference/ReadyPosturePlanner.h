#pragma once

#include <stdexcept>

#include <ocs2_core/Types.h>

namespace ocs2::mobile_manipulator {

class ReadyPosturePlanner {
 public:
  explicit ReadyPosturePlanner(vector_t readyPosture) : readyPosture_(std::move(readyPosture)) {
    if (readyPosture_.size() == 0 || !readyPosture_.allFinite()) {
      throw std::invalid_argument("Ready posture must be finite and non-empty.");
    }
  }

  const vector_t& plan() const { return readyPosture_; }

 private:
  vector_t readyPosture_;
};

}  // namespace ocs2::mobile_manipulator
