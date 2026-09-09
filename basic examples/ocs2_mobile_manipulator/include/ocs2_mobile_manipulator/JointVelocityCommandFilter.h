#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

#include "ocs2_mobile_manipulator/JointInputLimits.h"

namespace ocs2::mobile_manipulator {

/** Optional command-time acceleration guard for base and articulated inputs.
 *
 * Call once per physical command period with the last actually applied input.
 * Do not use inside an adaptive ODE controller callback: its evaluation times
 * are not successive actuator command times. An empty result means the hard
 * velocity/position bounds and configured acceleration bounds cannot all be satisfied;
 * the caller must handle that failure explicitly, not execute an unchecked input.
 */
class JointVelocityCommandFilter {
 public:
  JointVelocityCommandFilter(JointInputLimits limits, vector_t armAccelerationLimits)
      : JointVelocityCommandFilter(
            std::move(limits), std::move(armAccelerationLimits), vector_t{}) {}

  JointVelocityCommandFilter(JointInputLimits limits, vector_t armAccelerationLimits,
                             vector_t baseAccelerationLimits)
      : limits_(std::move(limits)),
        armAccelerationLimits_(std::move(armAccelerationLimits)),
        baseAccelerationLimits_(std::move(baseAccelerationLimits)) {
    if (limits_.armInputOffset < 0 || limits_.armStateOffset < 0 ||
        armAccelerationLimits_.size() != limits_.lowerPosition.size() ||
        !armAccelerationLimits_.allFinite() || (armAccelerationLimits_.array() <= 0.0).any() ||
        (baseAccelerationLimits_.size() != 0 &&
         baseAccelerationLimits_.size() != limits_.armInputOffset) ||
        !baseAccelerationLimits_.allFinite() || (baseAccelerationLimits_.array() <= 0.0).any() ||
        limits_.lowerPosition.size() != limits_.upperPosition.size() ||
        limits_.lowerInput.size() != limits_.upperInput.size() ||
        !limits_.lowerInput.allFinite() || !limits_.upperInput.allFinite() ||
        !limits_.lowerPosition.allFinite() || !limits_.upperPosition.allFinite() ||
        (limits_.lowerInput.array() > limits_.upperInput.array()).any() ||
        (limits_.lowerPosition.array() >= limits_.upperPosition.array()).any() ||
        !std::isfinite(limits_.boundaryGain) || limits_.boundaryGain <= 0.0 ||
        limits_.lowerInput.size() < limits_.armInputOffset + armAccelerationLimits_.size()) {
      throw std::invalid_argument("Joint command filter requires matching joint and acceleration bounds.");
    }
  }

  std::optional<vector_t> filter(const vector_t& state, const vector_t& proposed,
                                 const vector_t& previousApplied, scalar_t commandPeriod) const {
    if (!std::isfinite(commandPeriod) || commandPeriod <= 0.0 ||
        proposed.size() != limits_.lowerInput.size() || previousApplied.size() != proposed.size() ||
        state.size() < limits_.armStateOffset + armAccelerationLimits_.size() ||
        !state.allFinite() || !proposed.allFinite() || !previousApplied.allFinite()) return std::nullopt;

    vector_t command = limits_.limit(state, proposed);
    if (baseAccelerationLimits_.size() != 0) {
      const vector_t baseStep = commandPeriod * baseAccelerationLimits_;
      for (Eigen::Index inputIndex = 0; inputIndex < baseAccelerationLimits_.size(); ++inputIndex) {
        const scalar_t lower = std::max(
            limits_.lowerInput(inputIndex), previousApplied(inputIndex) - baseStep(inputIndex));
        const scalar_t upper = std::min(
            limits_.upperInput(inputIndex), previousApplied(inputIndex) + baseStep(inputIndex));
        if (lower > upper) return std::nullopt;
        command(inputIndex) = std::clamp(command(inputIndex), lower, upper);
      }
    }
    const auto offset = limits_.armInputOffset;
    const auto count = armAccelerationLimits_.size();
    const vector_t step = commandPeriod * armAccelerationLimits_;
    for (Eigen::Index j = 0; j < count; ++j) {
      const auto k = offset + j;
      const scalar_t q = state(limits_.armStateOffset + j);
      const scalar_t lowerDistance = limits_.lowerPosition(j) - q;
      const scalar_t upperDistance = limits_.upperPosition(j) - q;
      const scalar_t lower = std::max({limits_.lowerInput(k), limits_.boundaryGain * lowerDistance,
          lowerDistance / commandPeriod, previousApplied(k) - step(j)});
      const scalar_t upper = std::min({limits_.upperInput(k), limits_.boundaryGain * upperDistance,
          upperDistance / commandPeriod, previousApplied(k) + step(j)});
      if (lower > upper) return std::nullopt;
      command(k) = std::clamp(command(k), lower, upper);
    }
    return command;
  }

 private:
  JointInputLimits limits_;
  vector_t armAccelerationLimits_;
  vector_t baseAccelerationLimits_;
};

}  // namespace ocs2::mobile_manipulator
