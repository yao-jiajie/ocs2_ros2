#include "ocs2_mobile_manipulator/reference/EndEffectorReference.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ocs2::mobile_manipulator {

EndEffectorReference::EndEffectorReference(
    scalar_array_t sampleTimes, std::vector<EndEffectorPoseSamples> samples)
    : sampleTimes_(std::move(sampleTimes)), samples_(std::move(samples)) {
  if (sampleTimes_.empty() || samples_.empty()) {
    throw std::invalid_argument("EE references require both sample times and named pose samples.");
  }
  for (size_t i = 0; i < sampleTimes_.size(); ++i) {
    if (!std::isfinite(sampleTimes_[i]) || (i > 0 && sampleTimes_[i] <= sampleTimes_[i - 1])) {
      throw std::invalid_argument("EE reference times must be finite and strictly increasing.");
    }
  }
  std::unordered_set<std::string> frames;
  for (const auto& sample : samples_) {
    if (sample.frame.empty() || !frames.insert(sample.frame).second) {
      throw std::invalid_argument("EE reference frame names must be nonempty and unique.");
    }
    if (sample.poses.size() != sampleTimes_.size()) {
      throw std::invalid_argument("All EE references must use the complete shared time grid.");
    }
    for (const auto& pose : sample.poses) {
      if (!pose.matrix().allFinite()) {
        throw std::invalid_argument("EE reference poses must be finite.");
      }
    }
  }
}

Eigen::Isometry3d EndEffectorReference::evaluate(scalar_t time, size_t index) const {
  if (!std::isfinite(time)) {
    throw std::invalid_argument("EE reference query time must be finite.");
  }
  const auto& poses = samples_.at(index).poses;
  if (time <= sampleTimes_.front()) return poses.front();
  if (time >= sampleTimes_.back()) return poses.back();
  const size_t hi = std::upper_bound(sampleTimes_.begin(), sampleTimes_.end(), time) - sampleTimes_.begin();
  const double a = (time - sampleTimes_[hi - 1]) / (sampleTimes_[hi] - sampleTimes_[hi - 1]);
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = (1 - a) * poses[hi - 1].translation() + a * poses[hi].translation();
  pose.linear() = Eigen::Quaterniond(poses[hi - 1].linear())
                      .slerp(a, Eigen::Quaterniond(poses[hi].linear())).toRotationMatrix();
  return pose;
}

}  // namespace ocs2::mobile_manipulator
