#pragma once

#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <ocs2_core/Types.h>

namespace ocs2::mobile_manipulator {

struct EndEffectorPoseSamples {
  std::string frame;
  std::vector<Eigen::Isometry3d> poses;
};

/** Named world-frame poses on one shared offline trajectory time grid. */
class EndEffectorReference {
 public:
  EndEffectorReference() = default;
  EndEffectorReference(scalar_array_t sampleTimes, std::vector<EndEffectorPoseSamples> samples);

  bool empty() const { return samples_.empty(); }
  size_t size() const { return samples_.size(); }
  const scalar_array_t& sampleTimes() const { return sampleTimes_; }
  const std::string& frame(size_t index) const { return samples_.at(index).frame; }
  Eigen::Isometry3d evaluate(scalar_t time, size_t index = 0) const;

 private:
  scalar_array_t sampleTimes_;
  std::vector<EndEffectorPoseSamples> samples_;
};

}  // namespace ocs2::mobile_manipulator
