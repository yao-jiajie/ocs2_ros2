#pragma once

#include <functional>
#include <string>

#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

struct OptimizedBasePlacement {
  bool success = false;
  Eigen::Vector3d basePose = Eigen::Vector3d::Zero();
  scalar_t manipulability = 0.0;
  scalar_t radialDistance = 0.0;
  scalar_t compositeScore = 0.0;
  scalar_t quality = 0.0;
  scalar_t estimatedMotionTime = 0.0;
  std::string errorReason;
  std::vector<std::string> armJointNames;
  vector_t armGoal;
  vector_t preparationPosture;
  std::string torsoHypothesis;
};

/** ROS-independent, non-blocking boundary used by the reference manager. */
class BasePlacementOptimizerInterface {
 public:
  using Completion = std::function<void(OptimizedBasePlacement)>;

  virtual ~BasePlacementOptimizerInterface() = default;
  virtual bool request(const MobileManipulatorTarget& target, Completion completion,
                       std::string& rejectionReason) = 0;
};

}  // namespace ocs2::mobile_manipulator
