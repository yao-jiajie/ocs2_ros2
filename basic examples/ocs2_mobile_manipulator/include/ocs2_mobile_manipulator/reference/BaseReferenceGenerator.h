#pragma once

#include "ocs2_mobile_manipulator/reference/BasePlacementPlanner.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

struct BaseReference {
  double approach_x = 0.0;
  double approach_y = 0.0;
  double approach_yaw = 0.0;

  double manipulation_x = 0.0;
  double manipulation_y = 0.0;
  double manipulation_yaw = 0.0;

  Eigen::Vector3d approachPose() const {
    return {approach_x, approach_y, approach_yaw};
  }

  Eigen::Vector3d manipulationPose() const {
    return {manipulation_x, manipulation_y, manipulation_yaw};
  }
};

using ManipulationTarget = MobileManipulatorTarget;

/**
 * Generates staged planar base references without changing the EE-to-base
 * transform. The approach pose is chosen relative to the current planar base
 * pose so the approach waypoint stays on the current-base-to-manipulation
 * segment whenever there is enough separation.
 */
class BaseReferenceGenerator {
 public:
  explicit BaseReferenceGenerator(BasePlacementSettings settings);

  BaseReference generate(const ManipulationTarget& target,
                         const Eigen::Vector3d& currentBasePose) const;

 private:
  BasePlacementSettings settings_;
  BasePlacementPlanner placementPlanner_;
};

}  // namespace ocs2::mobile_manipulator
