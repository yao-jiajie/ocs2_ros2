#include "ocs2_mobile_manipulator/reference/BasePlacementPlanner.h"

#include <cmath>

namespace ocs2::mobile_manipulator {

BasePlacementResult BasePlacementPlanner::plan(const MobileManipulatorTarget& target) const {
  BasePlacementResult result;
  if (!settings_.activate) {
    return result;
  }

  if (settings_.mode == BasePlacementMode::OPTIMIZER && settings_.optimizerOverride) {
    const auto optimizedPose = settings_.optimizerOverride->get();
    if (optimizedPose.has_value()) {
      result.basePose = *optimizedPose;
      result.valid = result.basePose.allFinite();
      return result;
    }
  }

  if (target.dualArm) {
    return result;
  }

  // Existing fixed-offset behavior is deliberately retained as the fallback.
  const Eigen::Isometry3d worldToBase = target.leftEe * settings_.baseToEeNominal.inverse();
  const auto& rotation = worldToBase.linear();
  result.basePose << worldToBase.translation().x(), worldToBase.translation().y(),
      std::atan2(rotation(1, 0), rotation(0, 0));
  result.valid = result.basePose.allFinite();
  return result;
}

}  // namespace ocs2::mobile_manipulator
