#include "ocs2_mobile_manipulator/reference/BaseReferenceGenerator.h"

#include <cmath>
#include <stdexcept>

namespace ocs2::mobile_manipulator {
namespace {

scalar_t wrapAngle(scalar_t angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

}  // namespace

BaseReferenceGenerator::BaseReferenceGenerator(BasePlacementSettings settings)
    : settings_(std::move(settings)), placementPlanner_(settings_) {
  if (!std::isfinite(settings_.approachDistance) || settings_.approachDistance <= 0.0) {
    throw std::invalid_argument("basePlacement.approachDistance must be finite and positive.");
  }
}

BaseReference BaseReferenceGenerator::generate(
    const ManipulationTarget& target, const Eigen::Vector3d& currentBasePose) const {
  if (!currentBasePose.allFinite()) {
    throw std::invalid_argument("Current base pose must be finite.");
  }

  const BasePlacementResult placement = placementPlanner_.plan(target);
  if (!placement.valid || !placement.basePose.allFinite()) {
    throw std::runtime_error("BasePlacementPlanner failed to produce a valid manipulation pose.");
  }

  BaseReference reference;
  reference.manipulation_x = placement.basePose.x();
  reference.manipulation_y = placement.basePose.y();
  reference.manipulation_yaw = wrapAngle(placement.basePose.z());

  const Eigen::Vector2d currentPosition = currentBasePose.head<2>();
  const Eigen::Vector2d manipulationPosition(
      reference.manipulation_x, reference.manipulation_y);
  const Eigen::Vector2d displacement = manipulationPosition - currentPosition;
  const scalar_t distance = displacement.norm();

  if (distance > settings_.approachDistance) {
    const Eigen::Vector2d approachPosition = manipulationPosition -
        settings_.approachDistance * displacement / distance;
    reference.approach_x = approachPosition.x();
    reference.approach_y = approachPosition.y();
  } else {
    // The manipulation pose is already within the approach radius. Holding
    // the current position avoids manufacturing a waypoint behind the robot.
    reference.approach_x = currentPosition.x();
    reference.approach_y = currentPosition.y();
  }

  if (distance <= 1e-9) {
    // atan2(0, 0) has no meaningful approach direction. Preserve the current
    // heading and let PREPARE handle any subsequent manipulation-yaw change.
    reference.approach_yaw = wrapAngle(currentBasePose.z());
  } else {
    const scalar_t phi = std::atan2(displacement.y(), displacement.x());
    const scalar_t forwardYaw = wrapAngle(phi);
    const scalar_t reverseYaw = wrapAngle(phi + M_PI);
    const scalar_t forwardError =
        std::abs(wrapAngle(forwardYaw - currentBasePose.z()));
    const scalar_t reverseError =
        std::abs(wrapAngle(reverseYaw - currentBasePose.z()));
    reference.approach_yaw = !settings_.allowReverseApproach || forwardError <= reverseError ? forwardYaw : reverseYaw;
  }
  return reference;
}

}  // namespace ocs2::mobile_manipulator
