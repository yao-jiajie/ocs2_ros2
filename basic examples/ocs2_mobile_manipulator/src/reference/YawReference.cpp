#include "ocs2_mobile_manipulator/reference/YawReference.h"

#include <algorithm>
#include <cmath>

namespace ocs2::mobile_manipulator {
namespace {

scalar_t wrapAngle(scalar_t angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

}  // namespace

scalar_t computeBlendedYaw(
    scalar_t losYaw, scalar_t manipulationYaw, scalar_t blend) {
  blend = std::clamp(blend, scalar_t{0.0}, scalar_t{1.0});
  const scalar_t shortestDelta = wrapAngle(manipulationYaw - losYaw);
  return wrapAngle(losYaw + blend * shortestDelta);
}

scalar_t computeYawBlend(
    scalar_t distance, scalar_t manipulationDistance,
    scalar_t yawAlignmentDistance) {
  if (distance <= manipulationDistance) {
    return 1.0;
  }
  if (distance >= yawAlignmentDistance) {
    return 0.0;
  }
  const scalar_t progress = std::clamp(
      (yawAlignmentDistance - distance) /
          (yawAlignmentDistance - manipulationDistance),
      scalar_t{0.0}, scalar_t{1.0});
  return 3.0 * progress * progress - 2.0 * progress * progress * progress;
}

YawReferenceResult computeYawReference(
    Phase phase, bool lineOfSightYaw,
    const Eigen::Vector3d& currentBasePose,
    const Eigen::Vector3d& approachPose,
    const Eigen::Vector3d& manipulationPose,
    scalar_t nominalYaw, scalar_t manipulationDistance,
    scalar_t yawAlignmentDistance, bool allowReverseApproach) {
  YawReferenceResult result;
  result.losYaw = wrapAngle(nominalYaw);
  result.manipulationYaw = wrapAngle(manipulationPose.z());
  result.activeYaw = result.losYaw;

  if (phase == Phase::MANIPULATE) {
    result.blend = 1.0;
    result.activeYaw = result.manipulationYaw;
    return result;
  }
  if (!lineOfSightYaw) {
    return result;
  }

  const Eigen::Vector2d waypoint =
      phase == Phase::APPROACH ? approachPose.head<2>() : manipulationPose.head<2>();
  const Eigen::Vector2d displacement = waypoint - currentBasePose.head<2>();
  if (displacement.squaredNorm() > 1e-12) {
    const scalar_t forwardYaw = std::atan2(displacement.y(), displacement.x());
    const scalar_t reverseYaw = wrapAngle(forwardYaw + M_PI);
    result.selectedReverse = allowReverseApproach &&
        std::abs(wrapAngle(reverseYaw - currentBasePose.z())) <
        std::abs(wrapAngle(forwardYaw - currentBasePose.z()));
    result.losYaw = result.selectedReverse ? reverseYaw : forwardYaw;
  }

  if (phase == Phase::APPROACH) {
    result.activeYaw = result.losYaw;
    return result;
  }

  result.blend = computeYawBlend(
      displacement.norm(), manipulationDistance, yawAlignmentDistance);
  result.activeYaw = computeBlendedYaw(
      result.losYaw, result.manipulationYaw, result.blend);
  return result;
}

}  // namespace ocs2::mobile_manipulator
