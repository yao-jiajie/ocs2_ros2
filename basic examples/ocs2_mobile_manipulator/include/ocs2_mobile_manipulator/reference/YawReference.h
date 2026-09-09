#pragma once

#include <Eigen/Core>

#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

struct YawReferenceResult {
  scalar_t losYaw = 0.0;
  scalar_t manipulationYaw = 0.0;
  scalar_t blend = 0.0;
  scalar_t activeYaw = 0.0;
  bool selectedReverse = false;
};

/** Blend two wrapped yaw angles along their shortest angular displacement. */
scalar_t computeBlendedYaw(scalar_t losYaw, scalar_t manipulationYaw, scalar_t blend);

/** Existing distance-based smooth handover expressed as a pure query. */
scalar_t computeYawBlend(
    scalar_t distance, scalar_t manipulationDistance,
    scalar_t yawAlignmentDistance);

/**
 * Select the existing bidirectional LOS yaw, then continuously hand it over to
 * the final manipulation yaw in PREPARE. Position references are not changed.
 */
YawReferenceResult computeYawReference(
    Phase phase, bool lineOfSightYaw,
    const Eigen::Vector3d& currentBasePose,
    const Eigen::Vector3d& approachPose,
    const Eigen::Vector3d& manipulationPose,
    scalar_t nominalYaw, scalar_t manipulationDistance,
    scalar_t yawAlignmentDistance, bool allowReverseApproach = true);

}  // namespace ocs2::mobile_manipulator
