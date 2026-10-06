#include "ocs2_mobile_manipulator/reference/PhaseManager.h"

#include <algorithm>
#include <cmath>

namespace ocs2::mobile_manipulator {

scalar_t PhaseManager::wrappedYawError(scalar_t lhs, scalar_t rhs) {
  return std::atan2(std::sin(lhs - rhs), std::cos(lhs - rhs));
}

void PhaseManager::transitionTo(Phase next, scalar_t time, const Eigen::Vector3d& manipulationPose) {
  info_.previousPhase = info_.phase;
  info_.phase = next;
  phaseEntryTime_ = time;
  info_.phaseEntryTime = time;
  info_.progress = settings_.transitionTime <= 0.0 ? 1.0 : 0.0;
  baseStableCount_ = 0;
  manipulationStableCount_ = 0;
  prepareMotionStartTime_.reset();
  lastPrepareReferenceTime_.reset();
  info_.prepareMotionStartTime.reset();
  if (next == Phase::PREPARE) {
    // PREPARE reference progress is state driven.  Reset the spatial
    // progress and yaw handover latch for the newly accepted task.
    info_.baseReferenceProgress = 0.0;
    info_.alongTrackProgress = 0.0;
    info_.yawTransitionStarted = false;
    info_.yawTransitionStartTime.reset();
    info_.yawTransitionStartYaw.reset();
    prepareMotionStartTime_ = time;
    lastPrepareReferenceTime_ = time;
    info_.prepareMotionStartTime = time;
  }
  if (next == Phase::MANIPULATE) {
    info_.baseHoldPose = manipulationPose;
    info_.baseReferenceProgress = 1.0;
    info_.alongTrackProgress = 1.0;
  }
}

void PhaseManager::updatePrepareReferenceState(
    scalar_t time, const Eigen::Vector3d& currentBasePose,
    const Eigen::Vector3d& approachPose,
    const Eigen::Vector3d& manipulationPose) {
  if (info_.phase == Phase::APPROACH) {
    info_.baseReferenceProgress = 0.0;
    info_.alongTrackProgress = 0.0;
    return;
  }

  if (info_.phase == Phase::MANIPULATE) {
    info_.baseReferenceProgress = 1.0;
    info_.alongTrackProgress = 1.0;
    return;
  }

  if (!prepareMotionStartTime_.has_value()) {
    // Retain the legacy timestamp for snapshot/config compatibility.  It is
    // no longer used to advance the PREPARE position reference.
    prepareMotionStartTime_ = phaseEntryTime_;
    info_.prepareMotionStartTime = prepareMotionStartTime_;
  }

  const Eigen::Vector2d direction =
      manipulationPose.head<2>() - approachPose.head<2>();
  const scalar_t directionNormSquared = direction.squaredNorm();
  scalar_t alongTrackProgress = 1.0;
  if (directionNormSquared > 1e-12) {
    alongTrackProgress =
        (currentBasePose.head<2>() - approachPose.head<2>()).dot(direction) /
        directionNormSquared;
    alongTrackProgress = std::clamp(alongTrackProgress, scalar_t{0.0}, scalar_t{1.0});
  }
  info_.alongTrackProgress = alongTrackProgress;

  const scalar_t dt = lastPrepareReferenceTime_.has_value()
      ? std::max(scalar_t{0.0}, time - *lastPrepareReferenceTime_) : scalar_t{0.0};
  lastPrepareReferenceTime_ = time;
  if (directionNormSquared <= 1e-12) {
    // No translation is required. Keep the actual-distance check for yaw:
    // coincident waypoints do not imply the measured base is at that point.
    info_.baseReferenceProgress = 1.0;
  } else {
    const scalar_t length = std::sqrt(directionNormSquared);
    const scalar_t leadDistance = std::max(
        settings_.prepareMinLeadDistance, settings_.progressLead * length);
    const scalar_t target = std::clamp(
        alongTrackProgress + leadDistance / length, scalar_t{0.0}, scalar_t{1.0});
    // This progress is geometric: do not apply smoothstep to it downstream.
    // Time only limits the step toward a state-derived target. A stationary
    // base cannot advance the reference beyond the bounded lookahead.
    const scalar_t step = settings_.prepareReferenceSpeed * dt / length;
    info_.baseReferenceProgress = std::max(
        info_.baseReferenceProgress,
        std::min(target, info_.baseReferenceProgress + step));
  }

  const scalar_t manipulationPositionError =
      (currentBasePose.head<2>() - manipulationPose.head<2>()).norm();
  if (!info_.yawTransitionStarted &&
      info_.baseReferenceProgress >= 1.0 &&
      manipulationPositionError <= settings_.yawTransitionStartDistance) {
    info_.yawTransitionStarted = true;
    info_.yawTransitionStartTime = time;
    info_.yawTransitionStartYaw = currentBasePose.z();
  }
}

PhaseInfo PhaseManager::update(scalar_t time, const vector_t& state, const RobotLayout& layout,
                               const Eigen::Vector3d& approachPose,
                               const Eigen::Vector3d& manipulationPose, bool newTask, bool armReady) {
  const Eigen::Vector3d currentBasePose = layout.getBasePose(state);

  if (newTask) {
    info_ = PhaseInfo{};
    info_.baseHoldPose = manipulationPose;
    phaseEntryTime_ = time;
    info_.phaseEntryTime = time;
    baseStableCount_ = 0;
    manipulationStableCount_ = 0;
    prepareMotionStartTime_.reset();
    lastPrepareReferenceTime_.reset();
  }

  const scalar_t approachPositionError =
      (currentBasePose.head<2>() - approachPose.head<2>()).norm();
  const scalar_t manipulationPositionError =
      (currentBasePose.head<2>() - manipulationPose.head<2>()).norm();
  const scalar_t manipulationYawError =
      std::abs(wrappedYawError(currentBasePose.z(), manipulationPose.z()));

  updatePrepareReferenceState(time, currentBasePose, approachPose, manipulationPose);

  switch (info_.phase) {
    case Phase::APPROACH:
      if (approachPositionError < settings_.enterDistance) {
        ++baseStableCount_;
        if (baseStableCount_ >= settings_.stableCycles) {
          transitionTo(Phase::PREPARE, time, manipulationPose);
        }
      } else {
        baseStableCount_ = 0;
      }
      break;

    case Phase::PREPARE:
      if (armReady && info_.baseReferenceProgress >= 1.0 &&
          manipulationPositionError < settings_.manipulationDistance &&
          manipulationYawError < settings_.manipulationYaw) {
        ++manipulationStableCount_;
        if (manipulationStableCount_ >= settings_.readyStableCycles) {
          transitionTo(Phase::MANIPULATE, time, manipulationPose);
        }
      } else {
        manipulationStableCount_ = 0;
      }
      break;

    case Phase::MANIPULATE:
      break;
  }

  if (settings_.transitionTime <= 0.0) {
    info_.progress = 1.0;
  } else {
    info_.progress = std::clamp((time - phaseEntryTime_) / settings_.transitionTime, 0.0, 1.0);
  }
  updatePrepareReferenceState(time, currentBasePose, approachPose, manipulationPose);
  info_.phaseEntryTime = phaseEntryTime_;
  info_.prepareMotionStartTime = prepareMotionStartTime_;
  return info_;
}

}  // namespace ocs2::mobile_manipulator
