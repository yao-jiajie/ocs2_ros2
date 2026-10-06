#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

#include <algorithm>
#include <cmath>

#include "ocs2_mobile_manipulator/reference/YawReference.h"

namespace ocs2::mobile_manipulator {
namespace {

scalar_t normalizedProgress(scalar_t queryTime, scalar_t startTime, scalar_t duration) {
  if (duration <= 0.0) {
    return queryTime < startTime ? 0.0 : 1.0;
  }
  return std::clamp((queryTime - startTime) / duration, scalar_t{0.0}, scalar_t{1.0});
}

scalar_t smoothstep(scalar_t progress) {
  progress = std::clamp(progress, scalar_t{0.0}, scalar_t{1.0});
  return progress * progress * (scalar_t{3.0} - scalar_t{2.0} * progress);
}

PhaseWeights interpolateWeights(
    const PhaseWeights& from, const PhaseWeights& to, scalar_t progress) {
  progress = std::clamp(progress, scalar_t{0.0}, scalar_t{1.0});
  const auto blend = [progress](scalar_t lhs, scalar_t rhs) {
    return (1.0 - progress) * lhs + progress * rhs;
  };
  return {blend(from.baseTracking, to.baseTracking),
          blend(from.readyPosture, to.readyPosture),
          blend(from.runningEndEffector, to.runningEndEffector),
          blend(from.finalEndEffector, to.finalEndEffector)};
}

}  // namespace

Eigen::Vector3d BaseReferenceSchedule::evaluate(scalar_t queryTime) const {
  if (!predictionHorizonScheduling || phase == Phase::APPROACH) {
    return frozenReference;
  }
  if (phase == Phase::MANIPULATE) {
    return manipulationPose;
  }

  // PREPARE uses a state-aware progress snapshot captured at the current MPC
  // state.  Future query times must not advance the position reference using
  // the legacy wall-clock timeline.  Once the actual position is sufficiently
  // close, the position is held at manipulationPose and only yaw transitions
  // with the latched absolute start time.
  Eigen::Vector3d reference;
  if (yawTransitionStarted) {
    reference.head<2>() = manipulationPose.head<2>();
    const scalar_t yawProgress = yawTransitionStartTime.has_value()
                                     ? normalizedProgress(
                                           queryTime, *yawTransitionStartTime,
                                           yawTransitionTime)
                                     : scalar_t{1.0};
    reference.z() = computeBlendedYaw(
        prepareStartPose.z(), manipulationPose.z(), smoothstep(yawProgress));
    return reference;
  }

  // PhaseManager already slews this geometric progress across solver runs.
  // Applying smoothstep here would shrink (and potentially erase) lookahead.
  const scalar_t sigma = std::clamp(referenceProgress, scalar_t{0.0}, scalar_t{1.0});
  reference.head<2>() = (1.0 - sigma) * prepareStartPose.head<2>() +
                        sigma * manipulationPose.head<2>();
  // Keep one state-aware yaw sample immutable over this solver generation.
  // The manager refreshes prepareLosYaw from the measured pose before the
  // final-yaw transition is latched.
  reference.z() = lineOfSightYaw ? prepareLosYaw : prepareStartPose.z();
  return reference;
}

PhaseWeights TaskWeightSchedule::evaluate(scalar_t queryTime) const {
  if (!predictionHorizonScheduling) {
    return frozenWeights;
  }
  if (phase == Phase::APPROACH) {
    return approachWeights;
  }
  if (phase == Phase::MANIPULATE) {
    // MANIPULATE is state-triggered by PhaseManager.  Once that transition
    // has actually happened, expose its configured transition window across
    // the prediction horizon.  The PREPARE timeline must not be reused here:
    // it describes the base-reference motion, not a predicted phase change.
    if (priorityTransitionTime <= 0.0) {
      return manipulateWeights;
    }
    const scalar_t progress = normalizedProgress(
        queryTime, phaseEntryTime, priorityTransitionTime);
    return interpolateWeights(prepareWeights, manipulateWeights, progress);
  }

  // PREPARE remains PREPARE for the complete prediction horizon, even when
  // the nominal 2 s base-reference motion has finished.  Only the actual
  // PhaseManager transition above can enable MANIPULATE weights.
  return prepareWeights;
}

}  // namespace ocs2::mobile_manipulator
