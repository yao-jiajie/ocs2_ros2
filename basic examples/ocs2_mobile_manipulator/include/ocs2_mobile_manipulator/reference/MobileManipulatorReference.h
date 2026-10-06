#pragma once

#include <atomic>
#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>

#include <Eigen/Geometry>

#include "ocs2_mobile_manipulator/model/RobotTaskConfig.h"
#include "ocs2_mobile_manipulator/reference/ArmReferencePlanner.h"

namespace ocs2::mobile_manipulator {

enum class Phase { APPROACH, PREPARE, MANIPULATE };

inline const char* toString(Phase phase) {
  switch (phase) {
    case Phase::APPROACH: return "APPROACH";
    case Phase::PREPARE: return "PREPARE";
    case Phase::MANIPULATE: return "MANIPULATE";
  }
  return "UNKNOWN";
}

struct MobileManipulatorTarget {
  Eigen::Isometry3d leftEe = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d rightEe = Eigen::Isometry3d::Identity();
  Eigen::Vector3d currentBasePose = Eigen::Vector3d::Zero();
  bool dualArm = false;
  std::vector<std::string> armJointNames;
  vector_t armSeed;

  // Index 0 is eeFrame (the single tool or left hand); index 1 is eeFrame1.
  size_t endEffectorCount() const { return dualArm ? 2U : 1U; }
  const Eigen::Isometry3d& endEffectorTarget(size_t index) const {
    if (index >= endEffectorCount()) {
      throw std::out_of_range("End-effector index does not belong to this task.");
    }
    return index == 0 ? leftEe : rightEe;
  }
};

struct BasePlacementResult {
  Eigen::Vector3d basePose = Eigen::Vector3d::Zero();
  bool valid = false;
};

struct PhaseInfo {
  Phase phase = Phase::APPROACH;
  Phase previousPhase = Phase::APPROACH;
  scalar_t progress = 1.0;
  scalar_t baseReferenceProgress = 0.0;
  scalar_t alongTrackProgress = 0.0;
  bool yawTransitionStarted = false;
  std::optional<scalar_t> yawTransitionStartTime;
  std::optional<scalar_t> yawTransitionStartYaw;
  scalar_t phaseEntryTime = 0.0;
  std::optional<scalar_t> prepareMotionStartTime;
  Eigen::Vector3d baseHoldPose = Eigen::Vector3d::Zero();
};

/** Immutable, absolute-time base-reference schedule for one solver generation. */
struct BaseReferenceSchedule {
  bool predictionHorizonScheduling = false;
  Phase phase = Phase::APPROACH;
  Eigen::Vector3d frozenReference = Eigen::Vector3d::Zero();
  Eigen::Vector3d approachPose = Eigen::Vector3d::Zero();
  Eigen::Vector3d manipulationPose = Eigen::Vector3d::Zero();
  Eigen::Vector3d prepareStartPose = Eigen::Vector3d::Zero();
  // Geometric XY progress (not a smoothstep parameter), fixed for this generation.
  scalar_t referenceProgress = 0.0;
  bool yawTransitionStarted = false;
  std::optional<scalar_t> yawTransitionStartTime;
  scalar_t yawTransitionTime = 0.0;
  std::optional<scalar_t> prepareMotionStartTime;
  scalar_t prepareTransitionTime = 0.0;
  bool lineOfSightYaw = false;
  // LOS yaw anchor captured for this immutable prediction schedule.
  scalar_t prepareLosYaw = 0.0;
  scalar_t manipulationDistance = 0.05;
  scalar_t yawAlignmentDistance = 0.15;

  Eigen::Vector3d evaluate(scalar_t queryTime) const;
};

/** Immutable task-priority schedule over the prediction-time dimension. */
struct TaskWeightSchedule {
  bool predictionHorizonScheduling = false;
  Phase phase = Phase::APPROACH;
  // Absolute time at which the current phase was entered.  This is used only
  // for the state-gated PREPARE -> MANIPULATE priority transition; it must not
  // be inferred from the nominal PREPARE motion timeline.
  scalar_t phaseEntryTime = 0.0;
  PhaseWeights frozenWeights;
  PhaseWeights approachWeights;
  PhaseWeights prepareWeights;
  PhaseWeights manipulateWeights;
  std::optional<scalar_t> prepareMotionStartTime;
  scalar_t prepareTransitionTime = 0.0;
  scalar_t priorityTransitionTime = 0.0;

  PhaseWeights evaluate(scalar_t queryTime) const;
};

struct ReferenceSnapshot {
  Phase phase = Phase::APPROACH;
  scalar_t phaseProgress = 1.0;
  scalar_t baseReferenceProgress = 0.0;
  scalar_t alongTrackProgress = 0.0;
  bool yawTransitionStarted = false;
  std::optional<scalar_t> yawTransitionStartTime;
  scalar_t currentTime = 0.0;
  scalar_t horizonFinalTime = 0.0;
  scalar_t phaseEntryTime = 0.0;
  std::optional<scalar_t> prepareMotionStartTime;
  size_t generation = 0;
  Eigen::Vector3d baseReference = Eigen::Vector3d::Zero();
  Eigen::Vector3d baseHoldPose = Eigen::Vector3d::Zero();
  vector_t readyPosture;
  MobileManipulatorTarget taskTarget;
  PhaseWeights weights;
  BaseReferenceSchedule baseReferenceSchedule;
  TaskWeightSchedule taskWeightSchedule;
  std::shared_ptr<const ArmReferenceTrajectory> armTrajectory;
  // Cursors use the offline trajectory's time coordinates, not wall time.
  scalar_t armReferenceTime = 0.0;
  scalar_t armExecutedTime = 0.0;
  scalar_t armReferenceLeadMax = 0.25;
  scalar_t armExecutionRatio = 1.0;
  bool armPaused = false;
  bool taskFailed = false;
  std::string failureReason;

  scalar_t armTimeAt(scalar_t time) const {
    if (!armTrajectory) return time;
    const scalar_t dt = std::max(scalar_t{0.0}, time - currentTime);
    const scalar_t advanced = armPaused
        ? armReferenceTime
        : armReferenceTime + armExecutionRatio * dt;
    const scalar_t limit = phase == Phase::MANIPULATE
        ? std::max(armReferenceTime, armExecutedTime + armReferenceLeadMax)
        : armTrajectory->startTime + armTrajectory->duration;
    return std::min(armTrajectory->startTime + armTrajectory->duration,
                    std::max(armReferenceTime, std::min(advanced, limit)));
  }
  vector_t armReferenceAt(scalar_t time) const {
    return armTrajectory ? armTrajectory->position(armTimeAt(time)) : readyPosture;
  }
  Eigen::Isometry3d endEffectorReferenceAt(scalar_t time) const {
    return endEffectorReferenceAt(time, 0);
  }
  Eigen::Isometry3d endEffectorReferenceAt(scalar_t time, size_t index) const {
    const auto& target = taskTarget.endEffectorTarget(index);
    if (!armTrajectory || armTrajectory->endEffectorReferences.empty()) return target;
    if (armTrajectory->endEffectorReferences.size() != taskTarget.endEffectorCount()) {
      throw std::logic_error("Trajectory and task end-effector counts do not match.");
    }
    return armTrajectory->endEffector(armTimeAt(time), index);
  }

  Eigen::Vector3d baseReferenceAt(scalar_t queryTime) const {
    return baseReferenceSchedule.predictionHorizonScheduling
               ? baseReferenceSchedule.evaluate(queryTime)
               : baseReference;
  }

  PhaseWeights weightsAt(scalar_t queryTime) const {
    return taskWeightSchedule.predictionHorizonScheduling
               ? taskWeightSchedule.evaluate(queryTime)
               : weights;
  }
};

/** Atomically publishes immutable snapshots to all cloned cost objects. */
class ReferenceSnapshotStore {
 public:
  explicit ReferenceSnapshotStore(ReferenceSnapshot initialSnapshot)
      : active_(std::make_shared<const ReferenceSnapshot>(std::move(initialSnapshot))) {}

  std::shared_ptr<const ReferenceSnapshot> get() const {
    return std::atomic_load(&active_);
  }

  void publish(ReferenceSnapshot snapshot) {
    std::atomic_store(&active_, std::make_shared<const ReferenceSnapshot>(std::move(snapshot)));
  }

 private:
  std::shared_ptr<const ReferenceSnapshot> active_;
};

}  // namespace ocs2::mobile_manipulator
