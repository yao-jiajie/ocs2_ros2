#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <Eigen/Geometry>

#include "ocs2_mobile_manipulator/ManipulatorModelInfo.h"
#include "ocs2_mobile_manipulator/model/RobotLayout.h"

namespace ocs2::mobile_manipulator {

enum class BasePlacementMode { FIXED_OFFSET, OPTIMIZER };

inline const char* toString(BasePlacementMode mode) {
  return mode == BasePlacementMode::OPTIMIZER ? "optimizer" : "fixed_offset";
}

/** Shared one-shot override consumed by BasePlacementPlanner without changing BaseReferenceGenerator. */
class BasePlacementOverrideStore {
 public:
  void set(const Eigen::Vector3d& pose) {
    std::lock_guard<std::mutex> lock(mutex_);
    pose_ = pose;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    pose_.reset();
  }

  std::optional<Eigen::Vector3d> get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pose_;
  }

 private:
  mutable std::mutex mutex_;
  std::optional<Eigen::Vector3d> pose_;
};

struct BasePlacementSettings {
  bool activate = false;
  BasePlacementMode mode = BasePlacementMode::FIXED_OFFSET;
  bool lineOfSightYaw = false;
  bool allowReverseApproach = true;
  scalar_t approachYawTolerance = 0.10;
  scalar_t approachYawReleaseBand = 0.10;
  scalar_t optimizerResultTimeout = 5.0;
  scalar_t approachDistance = 0.5;
  scalar_t yawAlignmentDistance = 0.15;
  Eigen::Isometry3d baseToEeNominal = Eigen::Isometry3d::Identity();
  std::shared_ptr<BasePlacementOverrideStore> optimizerOverride =
      std::make_shared<BasePlacementOverrideStore>();
};

struct PhaseWeights {
  scalar_t baseTracking = 0.0;
  scalar_t readyPosture = 0.0;
  scalar_t runningEndEffector = 1.0;
  scalar_t finalEndEffector = 1.0;
};

struct PhaseManagerSettings {
  bool activate = false;
  /**
   * When enabled, every cost evaluates references and task priorities at the
   * absolute prediction time supplied by OCS2. When disabled, a solve keeps
   * the legacy frozen reference and weights published at preSolverRun().
  */
  bool predictionHorizonScheduling = false;
  scalar_t enterDistance = 0.15;
  size_t stableCycles = 5;
  size_t readyStableCycles = 5;
  scalar_t transitionTime = 0.5;
  scalar_t prepareTransitionTime = 2.0;
  // State-aware PREPARE translation/yaw handover settings.  The legacy
  // prepareTransitionTime is retained for task-file compatibility, but no
  // longer drives the PREPARE position reference.
  scalar_t progressLead = 0.10;
  // Physical lookahead floor [m] and slew limit [m/s]. The fractional lead
  // alone becomes too small on short paths with nonzero soft-cost residuals.
  scalar_t prepareMinLeadDistance = 0.10;
  scalar_t prepareReferenceSpeed = 0.10;
  // Retained for task-file compatibility; final yaw now uses completed
  // position reference plus yawTransitionStartDistance, not a projection gate.
  scalar_t progressEpsilon = 0.05;
  scalar_t yawTransitionStartDistance = 0.15;
  scalar_t yawTransitionTime = 0.60;
  scalar_t manipulationDistance = 0.05;
  scalar_t manipulationYaw = 0.17453292519943295;
};

struct BaseMotionSettings {
  scalar_t linearAcceleration = 0.5;
  scalar_t angularAcceleration = 1.0;
};

struct ArmMotionSettings {
  bool activate = false;
  scalar_t referenceVelocity = 1.0;
  scalar_t referenceAcceleration = 2.0;
  scalar_t positionMargin = 0.02;
  scalar_t preparePositionTolerance = 0.12;
  scalar_t prepareVelocityTolerance = 0.15;
  scalar_t executionRatioMin = 0.10;
  scalar_t trackingErrorSoft = 0.10;
  scalar_t trackingErrorHard = 0.35;
  scalar_t referenceLeadMax = 0.25;
  scalar_t timeout = 30.0;
};

struct RobotTaskConfig {
  ManipulatorModelInfo modelInfo;
  RobotLayout layout;
  bool dualArmMode = false;
  BasePlacementSettings basePlacement;
  PhaseManagerSettings phaseManager;
  BaseMotionSettings baseMotion;
  ArmMotionSettings armMotion;
  vector_t readyPosture;
  matrix_t baseTrackingQ;
  matrix_t readyPostureQ;
  PhaseWeights approachWeights;
  PhaseWeights prepareWeights;
  PhaseWeights manipulateWeights;

  RobotTaskConfig(ManipulatorModelInfo info, RobotLayout robotLayout)
      : modelInfo(std::move(info)), layout(std::move(robotLayout)) {}

  bool phaseManagementActive() const {
    return phaseManager.activate && basePlacement.activate;
  }
};

std::shared_ptr<const RobotTaskConfig> loadRobotTaskConfig(
    const std::string& taskFile, const ManipulatorModelInfo& modelInfo);

}  // namespace ocs2::mobile_manipulator
