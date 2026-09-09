#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "ocs2_mobile_manipulator/reference/ArmReferencePlanner.h"

namespace ocs2::mobile_manipulator {

struct TorsoHypothesis {
  std::string name;
  vector_t position;
};

/** All groups and postures are resolved by URDF joint name, never array order. */
struct DualArmPlacementSettings {
  std::string torsoFrame = "torso_link";
  std::vector<std::string> sharedJoints, headJoints;
  std::array<std::vector<std::string>, 2> armJoints;
  vector_t preparationPosture;  // Full articulated state in modelInfo.dofNames order.
  std::vector<TorsoHypothesis> torsoHypotheses;
  double radiusMin = 0.35, radiusMax = 0.85, radiusStep = 0.10, nominalRadius = 0.55;
  size_t angularSamples = 16;
  double currentSideHalfAngle = M_PI;
  std::vector<double> yawOffsets{0.0, -0.26, 0.26};
  bool adaptiveRadius = true;
  size_t initialRings = 3, minFeasibleCandidates = 4, maxCandidates = 864;
  double timeout = 3.0;
  double frontMinX = 0.05, frontHalfAngle = 1.22;
  double maxArmReach = 1.0;  // GRWV shoulder-to-tool chain offset sum is below 1 m.
  double positionTolerance = 0.001, orientationTolerance = 0.005;
  double orientationLengthScale = 0.3;
  size_t ikIterations = 100, ikSeeds = 3;
  double qualityLoss = 0.15;
  double forwardSpeed = 0.3, reverseSpeed = 0.0, yawSpeed = 0.5;
};

DualArmPlacementSettings loadDualArmPlacementSettings(const std::string& path, const ManipulatorModelInfo& info);

struct DualArmPlacementRequest {
  std::array<Eigen::Isometry3d, 2> targets;
  Eigen::Vector3d currentBase = Eigen::Vector3d::Zero();
  std::vector<std::string> jointNames;
  vector_t jointPositions;
};

enum class DualPlacementStatus { SUCCESS = 0, INVALID_REQUEST = 1, NO_SOLUTION_IN_SEARCH = 2,
                                 BUDGET_EXHAUSTED = 3, CANCELED = 4 };

struct DualArmPlacementResult {
  DualPlacementStatus status = DualPlacementStatus::NO_SOLUTION_IN_SEARCH;
  std::string reason, searchStop;
  Eigen::Vector3d basePose = Eigen::Vector3d::Zero();
  std::vector<std::string> jointNames;
  vector_t jointGoal, preparationPosture;
  std::string torsoHypothesis;
  std::array<double, 2> positionError{}, orientationError{};
  double minJointMargin = 0.0, quality = 0.0, motionTime = 0.0, referenceDuration = 0.0;
  size_t candidatesEvaluated = 0, feasibleCandidates = 0, ikCalls = 0;
  std::vector<double> evaluatedRadii;
  bool searchComplete = false;
  double elapsedSeconds = 0.0;
  bool success() const { return status == DualPlacementStatus::SUCCESS; }
};

/** Bounded kinematic search. No collision or navigation-path feasibility claim. */
class DualArmPlacementPlanner {
 public:
  using Cancel = std::function<bool()>;
  using Feedback = std::function<void(size_t evaluated, size_t feasible, double radius)>;
  DualArmPlacementPlanner(PinocchioInterface pinocchio, std::shared_ptr<const RobotTaskConfig> config,
                          DualArmPlacementSettings settings);
  DualArmPlacementResult search(const DualArmPlacementRequest& request, Cancel canceled = {}, Feedback feedback = {}) const;
  // Throws on incomplete, duplicate, unknown names, invalid poses, or out-of-URDF-bound observations.
  vector_t validateRequest(const DualArmPlacementRequest& request) const;
  bool targetsInFront(const Eigen::Vector3d& base, const vector_t& joints,
                      const std::array<Eigen::Isometry3d, 2>& targets) const;
  const DualArmPlacementSettings& settings() const { return settings_; }

 private:
  PinocchioInterface pinocchio_;
  std::shared_ptr<const RobotTaskConfig> config_;
  DualArmPlacementSettings settings_;
  ArmReferencePlanner referencePlanner_;
  std::vector<size_t> shared_, head_;
  std::array<std::vector<size_t>, 2> arms_;
  std::array<size_t, 2> tools_, shoulders_;
  size_t torso_;
};

}  // namespace ocs2::mobile_manipulator
