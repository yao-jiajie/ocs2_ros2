#pragma once

#include <optional>

#include "ocs2_mobile_manipulator/model/RobotLayout.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

class PhaseManager {
 public:
  explicit PhaseManager(PhaseManagerSettings settings) : settings_(std::move(settings)) {}

  PhaseInfo update(scalar_t time, const vector_t& state, const RobotLayout& layout,
                   const Eigen::Vector3d& approachPose,
                   const Eigen::Vector3d& manipulationPose, bool newTask, bool armReady = true);

  const PhaseInfo& info() const { return info_; }

 private:
  void transitionTo(Phase next, scalar_t time, const Eigen::Vector3d& manipulationPose);
  void updatePrepareReferenceState(
      scalar_t time, const Eigen::Vector3d& currentBasePose,
      const Eigen::Vector3d& approachPose,
      const Eigen::Vector3d& manipulationPose);
  static scalar_t wrappedYawError(scalar_t lhs, scalar_t rhs);

  PhaseManagerSettings settings_;
  PhaseInfo info_;
  scalar_t phaseEntryTime_ = 0.0;
  size_t baseStableCount_ = 0;
  size_t manipulationStableCount_ = 0;
  std::optional<scalar_t> prepareMotionStartTime_;
  std::optional<scalar_t> lastPrepareReferenceTime_;
};

}  // namespace ocs2::mobile_manipulator
