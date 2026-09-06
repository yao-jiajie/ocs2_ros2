#pragma once

#include <memory>
#include <string>
#include <vector>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include "ocs2_mobile_manipulator/model/RobotTaskConfig.h"

namespace ocs2::mobile_manipulator {

/** Immutable quintic joint reference. EE samples are FK of this same motion. */
struct ArmReferenceTrajectory {
  scalar_t startTime = 0.0;
  scalar_t duration = 0.0;
  vector_t start, initialVelocity, goal;
  scalar_array_t sampleTimes;
  std::vector<Eigen::Isometry3d> eeSamples;
  vector_t position(scalar_t time) const;
  vector_t velocity(scalar_t time) const;
  vector_t acceleration(scalar_t time) const;
  scalar_t projectTime(const vector_t& measured, scalar_t lowerTime, scalar_t upperTime) const;
  Eigen::Isometry3d endEffector(scalar_t time) const;
};

class ArmReferencePlanner {
 public:
  ArmReferencePlanner(PinocchioInterface pinocchio, std::shared_ptr<const RobotTaskConfig> config);
  Eigen::Isometry3d forwardKinematics(const vector_t& state) const;
  vector_t nearestEquivalent(const vector_t& candidate, const vector_t& seed) const;
  vector_t solveGoal(const Eigen::Vector3d& base, const Eigen::Isometry3d& target,
                     const vector_t& seed, const vector_t& optimizerGoal = vector_t()) const;
  std::shared_ptr<const ArmReferenceTrajectory> plan(
      scalar_t time, const vector_t& state, const vector_t& velocity, const vector_t& goal,
      const Eigen::Vector3d& baseGoal, bool includeEndEffector) const;
  const vector_t& lowerBound() const { return lower_; }
  const vector_t& upperBound() const { return upper_; }
 private:
  PinocchioInterface pinocchio_;
  std::shared_ptr<const RobotTaskConfig> config_;
  vector_t lower_, upper_;
};
}  // namespace ocs2::mobile_manipulator
