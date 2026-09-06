#pragma once

#include <memory>

#include <ocs2_core/cost/StateCost.h>

#include "ocs2_mobile_manipulator/model/RobotLayout.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

/** Quadratic SE(2) base tracking cost queried from the solve-level schedule. */
class BaseTrackingCost final : public StateCost {
 public:
  BaseTrackingCost(RobotLayout layout, matrix_t Q,
                   std::shared_ptr<const ReferenceSnapshotStore> snapshotStore);

  BaseTrackingCost* clone() const override { return new BaseTrackingCost(*this); }

  scalar_t getValue(scalar_t time, const vector_t& state,
                    const TargetTrajectories& targetTrajectories,
                    const PreComputation& preComp) const override;

  ScalarFunctionQuadraticApproximation getQuadraticApproximation(
      scalar_t time, const vector_t& state,
      const TargetTrajectories& targetTrajectories,
      const PreComputation& preComp) const override;

 private:
  vector_t error(const vector_t& state, const Eigen::Vector3d& reference) const;

  RobotLayout layout_;
  matrix_t Q_;
  std::shared_ptr<const ReferenceSnapshotStore> snapshotStore_;
};

}  // namespace ocs2::mobile_manipulator
