#pragma once

#include <memory>

#include <ocs2_core/cost/StateCost.h>

#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

enum class SnapshotWeight { RunningEndEffector, FinalEndEffector };

/** Applies the solve-level task-priority schedule to an existing state cost. */
class SnapshotScaledStateCost final : public StateCost {
 public:
  SnapshotScaledStateCost(std::unique_ptr<StateCost> cost, SnapshotWeight selectedWeight,
                          std::shared_ptr<const ReferenceSnapshotStore> snapshotStore);
  SnapshotScaledStateCost(const SnapshotScaledStateCost& other);

  SnapshotScaledStateCost* clone() const override { return new SnapshotScaledStateCost(*this); }
  bool isActive(scalar_t time) const override { return cost_->isActive(time); }

  scalar_t getValue(scalar_t time, const vector_t& state,
                    const TargetTrajectories& targetTrajectories,
                    const PreComputation& preComp) const override;

  ScalarFunctionQuadraticApproximation getQuadraticApproximation(
      scalar_t time, const vector_t& state,
      const TargetTrajectories& targetTrajectories,
      const PreComputation& preComp) const override;

 private:
  scalar_t weight(scalar_t time) const;

  std::unique_ptr<StateCost> cost_;
  SnapshotWeight selectedWeight_;
  std::shared_ptr<const ReferenceSnapshotStore> snapshotStore_;
};

}  // namespace ocs2::mobile_manipulator
