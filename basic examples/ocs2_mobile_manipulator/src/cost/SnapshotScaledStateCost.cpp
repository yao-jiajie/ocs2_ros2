#include "ocs2_mobile_manipulator/cost/SnapshotScaledStateCost.h"

#include <stdexcept>

namespace ocs2::mobile_manipulator {

SnapshotScaledStateCost::SnapshotScaledStateCost(
    std::unique_ptr<StateCost> cost, SnapshotWeight selectedWeight,
    std::shared_ptr<const ReferenceSnapshotStore> snapshotStore)
    : cost_(std::move(cost)),
      selectedWeight_(selectedWeight),
      snapshotStore_(std::move(snapshotStore)) {
  if (!cost_ || !snapshotStore_) {
    throw std::invalid_argument("SnapshotScaledStateCost requires a cost and snapshot store.");
  }
}

SnapshotScaledStateCost::SnapshotScaledStateCost(const SnapshotScaledStateCost& other)
    : cost_(other.cost_->clone()),
      selectedWeight_(other.selectedWeight_),
      snapshotStore_(other.snapshotStore_) {}

scalar_t SnapshotScaledStateCost::weight(scalar_t time) const {
  const auto snapshot = snapshotStore_->get();
  const PhaseWeights weights = snapshot->weightsAt(time);
  return selectedWeight_ == SnapshotWeight::RunningEndEffector
             ? weights.runningEndEffector
             : weights.finalEndEffector;
}

scalar_t SnapshotScaledStateCost::getValue(
    scalar_t time, const vector_t& state, const TargetTrajectories& targetTrajectories,
    const PreComputation& preComp) const {
  return weight(time) * cost_->getValue(time, state, targetTrajectories, preComp);
}

ScalarFunctionQuadraticApproximation SnapshotScaledStateCost::getQuadraticApproximation(
    scalar_t time, const vector_t& state, const TargetTrajectories& targetTrajectories,
    const PreComputation& preComp) const {
  auto approximation = cost_->getQuadraticApproximation(time, state, targetTrajectories, preComp);
  const scalar_t scale = weight(time);
  approximation.f *= scale;
  approximation.dfdx *= scale;
  approximation.dfdxx *= scale;
  return approximation;
}

}  // namespace ocs2::mobile_manipulator
