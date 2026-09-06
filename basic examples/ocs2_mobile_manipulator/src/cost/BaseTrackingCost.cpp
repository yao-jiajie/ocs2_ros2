#include "ocs2_mobile_manipulator/cost/BaseTrackingCost.h"

#include <cmath>
#include <stdexcept>

namespace ocs2::mobile_manipulator {

BaseTrackingCost::BaseTrackingCost(
    RobotLayout layout, matrix_t Q,
    std::shared_ptr<const ReferenceSnapshotStore> snapshotStore)
    : layout_(std::move(layout)), Q_(std::move(Q)), snapshotStore_(std::move(snapshotStore)) {
  if (!layout_.hasPlanarBase() || Q_.rows() != 3 || Q_.cols() != 3 || !snapshotStore_) {
    throw std::invalid_argument("BaseTrackingCost requires a planar base, 3x3 Q and snapshot store.");
  }
}

vector_t BaseTrackingCost::error(
    const vector_t& state, const Eigen::Vector3d& reference) const {
  vector_t e = layout_.getBasePose(state) - reference;
  e(2) = std::atan2(std::sin(e(2)), std::cos(e(2)));
  return e;
}

scalar_t BaseTrackingCost::getValue(scalar_t time, const vector_t& state,
                                    const TargetTrajectories&, const PreComputation&) const {
  const auto snapshot = snapshotStore_->get();
  const vector_t e = error(state, snapshot->baseReferenceAt(time));
  return 0.5 * snapshot->weightsAt(time).baseTracking * e.dot(Q_ * e);
}

ScalarFunctionQuadraticApproximation BaseTrackingCost::getQuadraticApproximation(
    scalar_t time, const vector_t& state, const TargetTrajectories&, const PreComputation&) const {
  const auto snapshot = snapshotStore_->get();
  const scalar_t weight = snapshot->weightsAt(time).baseTracking;
  const vector_t e = error(state, snapshot->baseReferenceAt(time));

  ScalarFunctionQuadraticApproximation approximation;
  approximation.f = 0.5 * weight * e.dot(Q_ * e);
  approximation.dfdx = vector_t::Zero(state.size());
  approximation.dfdxx = matrix_t::Zero(state.size(), state.size());
  approximation.dfdx.head<3>() = weight * Q_ * e;
  approximation.dfdxx.topLeftCorner<3, 3>() = weight * Q_;
  return approximation;
}

}  // namespace ocs2::mobile_manipulator
