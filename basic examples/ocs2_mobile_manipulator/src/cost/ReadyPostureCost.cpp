#include "ocs2_mobile_manipulator/cost/ReadyPostureCost.h"

#include <stdexcept>

namespace ocs2::mobile_manipulator {

ReadyPostureCost::ReadyPostureCost(
    RobotLayout layout, matrix_t Q,
    std::shared_ptr<const ReferenceSnapshotStore> snapshotStore)
    : layout_(std::move(layout)), Q_(std::move(Q)), snapshotStore_(std::move(snapshotStore)) {
  const Eigen::Index armDim = static_cast<Eigen::Index>(layout_.armDim());
  if (Q_.rows() != armDim || Q_.cols() != armDim || !snapshotStore_) {
    throw std::invalid_argument("ReadyPostureCost requires an arm-sized Q and snapshot store.");
  }
}

vector_t ReadyPostureCost::error(const vector_t& state, const ReferenceSnapshot& snapshot) const {
  const vector_t armState = layout_.getArmState(state);
  if (snapshot.readyPosture.size() != armState.size()) {
    throw std::runtime_error("Ready posture dimension does not match robot arm dimension.");
  }
  return armState - snapshot.readyPosture;
}

scalar_t ReadyPostureCost::getValue(scalar_t time, const vector_t& state,
                                    const TargetTrajectories&, const PreComputation&) const {
  const auto snapshot = snapshotStore_->get();
  const vector_t e = layout_.getArmState(state) - snapshot->armReferenceAt(time);
  return 0.5 * snapshot->weightsAt(time).readyPosture * e.dot(Q_ * e);
}

ScalarFunctionQuadraticApproximation ReadyPostureCost::getQuadraticApproximation(
    scalar_t time, const vector_t& state, const TargetTrajectories&, const PreComputation&) const {
  const auto snapshot = snapshotStore_->get();
  const scalar_t weight = snapshot->weightsAt(time).readyPosture;
  const vector_t e = layout_.getArmState(state) - snapshot->armReferenceAt(time);
  const Eigen::Index offset = static_cast<Eigen::Index>(layout_.armStateOffset());
  const Eigen::Index armDim = static_cast<Eigen::Index>(layout_.armDim());

  ScalarFunctionQuadraticApproximation approximation;
  approximation.f = 0.5 * weight * e.dot(Q_ * e);
  approximation.dfdx = vector_t::Zero(state.size());
  approximation.dfdxx = matrix_t::Zero(state.size(), state.size());
  approximation.dfdx.segment(offset, armDim) = weight * Q_ * e;
  approximation.dfdxx.block(offset, offset, armDim, armDim) = weight * Q_;
  return approximation;
}

}  // namespace ocs2::mobile_manipulator
