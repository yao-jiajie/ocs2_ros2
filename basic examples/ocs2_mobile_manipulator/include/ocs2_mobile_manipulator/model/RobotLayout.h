#pragma once

#include <stdexcept>

#include <Eigen/Core>
#include <ocs2_core/Types.h>

#include "ocs2_mobile_manipulator/ManipulatorModelInfo.h"

namespace ocs2::mobile_manipulator {

/** Explicit state and input layout shared by references and costs. */
class RobotLayout {
 public:
  explicit RobotLayout(const ManipulatorModelInfo& modelInfo)
      : stateDim_(modelInfo.stateDim),
        inputDim_(modelInfo.inputDim),
        baseStateDim_(modelInfo.stateDim - modelInfo.armDim),
        baseInputDim_(modelInfo.inputDim - modelInfo.armDim),
        armDim_(modelInfo.armDim) {
    if (modelInfo.manipulatorModelType == ManipulatorModelType::WheelBasedMobileManipulator &&
        (baseStateDim_ != 3 || baseInputDim_ != 2)) {
      throw std::invalid_argument("Wheel-based RobotLayout requires 3 base states and 2 base inputs.");
    }
  }

  size_t stateDim() const { return stateDim_; }
  size_t inputDim() const { return inputDim_; }
  size_t baseStateDim() const { return baseStateDim_; }
  size_t baseInputDim() const { return baseInputDim_; }
  size_t armDim() const { return armDim_; }
  size_t armStateOffset() const { return stateDim_ - armDim_; }
  size_t armInputOffset() const { return inputDim_ - armDim_; }
  bool hasPlanarBase() const { return baseStateDim_ == 3 && baseInputDim_ == 2; }

  Eigen::Vector3d getBasePose(const vector_t& state) const {
    checkState(state);
    if (!hasPlanarBase()) {
      throw std::logic_error("RobotLayout has no planar base pose.");
    }
    return state.head<3>();
  }

  vector_t getArmState(const vector_t& state) const {
    checkState(state);
    return state.segment(armStateOffset(), armDim_);
  }

  void checkState(const vector_t& state) const {
    if (static_cast<size_t>(state.size()) != stateDim_) {
      throw std::invalid_argument("Robot state dimension does not match RobotLayout.");
    }
  }

 private:
  size_t stateDim_;
  size_t inputDim_;
  size_t baseStateDim_;
  size_t baseInputDim_;
  size_t armDim_;
};

}  // namespace ocs2::mobile_manipulator
