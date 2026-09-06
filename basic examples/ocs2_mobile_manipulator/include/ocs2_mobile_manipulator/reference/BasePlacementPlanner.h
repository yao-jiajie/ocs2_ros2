#pragma once

#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {

class BasePlacementPlanner {
 public:
  explicit BasePlacementPlanner(BasePlacementSettings settings) : settings_(std::move(settings)) {}

  BasePlacementResult plan(const MobileManipulatorTarget& target) const;

 private:
  BasePlacementSettings settings_;
};

}  // namespace ocs2::mobile_manipulator
