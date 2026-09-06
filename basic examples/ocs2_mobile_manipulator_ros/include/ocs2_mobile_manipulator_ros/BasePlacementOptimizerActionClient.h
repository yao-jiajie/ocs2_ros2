#pragma once

#include <memory>
#include <string>

#include <base_placement_optimizer/action/optimize_placement.hpp>
#include <ocs2_mobile_manipulator/reference/BasePlacementOptimizerInterface.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ocs2::mobile_manipulator {

class BasePlacementOptimizerActionClient final : public BasePlacementOptimizerInterface {
 public:
  BasePlacementOptimizerActionClient(rclcpp::Node::SharedPtr node, std::string worldFrame);
  bool request(const MobileManipulatorTarget& target, Completion completion,
               std::string& rejectionReason) override;

 private:
  using Action = base_placement_optimizer::action::OptimizePlacement;
  rclcpp::Node::SharedPtr node_;
  std::string worldFrame_;
  rclcpp_action::Client<Action>::SharedPtr client_;
};

}  // namespace ocs2::mobile_manipulator
