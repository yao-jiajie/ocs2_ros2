#pragma once

#include <rclcpp/rclcpp.hpp>

namespace ocs2::mobile_manipulator {
/** Standalone Batch2 planning Action. Does not publish controller references. */
rclcpp::Node::SharedPtr makeDualArmPlacementNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
}  // namespace ocs2::mobile_manipulator
