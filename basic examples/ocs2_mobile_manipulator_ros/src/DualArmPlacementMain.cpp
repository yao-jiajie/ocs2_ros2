#include "ocs2_mobile_manipulator_ros/DualArmPlacementNode.h"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(ocs2::mobile_manipulator::makeDualArmPlacementNode());
  } catch (const std::exception& e) {
    RCLCPP_ERROR(rclcpp::get_logger("grwv_placement_optimizer"), "%s", e.what());
    rclcpp::shutdown(); return 1;
  }
  rclcpp::shutdown();
  return 0;
}
