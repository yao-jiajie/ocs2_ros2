#include "ocs2_mobile_manipulator_ros/BasePlacementOptimizerActionClient.h"

#include <atomic>
#include <cmath>

#include <Eigen/Geometry>

namespace ocs2::mobile_manipulator {

BasePlacementOptimizerActionClient::BasePlacementOptimizerActionClient(
    rclcpp::Node::SharedPtr node, std::string worldFrame)
    : node_(std::move(node)), worldFrame_(std::move(worldFrame)),
      client_(rclcpp_action::create_client<Action>(node_, "optimize_placement")) {}

bool BasePlacementOptimizerActionClient::request(
    const MobileManipulatorTarget& target, Completion completion,
    std::string& rejectionReason) {
  if (!client_->action_server_is_ready()) {
    rejectionReason = "ACTION_SERVER_UNAVAILABLE";
    RCLCPP_WARN(node_->get_logger(),
      "OptimizePlacement Action server unavailable.");
    return false;
  }

  Action::Goal goal;
  goal.arm_joint_names = target.armJointNames;
  goal.arm_seed.assign(target.armSeed.data(), target.armSeed.data()+target.armSeed.size());
  goal.target_pose.header.frame_id = worldFrame_;
  goal.target_pose.header.stamp = node_->now();
  goal.target_pose.pose.position.x = target.leftEe.translation().x();
  goal.target_pose.pose.position.y = target.leftEe.translation().y();
  goal.target_pose.pose.position.z = target.leftEe.translation().z();
  const Eigen::Quaterniond orientation(target.leftEe.linear());
  goal.target_pose.pose.orientation.x = orientation.x();
  goal.target_pose.pose.orientation.y = orientation.y();
  goal.target_pose.pose.orientation.z = orientation.z();
  goal.target_pose.pose.orientation.w = orientation.w();

  struct CompletionState {
    explicit CompletionState(Completion callback) : callback(std::move(callback)) {}
    Completion callback;
    std::atomic_bool completed{false};
  };
  auto state = std::make_shared<CompletionState>(std::move(completion));
  rclcpp_action::Client<Action>::SendGoalOptions options;
  options.goal_response_callback = [state](auto goalHandle) {
    if (!goalHandle && !state->completed.exchange(true)) {
      OptimizedBasePlacement output;
      output.errorReason = "GOAL_REJECTED";
      state->callback(std::move(output));
    }
  };
  options.result_callback = [state, expectedFrame = worldFrame_](const auto& wrapped) {
    if (state->completed.exchange(true)) {
      return;
    }
    OptimizedBasePlacement output;
    if (wrapped.code != rclcpp_action::ResultCode::SUCCEEDED || !wrapped.result ||
        !wrapped.result->success) {
      output.errorReason = wrapped.result ? wrapped.result->error_reason : "ACTION_RESULT_FAILED";
      state->callback(std::move(output));
      return;
    }
    if (wrapped.result->base_pose.header.frame_id != expectedFrame) {
      output.errorReason = "UNEXPECTED_RESULT_FRAME:" + wrapped.result->base_pose.header.frame_id;
      state->callback(std::move(output));
      return;
    }
    const auto& pose = wrapped.result->base_pose.pose;
    Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                         pose.orientation.y, pose.orientation.z);
    if (!std::isfinite(pose.position.x) || !std::isfinite(pose.position.y) ||
        !q.coeffs().allFinite() || q.norm() < 1e-9) {
      output.errorReason = "NONFINITE_BASE_POSE";
      state->callback(std::move(output));
      return;
    }
    const Eigen::Matrix3d rotation = q.normalized().toRotationMatrix();
    output.success = true;
    output.basePose << pose.position.x, pose.position.y,
        std::atan2(rotation(1, 0), rotation(0, 0));
    output.manipulability = wrapped.result->manipulability_score;
    output.radialDistance = wrapped.result->path_distance;
    output.compositeScore = wrapped.result->composite_score;
    output.armJointNames = wrapped.result->arm_joint_names;
    if (wrapped.result->arm_goal.empty() ||
        output.armJointNames.size() != wrapped.result->arm_goal.size()) {
      output.success=false;output.errorReason="INVALID_OPTIMIZER_ARM_GOAL";
    } else {
      output.armGoal = Eigen::Map<const vector_t>(
          wrapped.result->arm_goal.data(), wrapped.result->arm_goal.size());
      if (!output.armGoal.allFinite()) {
        output.success=false;output.errorReason="INVALID_OPTIMIZER_ARM_GOAL";
      }
    }
    state->callback(std::move(output));
  };
  client_->async_send_goal(goal, options);
  return true;
}

}  // namespace ocs2::mobile_manipulator
