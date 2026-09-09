#include "ocs2_mobile_manipulator_ros/DualArmPlacementOptimizerActionClient.h"

#include <atomic>
#include <cmath>

#include <Eigen/Geometry>

namespace ocs2::mobile_manipulator {
namespace {

void setPose(const Eigen::Isometry3d& pose, const std::string& frame,
             const rclcpp::Time& stamp, geometry_msgs::msg::PoseStamped& message) {
  message.header.frame_id = frame;
  message.header.stamp = stamp;
  message.pose.position.x = pose.translation().x();
  message.pose.position.y = pose.translation().y();
  message.pose.position.z = pose.translation().z();
  const Eigen::Quaterniond orientation(pose.linear());
  message.pose.orientation.x = orientation.x();
  message.pose.orientation.y = orientation.y();
  message.pose.orientation.z = orientation.z();
  message.pose.orientation.w = orientation.w();
}

}  // namespace

DualArmPlacementOptimizerActionClient::DualArmPlacementOptimizerActionClient(
    rclcpp::Node::SharedPtr node, std::string worldFrame, std::string actionName)
    : node_(std::move(node)), worldFrame_(std::move(worldFrame)),
      client_(rclcpp_action::create_client<Action>(node_, std::move(actionName))) {}

bool DualArmPlacementOptimizerActionClient::request(
    const MobileManipulatorTarget& target, Completion completion,
    std::string& rejectionReason) {
  if (!target.dualArm) {
    rejectionReason = "DUAL_ACTION_REQUIRES_TWO_TARGETS";
    return false;
  }
  if (!target.currentBasePose.allFinite() ||
      !target.leftEe.matrix().allFinite() || !target.rightEe.matrix().allFinite() ||
      target.armJointNames.empty() ||
      target.armSeed.size() != static_cast<Eigen::Index>(target.armJointNames.size()) ||
      !target.armSeed.allFinite()) {
    rejectionReason = "INVALID_DUAL_PLACEMENT_REQUEST";
    return false;
  }
  if (!client_->action_server_is_ready()) {
    rejectionReason = "ACTION_SERVER_UNAVAILABLE";
    RCLCPP_WARN(node_->get_logger(), "OptimizeDualPlacement Action server unavailable.");
    return false;
  }

  Action::Goal goal;
  const auto stamp = node_->now();
  setPose(target.leftEe, worldFrame_, stamp, goal.left_target);
  setPose(target.rightEe, worldFrame_, stamp, goal.right_target);
  Eigen::Isometry3d currentBase = Eigen::Isometry3d::Identity();
  currentBase.translation().head<2>() = target.currentBasePose.head<2>();
  currentBase.linear() = Eigen::AngleAxisd(target.currentBasePose.z(),
                                            Eigen::Vector3d::UnitZ()).toRotationMatrix();
  setPose(currentBase, worldFrame_, stamp, goal.current_base);
  goal.joint_names = target.armJointNames;
  goal.joint_positions.assign(target.armSeed.data(),
                              target.armSeed.data() + target.armSeed.size());

  struct CompletionState {
    explicit CompletionState(Completion callback) : callback(std::move(callback)) {}
    Completion callback;
    std::atomic_bool completed{false};
  };
  auto state = std::make_shared<CompletionState>(std::move(completion));
  const Eigen::Vector2d targetCenter = 0.5 *
      (target.leftEe.translation().head<2>() + target.rightEe.translation().head<2>());
  rclcpp_action::Client<Action>::SendGoalOptions options;
  options.goal_response_callback = [state](auto goalHandle) {
    if (!goalHandle && !state->completed.exchange(true)) {
      OptimizedBasePlacement output;
      output.errorReason = "GOAL_REJECTED";
      state->callback(std::move(output));
    }
  };
  options.result_callback = [state, expectedFrame = worldFrame_,
                             targetCenter](const auto& wrapped) {
    if (state->completed.exchange(true)) {
      return;
    }
    OptimizedBasePlacement output;
    if (!wrapped.result || wrapped.code != rclcpp_action::ResultCode::SUCCEEDED ||
        !wrapped.result->success) {
      output.errorReason = wrapped.result && !wrapped.result->reason.empty()
          ? wrapped.result->reason : "ACTION_RESULT_FAILED";
      state->callback(std::move(output));
      return;
    }
    if (wrapped.result->base_pose.header.frame_id != expectedFrame) {
      output.errorReason = "UNEXPECTED_RESULT_FRAME:" +
                           wrapped.result->base_pose.header.frame_id;
      state->callback(std::move(output));
      return;
    }
    const auto& pose = wrapped.result->base_pose.pose;
    Eigen::Quaterniond orientation(pose.orientation.w, pose.orientation.x,
                                   pose.orientation.y, pose.orientation.z);
    if (!std::isfinite(pose.position.x) || !std::isfinite(pose.position.y) ||
        !orientation.coeffs().allFinite() || orientation.norm() < 1e-9) {
      output.errorReason = "NONFINITE_BASE_POSE";
      state->callback(std::move(output));
      return;
    }
    const Eigen::Matrix3d rotation = orientation.normalized().toRotationMatrix();
    output.basePose << pose.position.x, pose.position.y,
        std::atan2(rotation(1, 0), rotation(0, 0));
    output.armJointNames = wrapped.result->joint_names;
    if (wrapped.result->joint_goal.empty() ||
        wrapped.result->joint_goal.size() != output.armJointNames.size() ||
        wrapped.result->preparation_posture.size() != output.armJointNames.size()) {
      output.errorReason = "INVALID_DUAL_OPTIMIZER_JOINT_RESULT";
      state->callback(std::move(output));
      return;
    }
    output.armGoal = Eigen::Map<const vector_t>(wrapped.result->joint_goal.data(),
                                                wrapped.result->joint_goal.size());
    output.preparationPosture = Eigen::Map<const vector_t>(
        wrapped.result->preparation_posture.data(),
        wrapped.result->preparation_posture.size());
    if (!output.basePose.allFinite() || !output.armGoal.allFinite() ||
        !output.preparationPosture.allFinite()) {
      output.errorReason = "NONFINITE_DUAL_OPTIMIZER_RESULT";
      state->callback(std::move(output));
      return;
    }
    output.success = true;
    output.radialDistance =
        (output.basePose.head<2>() - targetCenter).norm();
    output.quality = wrapped.result->quality;
    output.estimatedMotionTime = wrapped.result->estimated_motion_time;
    output.torsoHypothesis = wrapped.result->torso_hypothesis;
    state->callback(std::move(output));
  };
  client_->async_send_goal(goal, options);
  return true;
}

}  // namespace ocs2::mobile_manipulator
