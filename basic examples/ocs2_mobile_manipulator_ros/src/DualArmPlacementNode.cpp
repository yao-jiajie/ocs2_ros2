#include "ocs2_mobile_manipulator_ros/DualArmPlacementNode.h"

#include <atomic>
#include <thread>
#include <boost/property_tree/info_parser.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <base_placement_optimizer/action/optimize_dual_placement.hpp>
#include <ocs2_mobile_manipulator/FactoryFunctions.h>
#include <ocs2_mobile_manipulator/reference/DualArmPlacementPlanner.h>

namespace ocs2::mobile_manipulator {
namespace {
using Action = base_placement_optimizer::action::OptimizeDualPlacement;
using Handle = rclcpp_action::ServerGoalHandle<Action>;

class DualArmPlacementNode final : public rclcpp::Node {
 public:
  explicit DualArmPlacementNode(const rclcpp::NodeOptions& options) : Node("grwv_placement_optimizer", options) {
    const auto taskFile = declare_parameter<std::string>("task_file", "");
    const auto urdfFile = declare_parameter<std::string>("urdf_file", "");
    const auto placementFile = declare_parameter<std::string>("placement_file", "");
    worldFrame_ = declare_parameter<std::string>("world_frame", "world");
    const auto actionName = declare_parameter<std::string>("action_name", "/grwv/optimize_dual_placement");
    if (worldFrame_.empty()) throw std::invalid_argument("world_frame must not be empty.");
    boost::property_tree::ptree pt;
    boost::property_tree::read_info(taskFile, pt);
    const auto type = loadManipulatorType(taskFile, "model_information.manipulatorModelType");
    auto pin = createPinocchioInterface(urdfFile, type);
    const auto info = createManipulatorModelInfo(pin, type, pt.get<std::string>("model_information.baseFrame"),
        pt.get<std::string>("model_information.eeFrame"), pt.get<std::string>("model_information.eeFrame1"));
    auto config = std::make_shared<RobotTaskConfig>(*loadRobotTaskConfig(taskFile, info));
    // Batch2 path validation uses the same conservative limits as the Batch1 fixture.
    config->armMotion.referenceVelocity = declare_parameter<double>("reference_velocity", 0.4);
    config->armMotion.referenceAcceleration = declare_parameter<double>("reference_acceleration", 0.8);
    for (const double value : {config->armMotion.referenceVelocity, config->armMotion.referenceAcceleration})
      if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("Reference motion limits must be positive.");
    planner_ = std::make_unique<DualArmPlacementPlanner>(std::move(pin), config, loadDualArmPlacementSettings(placementFile, info));
    server_ = rclcpp_action::create_server<Action>(this, actionName,
        [this](const rclcpp_action::GoalUUID&, std::shared_ptr<const Action::Goal> goal) {
          bool expected = false;
          if (!busy_.compare_exchange_strong(expected, true)) return rclcpp_action::GoalResponse::REJECT;
          try { planner_->validateRequest(convert(*goal)); }
          catch (const std::exception& e) {
            RCLCPP_WARN(get_logger(), "Rejected placement goal: %s", e.what()); busy_ = false;
            return rclcpp_action::GoalResponse::REJECT;
          }
          return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](const std::shared_ptr<Handle>) { return rclcpp_action::CancelResponse::ACCEPT; },
        [this](const std::shared_ptr<Handle> handle) {
          if (worker_.joinable()) worker_.join();
          worker_ = std::thread([this, handle] { execute(handle); });
        });
    RCLCPP_INFO(get_logger(), "Dual placement Action ready: %s (kinematic search; no collision checking)", actionName.c_str());
  }

  ~DualArmPlacementNode() override {
    stopping_ = true;
    if (worker_.joinable()) worker_.join();
  }

 private:
  Eigen::Isometry3d transform(const geometry_msgs::msg::PoseStamped& message) const {
    if (message.header.frame_id != worldFrame_) throw std::invalid_argument("All poses must use world_frame=" + worldFrame_);
    const auto& q = message.pose.orientation;
    Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
    if (!rotation.coeffs().allFinite() || std::abs(rotation.norm() - 1.0) > 1e-3)
      throw std::invalid_argument("Pose quaternion must be finite and normalized (xyzw).");
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() << message.pose.position.x, message.pose.position.y, message.pose.position.z;
    if (!pose.translation().allFinite()) throw std::invalid_argument("Pose position must be finite.");
    pose.linear() = rotation.normalized().toRotationMatrix();
    return pose;
  }

  DualArmPlacementRequest convert(const Action::Goal& goal) const {
    DualArmPlacementRequest request;
    request.targets = {transform(goal.left_target), transform(goal.right_target)};
    const auto base = transform(goal.current_base);
    if (std::abs(base.translation().z()) > 1e-6 ||
        (base.linear().col(2) - Eigen::Vector3d::UnitZ()).norm() > 1e-6)
      throw std::invalid_argument("current_base must be a planar SE(2) pose.");
    request.currentBase << base.translation().x(), base.translation().y(), std::atan2(base.linear()(1, 0), base.linear()(0, 0));
    request.jointNames = goal.joint_names;
    request.jointPositions = Eigen::Map<const vector_t>(goal.joint_positions.data(), goal.joint_positions.size());
    return request;
  }

  void execute(const std::shared_ptr<Handle>& handle) {
    auto response = std::make_shared<Action::Result>();
    try {
      const auto result = planner_->search(convert(*handle->get_goal()),
          [this, handle] { return stopping_ || !rclcpp::ok(get_node_base_interface()->get_context()) || handle->is_canceling(); },
          [handle](size_t evaluated, size_t feasible, double radius) {
            auto feedback = std::make_shared<Action::Feedback>();
            feedback->candidates_evaluated = evaluated; feedback->feasible_candidates = feasible; feedback->current_radius = radius;
            handle->publish_feedback(feedback);
          });
      response->success = result.success(); response->status = static_cast<uint8_t>(result.status);
      response->reason = result.reason; response->search_stop = result.searchStop;
      response->position_error = result.positionError; response->orientation_error = result.orientationError;
      response->min_joint_margin = result.minJointMargin; response->quality = result.quality;
      response->estimated_motion_time = result.motionTime; response->reference_duration = result.referenceDuration;
      response->candidates_evaluated = result.candidatesEvaluated; response->feasible_candidates = result.feasibleCandidates;
      response->ik_calls = result.ikCalls; response->evaluated_radii = result.evaluatedRadii;
      response->search_complete = result.searchComplete; response->elapsed_seconds = result.elapsedSeconds;
      if (result.success()) {
        response->base_pose.header.frame_id = worldFrame_; response->base_pose.header.stamp = now();
        response->base_pose.pose.position.x = result.basePose.x(); response->base_pose.pose.position.y = result.basePose.y();
        response->base_pose.pose.orientation.z = std::sin(result.basePose.z() / 2);
        response->base_pose.pose.orientation.w = std::cos(result.basePose.z() / 2);
        response->joint_names = result.jointNames;
        response->joint_goal.assign(result.jointGoal.data(), result.jointGoal.data() + result.jointGoal.size());
        response->preparation_posture.assign(result.preparationPosture.data(), result.preparationPosture.data() + result.preparationPosture.size());
        response->torso_hypothesis = result.torsoHypothesis;
      }
    } catch (const std::exception& e) {
      response->success = false; response->status = Action::Result::INVALID_REQUEST; response->reason = e.what();
    }
    // Completion must release the single-goal slot before delivering the result:
    // a client may submit the next task immediately in its result callback.
    busy_ = false;
    try {
      if (handle->is_canceling()) {
        *response = Action::Result(); response->status = Action::Result::CANCELED;
        response->reason = "Placement search canceled."; response->search_stop = "canceled";
        handle->canceled(response);
      } else if (response->success) handle->succeed(response);
      else handle->abort(response);
    } catch (const std::exception& e) { RCLCPP_WARN(get_logger(), "Could not deliver Action result: %s", e.what()); }
  }

  std::string worldFrame_;
  std::unique_ptr<DualArmPlacementPlanner> planner_;
  rclcpp_action::Server<Action>::SharedPtr server_;
  std::thread worker_;
  std::atomic<bool> busy_{false}, stopping_{false};
};
}  // namespace

rclcpp::Node::SharedPtr makeDualArmPlacementNode(const rclcpp::NodeOptions& options) {
  return std::make_shared<DualArmPlacementNode>(options);
}
}  // namespace ocs2::mobile_manipulator
