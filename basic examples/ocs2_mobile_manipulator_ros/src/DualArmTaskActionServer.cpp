#include "ocs2_mobile_manipulator_ros/DualArmTaskActionServer.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

#include <ocs2_ros_interfaces/common/RosMsgConversions.h>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

namespace ocs2::mobile_manipulator {
namespace {

double wrappedYawError(double lhs, double rhs) {
  return std::abs(std::atan2(std::sin(lhs - rhs), std::cos(lhs - rhs)));
}

bool validWorldPose(const geometry_msgs::msg::PoseStamped& stamped,
                    const std::string& worldFrame) {
  const auto& pose = stamped.pose;
  const auto& orientation = pose.orientation;
  const double norm = std::sqrt(
      orientation.x * orientation.x + orientation.y * orientation.y +
      orientation.z * orientation.z + orientation.w * orientation.w);
  return stamped.header.frame_id == worldFrame &&
      std::isfinite(pose.position.x) && std::isfinite(pose.position.y) &&
      std::isfinite(pose.position.z) && std::isfinite(orientation.x) &&
      std::isfinite(orientation.y) && std::isfinite(orientation.z) &&
      std::isfinite(orientation.w) && std::abs(norm - 1.0) <= 1e-3;
}

Eigen::Isometry3d poseFromMessage(const geometry_msgs::msg::Pose& pose) {
  Eigen::Quaterniond orientation(pose.orientation.w, pose.orientation.x,
                                 pose.orientation.y, pose.orientation.z);
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.translation() << pose.position.x, pose.position.y, pose.position.z;
  result.linear() = orientation.normalized().toRotationMatrix();
  return result;
}

vector_t targetVectorFromPoses(const std::array<Eigen::Isometry3d, 2>& targets) {
  vector_t target(14);
  for (size_t hand = 0; hand < targets.size(); ++hand) {
    target.segment<3>(7 * hand) = targets[hand].translation();
    target.segment<4>(7 * hand + 3) =
        Eigen::Quaterniond(targets[hand].linear()).coeffs();
  }
  return target;
}

double rotationError(const Eigen::Matrix3d& actual, const Eigen::Matrix3d& target) {
  return std::abs(Eigen::AngleAxisd(actual.transpose() * target).angle());
}

}  // namespace

DualArmTaskActionServer::DualArmTaskActionServer(
    rclcpp::Node::SharedPtr node,
    std::shared_ptr<MobileManipulatorReferenceManager> referenceManager,
    const PinocchioInterface& pinocchioInterface,
    ManipulatorModelInfo modelInfo,
    DualArmTaskActionServerSettings settings)
    : node_(std::move(node)),
      referenceManager_(std::move(referenceManager)),
      modelInfo_(std::move(modelInfo)),
      layout_(modelInfo_),
      pinocchioInterface_(pinocchioInterface),
      pinocchioMapping_(modelInfo_),
      settings_(std::move(settings)) {
  if (!node_ || !referenceManager_ || modelInfo_.eeFrame1.empty()) {
    throw std::invalid_argument("Dual-arm Action server requires two end-effector frames.");
  }
  eeFrameIds_[0] = pinocchioInterface_.getModel().getFrameId(modelInfo_.eeFrame);
  eeFrameIds_[1] = pinocchioInterface_.getModel().getFrameId(modelInfo_.eeFrame1);
  if (eeFrameIds_[0] >= pinocchioInterface_.getModel().frames.size() ||
      eeFrameIds_[1] >= pinocchioInterface_.getModel().frames.size()) {
    throw std::invalid_argument("Dual-arm Action server end-effector frame is unknown.");
  }
  const auto positiveFinite = [](double value) {
    return std::isfinite(value) && value > 0.0;
  };
  if (!positiveFinite(settings_.feedbackRate) ||
      !positiveFinite(settings_.timeout) ||
      !positiveFinite(settings_.basePositionTolerance) ||
      !positiveFinite(settings_.baseYawTolerance) ||
      !positiveFinite(settings_.eePositionTolerance) ||
      !positiveFinite(settings_.eeOrientationTolerance) ||
      !positiveFinite(settings_.armVelocityTolerance) ||
      settings_.successStableCycles == 0) {
    throw std::invalid_argument("Dual-arm Action server settings must be positive.");
  }

  observationSubscription_ = node_->create_subscription<ocs2_msgs::msg::MpcObservation>(
      settings_.observationTopic, 1,
      std::bind(&DualArmTaskActionServer::observationCallback, this,
                std::placeholders::_1));
  actionServer_ = rclcpp_action::create_server<Action>(
      node_, settings_.actionName,
      std::bind(&DualArmTaskActionServer::handleGoal, this,
                std::placeholders::_1, std::placeholders::_2),
      std::bind(&DualArmTaskActionServer::handleCancel, this,
                std::placeholders::_1),
      std::bind(&DualArmTaskActionServer::handleAccepted, this,
                std::placeholders::_1));
  const auto period = std::chrono::duration<double>(1.0 / settings_.feedbackRate);
  updateTimer_ = node_->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&DualArmTaskActionServer::updateTask, this));
  RCLCPP_INFO(node_->get_logger(),
              "ExecuteDualArmManipulation Action ready: name=%s frame=%s",
              settings_.actionName.c_str(), settings_.worldFrame.c_str());
}

rclcpp_action::GoalResponse DualArmTaskActionServer::handleGoal(
    const rclcpp_action::GoalUUID&, std::shared_ptr<const Action::Goal> goal) {
  if (!validWorldPose(goal->left_target, settings_.worldFrame) ||
      !validWorldPose(goal->right_target, settings_.worldFrame)) {
    RCLCPP_ERROR(node_->get_logger(),
                 "[DualAction] goal_rejected reason=INVALID_WORLD_POSES");
    return rclcpp_action::GoalResponse::REJECT;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (activeTask_) {
    RCLCPP_WARN(node_->get_logger(),
                "[DualAction] goal_rejected reason=TASK_ALREADY_ACTIVE");
    return rclcpp_action::GoalResponse::REJECT;
  }
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse DualArmTaskActionServer::handleCancel(
    const std::shared_ptr<GoalHandle>) {
  return rclcpp_action::CancelResponse::ACCEPT;
}

void DualArmTaskActionServer::handleAccepted(
    const std::shared_ptr<GoalHandle> goalHandle) {
  ActiveTask task;
  task.goalHandle = goalHandle;
  task.targets[0] = poseFromMessage(goalHandle->get_goal()->left_target.pose);
  task.targets[1] = poseFromMessage(goalHandle->get_goal()->right_target.pose);
  task.targetVector = targetVectorFromPoses(task.targets);
  task.startTime = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    task.lastObservationSequence = observationSequence_;
    activeTask_ = std::move(task);
  }
  RCLCPP_INFO(node_->get_logger(),
              "[DualAction] task_start left=[%.6f %.6f %.6f] right=[%.6f %.6f %.6f]",
              goalHandle->get_goal()->left_target.pose.position.x,
              goalHandle->get_goal()->left_target.pose.position.y,
              goalHandle->get_goal()->left_target.pose.position.z,
              goalHandle->get_goal()->right_target.pose.position.x,
              goalHandle->get_goal()->right_target.pose.position.y,
              goalHandle->get_goal()->right_target.pose.position.z);
}

void DualArmTaskActionServer::observationCallback(
    const ocs2_msgs::msg::MpcObservation& message) {
  auto observation = ros_msg_conversions::readObservationMsg(message);
  std::lock_guard<std::mutex> lock(mutex_);
  latestObservation_ = std::move(observation);
  ++observationSequence_;
}

void DualArmTaskActionServer::updateTask() {
  if (!rclcpp::ok(node_->get_node_base_interface()->get_context())) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!activeTask_) {
    return;
  }
  auto& task = *activeTask_;
  if (!task.goalHandle || !task.goalHandle->is_active()) {
    activeTask_.reset();
    return;
  }
  if (task.goalHandle->is_canceling()) {
    if (task.submitted) {
      referenceManager_->requestHold("TASK_CANCELED", task.targetVector);
    }
    task.goalHandle->canceled(makeResult(false, "Task canceled; controlled hold requested.",
                                         task.metrics));
    RCLCPP_WARN(node_->get_logger(), "[DualAction] task_finish status=CANCELED");
    activeTask_.reset();
    return;
  }
  const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - task.startTime).count();
  if (elapsed > settings_.timeout) {
    if (task.submitted) {
      referenceManager_->requestHold("TASK_TIMEOUT", task.targetVector);
    }
    task.goalHandle->abort(makeResult(false, "Task timed out; controlled hold requested.",
                                      task.metrics));
    RCLCPP_ERROR(node_->get_logger(),
                 "[DualAction] task_finish status=ABORTED reason=TIMEOUT");
    activeTask_.reset();
    return;
  }
  if (!latestObservation_) {
    return;
  }
  if (task.lastObservationSequence == observationSequence_) {
    return;
  }
  task.lastObservationSequence = observationSequence_;

  const SystemObservation observation = *latestObservation_;
  auto snapshot = referenceManager_->snapshot();
  if (!task.submitted) {
    if (snapshot && snapshotMatchesTargets(*snapshot, task.targets)) {
      task.applied = true;
    } else {
      referenceManager_->setTargetTrajectories(TargetTrajectories(
          {observation.time}, {task.targetVector},
          {vector_t::Zero(modelInfo_.inputDim)}));
    }
    task.submitted = true;
  }

  snapshot = referenceManager_->snapshot();
  if (!snapshot) {
    return;
  }
  const bool matches = snapshotMatchesTargets(*snapshot, task.targets);
  if (matches && snapshot->taskFailed) {
    task.goalHandle->abort(makeResult(false, snapshot->failureReason, task.metrics));
    activeTask_.reset();
    return;
  }
  if (matches) {
    task.applied = true;
  } else if (task.applied) {
    task.goalHandle->abort(makeResult(false, "Task target was replaced externally.",
                                      task.metrics));
    RCLCPP_ERROR(node_->get_logger(),
                 "[DualAction] task_finish status=ABORTED reason=TARGET_REPLACED");
    activeTask_.reset();
    return;
  }

  task.metrics = computeMetrics(observation, *snapshot, task.targets);
  const vector_t measuredArm = layout_.getArmState(observation.state);
  if (task.previousObservationTime.has_value() &&
      observation.time > *task.previousObservationTime &&
      task.previousArmState.size() == measuredArm.size()) {
    task.metrics.armVelocityMax =
        ((measuredArm - task.previousArmState) /
         (observation.time - *task.previousObservationTime)).cwiseAbs().maxCoeff();
  }
  task.previousObservationTime = observation.time;
  task.previousArmState = measuredArm;
  const std::string phase = task.applied ? toString(snapshot->phase) : "WAITING_FOR_TARGET";
  if (phase != task.lastPhase) {
    RCLCPP_INFO(node_->get_logger(), "[DualAction] phase_update phase=%s", phase.c_str());
    task.lastPhase = phase;
  }
  auto feedback = std::make_shared<Action::Feedback>();
  feedback->phase = phase;
  feedback->base_position_error = task.metrics.basePositionError;
  feedback->base_yaw_error = task.metrics.baseYawError;
  feedback->ee_position_error = task.metrics.eePositionError;
  feedback->ee_orientation_error = task.metrics.eeOrientationError;
  try {
    task.goalHandle->publish_feedback(feedback);
  } catch (const std::exception& exception) {
    RCLCPP_WARN(node_->get_logger(), "[DualAction] feedback_publish_failed: %s",
                exception.what());
    activeTask_.reset();
    return;
  }

  const bool armReferenceComplete = snapshot->armTrajectory &&
      snapshot->armReferenceTime >= snapshot->armTrajectory->startTime +
                                        snapshot->armTrajectory->duration - 1e-9;
  const bool complete = task.applied && snapshot->phase == Phase::MANIPULATE &&
      snapshot->phaseProgress >= 1.0 - 1e-9 &&
      task.metrics.basePositionError <= settings_.basePositionTolerance &&
      task.metrics.baseYawError <= settings_.baseYawTolerance &&
      *std::max_element(task.metrics.eePositionError.begin(),
                        task.metrics.eePositionError.end()) <= settings_.eePositionTolerance &&
      *std::max_element(task.metrics.eeOrientationError.begin(),
                        task.metrics.eeOrientationError.end()) <= settings_.eeOrientationTolerance &&
      armReferenceComplete && task.metrics.armVelocityMax <= settings_.armVelocityTolerance;
  task.stableCycles = complete ? task.stableCycles + 1 : 0;
  if (task.stableCycles >= settings_.successStableCycles) {
    task.goalHandle->succeed(makeResult(true, "Dual-arm task completed.", task.metrics));
    RCLCPP_INFO(node_->get_logger(),
                "[DualAction] task_finish status=SUCCEEDED left_position_error=%.6f "
                "right_position_error=%.6f",
                task.metrics.eePositionError[0], task.metrics.eePositionError[1]);
    activeTask_.reset();
  }
}

DualArmTaskActionServer::Metrics DualArmTaskActionServer::computeMetrics(
    const SystemObservation& observation, const ReferenceSnapshot& snapshot,
    const std::array<Eigen::Isometry3d, 2>& targets) {
  layout_.checkState(observation.state);
  const Eigen::Vector3d basePose = layout_.getBasePose(observation.state);
  Metrics metrics;
  metrics.basePositionError =
      (basePose.head<2>() - snapshot.baseReference.head<2>()).norm();
  metrics.baseYawError = wrappedYawError(basePose.z(), snapshot.baseReference.z());
  const vector_t position = pinocchioMapping_.getPinocchioJointPosition(observation.state);
  pinocchio::forwardKinematics(pinocchioInterface_.getModel(),
                              pinocchioInterface_.getData(), position);
  pinocchio::updateFramePlacements(pinocchioInterface_.getModel(),
                                   pinocchioInterface_.getData());
  for (size_t hand = 0; hand < targets.size(); ++hand) {
    const auto& actual = pinocchioInterface_.getData().oMf[eeFrameIds_[hand]];
    metrics.eePositionError[hand] =
        (actual.translation() - targets[hand].translation()).norm();
    metrics.eeOrientationError[hand] =
        rotationError(actual.rotation(), targets[hand].rotation());
  }
  return metrics;
}

bool DualArmTaskActionServer::snapshotMatchesTargets(
    const ReferenceSnapshot& snapshot,
    const std::array<Eigen::Isometry3d, 2>& targets) const {
  if (!snapshot.taskTarget.dualArm) {
    return false;
  }
  for (size_t hand = 0; hand < targets.size(); ++hand) {
    const auto& snapshotTarget = snapshot.taskTarget.endEffectorTarget(hand);
    if ((snapshotTarget.translation() - targets[hand].translation()).norm() >= 1e-6 ||
        rotationError(snapshotTarget.rotation(), targets[hand].rotation()) >= 1e-6) {
      return false;
    }
  }
  return true;
}

std::shared_ptr<DualArmTaskActionServer::Action::Result>
DualArmTaskActionServer::makeResult(
    bool success, const std::string& message, const Metrics& metrics) const {
  auto result = std::make_shared<Action::Result>();
  result->success = success;
  result->message = message;
  result->final_position_error = metrics.eePositionError;
  result->final_orientation_error = metrics.eeOrientationError;
  return result;
}

}  // namespace ocs2::mobile_manipulator
