#include "ocs2_mobile_manipulator_ros/MobileManipulatorTaskActionServer.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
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

bool finitePose(const geometry_msgs::msg::Pose& pose) {
  return std::isfinite(pose.position.x) && std::isfinite(pose.position.y) &&
         std::isfinite(pose.position.z) && std::isfinite(pose.orientation.x) &&
         std::isfinite(pose.orientation.y) && std::isfinite(pose.orientation.z) &&
         std::isfinite(pose.orientation.w);
}

Eigen::Isometry3d poseFromGoal(const geometry_msgs::msg::Pose& pose) {
  Eigen::Quaterniond orientation(pose.orientation.w, pose.orientation.x,
                                 pose.orientation.y, pose.orientation.z);
  orientation.normalize();
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
  result.linear() = orientation.toRotationMatrix();
  return result;
}

vector_t targetVectorFromPose(const Eigen::Isometry3d& pose) {
  const Eigen::Quaterniond orientation(pose.linear());
  return (vector_t(7) << pose.translation(), orientation.coeffs()).finished();
}

}  // namespace

MobileManipulatorTaskActionServer::MobileManipulatorTaskActionServer(
    rclcpp::Node::SharedPtr node,
    std::shared_ptr<MobileManipulatorReferenceManager> referenceManager,
    const PinocchioInterface& pinocchioInterface,
    ManipulatorModelInfo modelInfo,
    TaskActionServerSettings settings)
    : node_(std::move(node)),
      referenceManager_(std::move(referenceManager)),
      modelInfo_(std::move(modelInfo)),
      layout_(modelInfo_),
      pinocchioInterface_(pinocchioInterface),
      pinocchioMapping_(modelInfo_),
      eeFrameId_(pinocchioInterface_.getModel().getFrameId(modelInfo_.eeFrame)),
      settings_(std::move(settings)) {
  if (!node_ || !referenceManager_) {
    throw std::invalid_argument("Task Action server requires valid node and ReferenceManager.");
  }
  if (modelInfo_.manipulatorModelType != ManipulatorModelType::WheelBasedMobileManipulator) {
    throw std::invalid_argument("ExecuteMobileManipulation v1 supports the wheel-based single-arm model only.");
  }
  if (settings_.feedbackRate <= 0.0 || settings_.timeout <= 0.0 ||
      settings_.eePositionTolerance <= 0.0 || settings_.eeOrientationTolerance <= 0.0 ||
      settings_.successStableCycles == 0) {
    throw std::invalid_argument("Task Action server settings must be positive.");
  }

  observationSubscription_ = node_->create_subscription<ocs2_msgs::msg::MpcObservation>(
      settings_.observationTopic, 1,
      std::bind(&MobileManipulatorTaskActionServer::observationCallback, this,
                std::placeholders::_1));

  actionServer_ = rclcpp_action::create_server<Action>(
      node_, settings_.actionName,
      std::bind(&MobileManipulatorTaskActionServer::handleGoal, this,
                std::placeholders::_1, std::placeholders::_2),
      std::bind(&MobileManipulatorTaskActionServer::handleCancel, this,
                std::placeholders::_1),
      std::bind(&MobileManipulatorTaskActionServer::handleAccepted, this,
                std::placeholders::_1));

  const auto period = std::chrono::duration<double>(1.0 / settings_.feedbackRate);
  updateTimer_ = node_->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&MobileManipulatorTaskActionServer::updateTask, this));

  RCLCPP_INFO(node_->get_logger(),
              "ExecuteMobileManipulation Action server ready: name=%s frame=%s",
              settings_.actionName.c_str(), settings_.worldFrame.c_str());
}

rclcpp_action::GoalResponse MobileManipulatorTaskActionServer::handleGoal(
    const rclcpp_action::GoalUUID&, std::shared_ptr<const Action::Goal> goal) {
  const auto& stamped = goal->target_pose;
  const auto& q = stamped.pose.orientation;
  const double quaternionNorm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (stamped.header.frame_id != settings_.worldFrame || !finitePose(stamped.pose) ||
      quaternionNorm < 1e-9) {
    RCLCPP_ERROR(node_->get_logger(),
                 "[Action] goal_rejected reason=INVALID_WORLD_POSE frame=%s",
                 stamped.header.frame_id.c_str());
    return rclcpp_action::GoalResponse::REJECT;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (activeTask_.has_value()) {
    RCLCPP_WARN(node_->get_logger(), "[Action] goal_rejected reason=TASK_ALREADY_ACTIVE");
    return rclcpp_action::GoalResponse::REJECT;
  }
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse MobileManipulatorTaskActionServer::handleCancel(
    const std::shared_ptr<GoalHandle>) {
  return rclcpp_action::CancelResponse::ACCEPT;
}

void MobileManipulatorTaskActionServer::handleAccepted(
    const std::shared_ptr<GoalHandle> goalHandle) {
  ActiveTask task;
  task.goalHandle = goalHandle;
  task.target = poseFromGoal(goalHandle->get_goal()->target_pose.pose);
  task.targetVector = targetVectorFromPose(task.target);
  task.startTime = std::chrono::steady_clock::now();

  {
    std::lock_guard<std::mutex> lock(mutex_);
    activeTask_ = std::move(task);
  }

  const auto& position = goalHandle->get_goal()->target_pose.pose.position;
  RCLCPP_INFO(node_->get_logger(),
              "[Action] task_start target=[%.9f %.9f %.9f]",
              position.x, position.y, position.z);
}

void MobileManipulatorTaskActionServer::observationCallback(
    const ocs2_msgs::msg::MpcObservation& message) {
  auto observation = ros_msg_conversions::readObservationMsg(message);
  std::lock_guard<std::mutex> lock(mutex_);
  latestObservation_ = std::move(observation);
}

void MobileManipulatorTaskActionServer::updateTask() {
  if (!rclcpp::ok(node_->get_node_base_interface()->get_context())) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!activeTask_.has_value()) {
    return;
  }

  auto& task = *activeTask_;
  // A client may disappear while the executor is shutting down. Calling
  // publish_feedback() on an inactive goal handle throws from rcl_action.
  if (!task.goalHandle || !task.goalHandle->is_active()) {
    activeTask_.reset();
    return;
  }
  if (task.goalHandle->is_canceling()) {
    if (task.submitted) {
      referenceManager_->requestHold("TASK_CANCELED", task.targetVector);
    }
    const std::string message = task.submitted
        ? "Task canceled; controlled hold requested."
        : "Task canceled before submission.";
    task.goalHandle->canceled(makeResult(false, message, task.metrics));
    RCLCPP_WARN(node_->get_logger(), "[Action] task_finish status=CANCELED");
    activeTask_.reset();
    return;
  }

  const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - task.startTime).count();
  if (elapsed > settings_.timeout) {
    if (task.submitted) {
      referenceManager_->requestHold("TASK_TIMEOUT", task.targetVector);
    }
    task.goalHandle->abort(makeResult(false, "Task timed out; controlled hold requested.", task.metrics));
    RCLCPP_ERROR(node_->get_logger(), "[Action] task_finish status=ABORTED reason=TIMEOUT");
    activeTask_.reset();
    return;
  }

  if (!latestObservation_.has_value()) {
    return;
  }

  const SystemObservation observation = *latestObservation_;
  auto snapshot = referenceManager_->snapshot();
  if (!task.submitted) {
    // Adopting an already-active target makes the Action wrapper idempotent. In
    // particular, the default BT test can monitor DummyMRT's automatic initial
    // target without restarting the optimizer or PhaseManager.
    if (snapshot && snapshotMatchesTarget(*snapshot, task.target)) {
      task.applied = true;
    } else {
      TargetTrajectories targetTrajectories(
          {observation.time}, {task.targetVector},
          {vector_t::Zero(modelInfo_.inputDim)});
      referenceManager_->setTargetTrajectories(std::move(targetTrajectories));
    }
    task.submitted = true;
  }

  snapshot = referenceManager_->snapshot();
  if (!snapshot) {
    return;
  }

  const bool matches = snapshotMatchesTarget(*snapshot, task.target);
  if (matches && snapshot->taskFailed) {
    task.goalHandle->abort(makeResult(false, snapshot->failureReason, task.metrics));
    activeTask_.reset();
    return;
  }
  if (matches) {
    task.applied = true;
  } else if (task.applied) {
    task.goalHandle->abort(makeResult(false, "Task target was replaced externally.", task.metrics));
    RCLCPP_ERROR(node_->get_logger(),
                 "[Action] task_finish status=ABORTED reason=TARGET_REPLACED");
    activeTask_.reset();
    return;
  }

  task.metrics = computeMetrics(observation, *snapshot, task.target);
  const std::string phase = task.applied ? toString(snapshot->phase) : "WAITING_FOR_TARGET";
  if (phase != task.lastPhase) {
    RCLCPP_INFO(node_->get_logger(), "[Action] phase_update phase=%s", phase.c_str());
    task.lastPhase = phase;
  }

  auto feedback = std::make_shared<Action::Feedback>();
  feedback->phase = phase;
  feedback->base_position_error = task.metrics.basePositionError;
  feedback->base_yaw_error = task.metrics.baseYawError;
  feedback->ee_position_error = task.metrics.eePositionError;
  feedback->ee_orientation_error = task.metrics.eeOrientationError;
  if (task.goalHandle->is_active()) {
    try {
      task.goalHandle->publish_feedback(feedback);
    } catch (const std::exception& ex) {
      RCLCPP_WARN(node_->get_logger(), "[Action] feedback_publish_failed: %s", ex.what());
      activeTask_.reset();
      return;
    }
  }

  const bool complete = task.applied && snapshot->phase == Phase::MANIPULATE &&
      snapshot->phaseProgress >= 1.0 - 1e-9 &&
      task.metrics.eePositionError <= settings_.eePositionTolerance &&
      task.metrics.eeOrientationError <= settings_.eeOrientationTolerance;
  task.stableCycles = complete ? task.stableCycles + 1 : 0;
  if (task.stableCycles >= settings_.successStableCycles) {
    task.goalHandle->succeed(makeResult(true, "Task completed.", task.metrics));
    RCLCPP_INFO(node_->get_logger(),
                "[Action] task_finish status=SUCCEEDED ee_position_error=%.6f "
                "ee_orientation_error=%.6f",
                task.metrics.eePositionError, task.metrics.eeOrientationError);
    activeTask_.reset();
  }
}

MobileManipulatorTaskActionServer::Metrics MobileManipulatorTaskActionServer::computeMetrics(
    const SystemObservation& observation, const ReferenceSnapshot& snapshot,
    const Eigen::Isometry3d& target) {
  layout_.checkState(observation.state);
  const Eigen::Vector3d basePose = layout_.getBasePose(observation.state);

  Metrics metrics;
  metrics.basePositionError =
      (basePose.head<2>() - snapshot.baseReference.head<2>()).norm();
  metrics.baseYawError = wrappedYawError(basePose.z(), snapshot.baseReference.z());

  const vector_t q = pinocchioMapping_.getPinocchioJointPosition(observation.state);
  pinocchio::forwardKinematics(pinocchioInterface_.getModel(),
                              pinocchioInterface_.getData(), q);
  pinocchio::updateFramePlacements(pinocchioInterface_.getModel(),
                                   pinocchioInterface_.getData());
  const auto& worldToEe = pinocchioInterface_.getData().oMf[eeFrameId_];
  metrics.eePositionError = (worldToEe.translation() - target.translation()).norm();
  const Eigen::Matrix3d relativeRotation = worldToEe.rotation().transpose() * target.rotation();
  metrics.eeOrientationError = std::abs(Eigen::AngleAxisd(relativeRotation).angle());
  return metrics;
}

bool MobileManipulatorTaskActionServer::snapshotMatchesTarget(
    const ReferenceSnapshot& snapshot, const Eigen::Isometry3d& target) const {
  const double positionError =
      (snapshot.taskTarget.leftEe.translation() - target.translation()).norm();
  const Eigen::Matrix3d relativeRotation =
      snapshot.taskTarget.leftEe.rotation().transpose() * target.rotation();
  const double orientationError = std::abs(Eigen::AngleAxisd(relativeRotation).angle());
  return positionError < 1e-6 && orientationError < 1e-6;
}

std::shared_ptr<MobileManipulatorTaskActionServer::Action::Result>
MobileManipulatorTaskActionServer::makeResult(
    bool success, const std::string& message, const Metrics& metrics) const {
  auto result = std::make_shared<Action::Result>();
  result->success = success;
  result->message = message;
  result->final_position_error = metrics.eePositionError;
  result->final_orientation_error = metrics.eeOrientationError;
  return result;
}

}  // namespace ocs2::mobile_manipulator
