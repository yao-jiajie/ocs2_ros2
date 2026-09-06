#pragma once

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <Eigen/Geometry>
#include <ocs2_mobile_manipulator/ManipulatorModelInfo.h>
#include <ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h>
#include <ocs2_mobile_manipulator/model/RobotLayout.h>
#include <ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h>
#include <ocs2_mobile_manipulator_msgs/action/execute_mobile_manipulation.hpp>
#include <ocs2_msgs/msg/mpc_observation.hpp>
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ocs2::mobile_manipulator {

struct TaskActionServerSettings {
  std::string actionName = "execute_mobile_manipulation";
  std::string observationTopic = "mobile_manipulator_mpc_observation";
  std::string worldFrame = "world";
  double feedbackRate = 10.0;
  double timeout = 120.0;
  double eePositionTolerance = 0.05;
  double eeOrientationTolerance = 0.10;
  size_t successStableCycles = 5;
};

/**
 * Task-level asynchronous wrapper around the existing OCS2 reference manager.
 *
 * This class only submits TargetTrajectories and observes the immutable reference
 * snapshot. It never advances PhaseManager itself and never waits in the solver
 * thread. Canceling the ROS action stops orchestration/monitoring; it deliberately
 * does not replace the active OCS2 target in this first integration stage.
 */
class MobileManipulatorTaskActionServer {
 public:
  using Action = ocs2_mobile_manipulator_msgs::action::ExecuteMobileManipulation;
  using GoalHandle = rclcpp_action::ServerGoalHandle<Action>;

  MobileManipulatorTaskActionServer(
      rclcpp::Node::SharedPtr node,
      std::shared_ptr<MobileManipulatorReferenceManager> referenceManager,
      const PinocchioInterface& pinocchioInterface,
      ManipulatorModelInfo modelInfo,
      TaskActionServerSettings settings = {});

 private:
  struct Metrics {
    double basePositionError = 0.0;
    double baseYawError = 0.0;
    double eePositionError = 0.0;
    double eeOrientationError = 0.0;
  };

  struct ActiveTask {
    std::shared_ptr<GoalHandle> goalHandle;
    Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
    vector_t targetVector;
    std::chrono::steady_clock::time_point startTime;
    bool submitted = false;
    bool applied = false;
    size_t stableCycles = 0;
    std::string lastPhase;
    Metrics metrics;
  };

  rclcpp_action::GoalResponse handleGoal(
      const rclcpp_action::GoalUUID& uuid,
      std::shared_ptr<const Action::Goal> goal);
  rclcpp_action::CancelResponse handleCancel(const std::shared_ptr<GoalHandle> goalHandle);
  void handleAccepted(const std::shared_ptr<GoalHandle> goalHandle);
  void observationCallback(const ocs2_msgs::msg::MpcObservation& message);
  void updateTask();

  Metrics computeMetrics(const SystemObservation& observation,
                         const ReferenceSnapshot& snapshot,
                         const Eigen::Isometry3d& target);
  bool snapshotMatchesTarget(const ReferenceSnapshot& snapshot,
                             const Eigen::Isometry3d& target) const;
  std::shared_ptr<Action::Result> makeResult(bool success, const std::string& message,
                                             const Metrics& metrics) const;

  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<MobileManipulatorReferenceManager> referenceManager_;
  ManipulatorModelInfo modelInfo_;
  RobotLayout layout_;
  PinocchioInterface pinocchioInterface_;
  MobileManipulatorPinocchioMapping pinocchioMapping_;
  size_t eeFrameId_;
  TaskActionServerSettings settings_;

  rclcpp_action::Server<Action>::SharedPtr actionServer_;
  rclcpp::Subscription<ocs2_msgs::msg::MpcObservation>::SharedPtr observationSubscription_;
  rclcpp::TimerBase::SharedPtr updateTimer_;

  std::mutex mutex_;
  std::optional<SystemObservation> latestObservation_;
  std::optional<ActiveTask> activeTask_;
};

}  // namespace ocs2::mobile_manipulator
