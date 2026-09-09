#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <string>

#include <ocs2_mobile_manipulator/ManipulatorModelInfo.h>
#include <ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h>
#include <ocs2_mobile_manipulator/model/RobotLayout.h>
#include <ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h>
#include <ocs2_mobile_manipulator_msgs/action/execute_dual_arm_manipulation.hpp>
#include <ocs2_msgs/msg/mpc_observation.hpp>
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ocs2::mobile_manipulator {

struct DualArmTaskActionServerSettings {
  std::string actionName = "execute_dual_arm_manipulation";
  std::string observationTopic = "mobile_manipulator_mpc_observation";
  std::string worldFrame = "world";
  double feedbackRate = 10.0;
  double timeout = 120.0;
  double basePositionTolerance = 0.10;
  double baseYawTolerance = 0.30;
  double eePositionTolerance = 0.05;
  double eeOrientationTolerance = 0.10;
  double armVelocityTolerance = 0.15;
  size_t successStableCycles = 5;
};

class DualArmTaskActionServer {
 public:
  using Action = ocs2_mobile_manipulator_msgs::action::ExecuteDualArmManipulation;
  using GoalHandle = rclcpp_action::ServerGoalHandle<Action>;

  DualArmTaskActionServer(
      rclcpp::Node::SharedPtr node,
      std::shared_ptr<MobileManipulatorReferenceManager> referenceManager,
      const PinocchioInterface& pinocchioInterface,
      ManipulatorModelInfo modelInfo,
      DualArmTaskActionServerSettings settings = {});

 private:
  struct Metrics {
    double basePositionError = 0.0;
    double baseYawError = 0.0;
    std::array<double, 2> eePositionError{};
    std::array<double, 2> eeOrientationError{};
    double armVelocityMax = std::numeric_limits<double>::infinity();
  };

  struct ActiveTask {
    std::shared_ptr<GoalHandle> goalHandle;
    std::array<Eigen::Isometry3d, 2> targets{
        Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};
    vector_t targetVector;
    std::chrono::steady_clock::time_point startTime;
    bool submitted = false;
    bool applied = false;
    size_t stableCycles = 0;
    size_t lastObservationSequence = 0;
    std::optional<scalar_t> previousObservationTime;
    vector_t previousArmState;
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
                         const std::array<Eigen::Isometry3d, 2>& targets);
  bool snapshotMatchesTargets(const ReferenceSnapshot& snapshot,
                              const std::array<Eigen::Isometry3d, 2>& targets) const;
  std::shared_ptr<Action::Result> makeResult(bool success, const std::string& message,
                                             const Metrics& metrics) const;

  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<MobileManipulatorReferenceManager> referenceManager_;
  ManipulatorModelInfo modelInfo_;
  RobotLayout layout_;
  PinocchioInterface pinocchioInterface_;
  MobileManipulatorPinocchioMapping pinocchioMapping_;
  std::array<size_t, 2> eeFrameIds_{};
  DualArmTaskActionServerSettings settings_;

  rclcpp_action::Server<Action>::SharedPtr actionServer_;
  rclcpp::Subscription<ocs2_msgs::msg::MpcObservation>::SharedPtr observationSubscription_;
  rclcpp::TimerBase::SharedPtr updateTimer_;

  std::mutex mutex_;
  std::optional<SystemObservation> latestObservation_;
  size_t observationSequence_ = 0;
  std::optional<ActiveTask> activeTask_;
};

}  // namespace ocs2::mobile_manipulator
