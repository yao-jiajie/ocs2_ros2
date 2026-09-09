#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <gtest/gtest.h>
#include <ocs2_mobile_manipulator/FactoryFunctions.h>
#include <ocs2_mobile_manipulator/reference/ArmReferencePlanner.h>
#include <ocs2_ros_interfaces/common/RosMsgConversions.h>
#include <rclcpp_action/rclcpp_action.hpp>

#include "ocs2_mobile_manipulator_ros/DualArmTaskActionServer.h"

namespace ocs2::mobile_manipulator {
namespace {
using namespace std::chrono_literals;
using Action = ocs2_mobile_manipulator_msgs::action::ExecuteDualArmManipulation;

TEST(DualArmTaskAction, CancelRequestsMeasuredControlledHold) {
  rclcpp::init(0, nullptr);
  const auto core = ament_index_cpp::get_package_share_directory("ocs2_mobile_manipulator");
  const auto assets = ament_index_cpp::get_package_share_directory("ocs2_robotic_assets");
  const auto taskFile = core + "/config/grwv1_0_0/task.info";
  const auto urdfFile = assets +
      "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf";
  auto pinocchio = createPinocchioInterface(
      urdfFile, ManipulatorModelType::WheelBasedMobileManipulator);
  const auto info = createManipulatorModelInfo(
      pinocchio, ManipulatorModelType::WheelBasedMobileManipulator,
      "base_link", "left_end_effector_link", "right_end_effector_link");
  auto config = std::make_shared<RobotTaskConfig>(
      *loadRobotTaskConfig(taskFile, info));
  auto manager = std::make_shared<MobileManipulatorReferenceManager>(config);
  ArmReferencePlanner kinematics(pinocchio, config);

  auto serverNode = std::make_shared<rclcpp::Node>("dual_task_action_test_server");
  auto clientNode = std::make_shared<rclcpp::Node>("dual_task_action_test_client");
  DualArmTaskActionServerSettings settings;
  settings.actionName = "/grwv_batch3_test/execute";
  settings.observationTopic = "/grwv_batch3_test/observation";
  settings.feedbackRate = 100.0;
  auto server = std::make_shared<DualArmTaskActionServer>(
      serverNode, manager, pinocchio, info, settings);
  auto client = rclcpp_action::create_client<Action>(clientNode, settings.actionName);
  auto observationPublisher = clientNode->create_publisher<ocs2_msgs::msg::MpcObservation>(
      settings.observationTopic, 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(serverNode);
  executor.add_node(clientNode);
  std::thread spin([&executor] { executor.spin(); });
  ASSERT_TRUE(client->wait_for_action_server(5s));

  SystemObservation observation;
  observation.time = 0.0;
  observation.state.resize(info.stateDim);
  observation.state << Eigen::Vector3d::Zero(), config->readyPosture;
  observation.input = vector_t::Zero(info.inputDim);
  const auto targets = kinematics.endEffectorPoses(observation.state);
  const auto poseMessage = [](const Eigen::Isometry3d& pose) {
    geometry_msgs::msg::PoseStamped message;
    message.header.frame_id = "world";
    message.pose.position.x = pose.translation().x();
    message.pose.position.y = pose.translation().y();
    message.pose.position.z = pose.translation().z();
    const Eigen::Quaterniond orientation(pose.linear());
    message.pose.orientation.x = orientation.x();
    message.pose.orientation.y = orientation.y();
    message.pose.orientation.z = orientation.z();
    message.pose.orientation.w = orientation.w();
    return message;
  };
  Action::Goal goal;
  goal.left_target = poseMessage(targets[0]);
  goal.right_target = poseMessage(targets[1]);
  std::promise<void> feedbackPromise;
  auto feedbackFuture = feedbackPromise.get_future();
  std::atomic_bool feedbackReceived{false};
  rclcpp_action::Client<Action>::SendGoalOptions options;
  options.feedback_callback = [&feedbackPromise, &feedbackReceived](auto, const auto&) {
    if (!feedbackReceived.exchange(true)) {
      feedbackPromise.set_value();
    }
  };
  auto submitted = client->async_send_goal(goal, options);
  ASSERT_EQ(submitted.wait_for(5s), std::future_status::ready);
  auto handle = submitted.get();
  ASSERT_NE(handle, nullptr);
  for (int attempt = 0; attempt < 20 &&
       feedbackFuture.wait_for(20ms) != std::future_status::ready; ++attempt) {
    observationPublisher->publish(ros_msg_conversions::createObservationMsg(observation));
    std::this_thread::sleep_for(20ms);
  }
  ASSERT_EQ(feedbackFuture.wait_for(1s), std::future_status::ready);
  auto resultFuture = client->async_get_result(handle);
  auto cancelFuture = client->async_cancel_goal(handle);
  ASSERT_EQ(cancelFuture.wait_for(5s), std::future_status::ready);
  ASSERT_EQ(resultFuture.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(resultFuture.get().code, rclcpp_action::ResultCode::CANCELED);

  manager->preSolverRun(0.1, 1.1, observation.state);
  ASSERT_TRUE(manager->snapshot()->taskFailed);
  EXPECT_EQ(manager->snapshot()->failureReason, "TASK_CANCELED");
  EXPECT_TRUE(manager->snapshot()->baseReference.isApprox(
      observation.state.head<3>(), 1e-12));
  EXPECT_TRUE(manager->snapshot()->readyPosture.isApprox(
      observation.state.tail(21), 1e-12));

  executor.cancel();
  if (spin.joinable()) {
    spin.join();
  }
  executor.remove_node(serverNode);
  executor.remove_node(clientNode);
  server.reset();
  client.reset();
  observationPublisher.reset();
  serverNode.reset();
  clientNode.reset();
  rclcpp::shutdown();
}

TEST(DualArmTaskAction, SuccessRequiresFreshSettledObservations) {
  class ImmediateDualOptimizer final : public BasePlacementOptimizerInterface {
   public:
    explicit ImmediateDualOptimizer(OptimizedBasePlacement result)
        : result_(std::move(result)) {}
    bool request(const MobileManipulatorTarget&, Completion completion,
                 std::string&) override {
      completion(result_);
      return true;
    }
    OptimizedBasePlacement result_;
  };

  rclcpp::init(0, nullptr);
  const auto core = ament_index_cpp::get_package_share_directory("ocs2_mobile_manipulator");
  const auto assets = ament_index_cpp::get_package_share_directory("ocs2_robotic_assets");
  const auto taskFile = core + "/config/grwv1_0_0/task.info";
  const auto urdfFile = assets +
      "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf";
  auto pinocchio = createPinocchioInterface(
      urdfFile, ManipulatorModelType::WheelBasedMobileManipulator);
  const auto info = createManipulatorModelInfo(
      pinocchio, ManipulatorModelType::WheelBasedMobileManipulator,
      "base_link", "left_end_effector_link", "right_end_effector_link");
  auto config = std::make_shared<RobotTaskConfig>(
      *loadRobotTaskConfig(taskFile, info));
  config->phaseManager.stableCycles = 1;
  config->phaseManager.readyStableCycles = 1;
  config->phaseManager.transitionTime = 0.0;
  auto manager = std::make_shared<MobileManipulatorReferenceManager>(config);
  auto planner = std::make_shared<ArmReferencePlanner>(pinocchio, config);
  manager->setArmReferencePlanner(planner);

  SystemObservation observation;
  observation.time = 0.0;
  observation.state.resize(info.stateDim);
  observation.state << Eigen::Vector3d::Zero(), config->readyPosture;
  observation.input = vector_t::Zero(info.inputDim);
  const auto targets = planner->endEffectorPoses(observation.state);
  vector_t targetVector(14);
  for (size_t hand = 0; hand < targets.size(); ++hand) {
    targetVector.segment<3>(7 * hand) = targets[hand].translation();
    targetVector.segment<4>(7 * hand + 3) =
        Eigen::Quaterniond(targets[hand].linear()).coeffs();
  }
  OptimizedBasePlacement placement;
  placement.success = true;
  placement.basePose = observation.state.head<3>();
  placement.armJointNames = config->modelInfo.dofNames;
  placement.armGoal = config->readyPosture;
  placement.preparationPosture = config->readyPosture;
  manager->setBasePlacementOptimizer(
      std::make_shared<ImmediateDualOptimizer>(placement));
  manager->setTargetTrajectories(TargetTrajectories(
      {0.0}, {targetVector}, {vector_t::Zero(info.inputDim)}));
  manager->preSolverRun(0.0, 1.0, observation.state);
  manager->preSolverRun(0.6, 1.6, observation.state);
  manager->preSolverRun(0.7, 1.7, observation.state);
  manager->preSolverRun(1.3, 2.3, observation.state);
  manager->preSolverRun(1.6, 2.6, observation.state);
  ASSERT_EQ(manager->snapshot()->phase, Phase::MANIPULATE);
  ASSERT_NE(manager->snapshot()->armTrajectory, nullptr);
  ASSERT_GE(manager->snapshot()->armReferenceTime,
            manager->snapshot()->armTrajectory->startTime +
                manager->snapshot()->armTrajectory->duration - 1e-9);

  auto serverNode = std::make_shared<rclcpp::Node>("dual_task_completion_test_server");
  auto clientNode = std::make_shared<rclcpp::Node>("dual_task_completion_test_client");
  DualArmTaskActionServerSettings settings;
  settings.actionName = "/grwv_batch3_completion_test/execute";
  settings.observationTopic = "/grwv_batch3_completion_test/observation";
  settings.feedbackRate = 100.0;
  settings.successStableCycles = 3;
  auto server = std::make_shared<DualArmTaskActionServer>(
      serverNode, manager, pinocchio, info, settings);
  auto client = rclcpp_action::create_client<Action>(clientNode, settings.actionName);
  auto observationPublisher = clientNode->create_publisher<ocs2_msgs::msg::MpcObservation>(
      settings.observationTopic, 1);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(serverNode);
  executor.add_node(clientNode);
  std::thread spin([&executor] { executor.spin(); });
  ASSERT_TRUE(client->wait_for_action_server(5s));

  const auto poseMessage = [](const Eigen::Isometry3d& pose) {
    geometry_msgs::msg::PoseStamped message;
    message.header.frame_id = "world";
    message.pose.position.x = pose.translation().x();
    message.pose.position.y = pose.translation().y();
    message.pose.position.z = pose.translation().z();
    const Eigen::Quaterniond orientation(pose.linear());
    message.pose.orientation.x = orientation.x();
    message.pose.orientation.y = orientation.y();
    message.pose.orientation.z = orientation.z();
    message.pose.orientation.w = orientation.w();
    return message;
  };
  Action::Goal goal;
  goal.left_target = poseMessage(targets[0]);
  goal.right_target = poseMessage(targets[1]);
  auto submitted = client->async_send_goal(goal);
  ASSERT_EQ(submitted.wait_for(5s), std::future_status::ready);
  auto handle = submitted.get();
  ASSERT_NE(handle, nullptr);
  auto resultFuture = client->async_get_result(handle);

  observation.time = 1.3;
  observationPublisher->publish(ros_msg_conversions::createObservationMsg(observation));
  std::this_thread::sleep_for(150ms);
  EXPECT_EQ(resultFuture.wait_for(0ms), std::future_status::timeout);

  for (size_t sample = 0; sample < 4; ++sample) {
    observation.time += 0.1;
    observationPublisher->publish(ros_msg_conversions::createObservationMsg(observation));
    std::this_thread::sleep_for(20ms);
  }
  ASSERT_EQ(resultFuture.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(resultFuture.get().code, rclcpp_action::ResultCode::SUCCEEDED);

  executor.cancel();
  if (spin.joinable()) {
    spin.join();
  }
  executor.remove_node(serverNode);
  executor.remove_node(clientNode);
  server.reset();
  client.reset();
  observationPublisher.reset();
  serverNode.reset();
  clientNode.reset();
  rclcpp::shutdown();
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
