#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <gtest/gtest.h>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <base_placement_optimizer/action/optimize_dual_placement.hpp>
#include <ocs2_mobile_manipulator/FactoryFunctions.h>
#include <ocs2_mobile_manipulator/reference/DualArmPlacementPlanner.h>
#include "ocs2_mobile_manipulator_ros/DualArmPlacementNode.h"
#include "ocs2_mobile_manipulator_ros/DualArmPlacementOptimizerActionClient.h"

namespace ocs2::mobile_manipulator {
namespace {
using namespace std::chrono_literals;
using Action = base_placement_optimizer::action::OptimizeDualPlacement;
using Client = rclcpp_action::Client<Action>;
using Handle = rclcpp_action::ClientGoalHandle<Action>;

class DualPlacementAction : public testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
  void SetUp() override {
    const auto core = ament_index_cpp::get_package_share_directory("ocs2_mobile_manipulator");
    const auto assets = ament_index_cpp::get_package_share_directory("ocs2_robotic_assets");
    const auto task = core + "/config/grwv1_0_0/task.info";
    const auto placement = core + "/config/grwv1_0_0/placement.info";
    const auto urdf = assets + "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf";
    rclcpp::NodeOptions options;
    options.parameter_overrides({{"task_file", task}, {"placement_file", placement}, {"urdf_file", urdf},
        {"action_name", "/grwv_batch2_test/placement"}});
    server = makeDualArmPlacementNode(options);
    clientNode = std::make_shared<rclcpp::Node>("grwv_batch2_test_client");
    client = rclcpp_action::create_client<Action>(clientNode, "/grwv_batch2_test/placement");
    executor.add_node(server); executor.add_node(clientNode);
    spin = std::thread([this] { executor.spin(); });
    ASSERT_TRUE(client->wait_for_action_server(5s));

    auto pin = createPinocchioInterface(urdf, ManipulatorModelType::WheelBasedMobileManipulator);
    const auto info = createManipulatorModelInfo(pin, ManipulatorModelType::WheelBasedMobileManipulator,
        "base_link", "left_end_effector_link", "right_end_effector_link");
    auto config = loadRobotTaskConfig(task, info);
    fk = std::make_unique<ArmReferencePlanner>(std::move(pin), config);
    const auto settings = loadDualArmPlacementSettings(placement, info);
    vector_t state(24); state << Eigen::Vector3d::Zero(), settings.preparationPosture;
    const auto poses = fk->endEffectorPoses(state);
    const auto message = [](const Eigen::Isometry3d& pose) {
      geometry_msgs::msg::PoseStamped msg;
      msg.header.frame_id = "world";
      msg.pose.position.x = pose.translation().x(); msg.pose.position.y = pose.translation().y(); msg.pose.position.z = pose.translation().z();
      const Eigen::Quaterniond q(pose.linear());
      msg.pose.orientation.x = q.x(); msg.pose.orientation.y = q.y(); msg.pose.orientation.z = q.z(); msg.pose.orientation.w = q.w();
      return msg;
    };
    goal.left_target = message(poses[0]); goal.right_target = message(poses[1]);
    goal.current_base = message(Eigen::Isometry3d::Identity());
    goal.joint_names = info.dofNames;
    goal.joint_positions.assign(settings.preparationPosture.data(), settings.preparationPosture.data() + 21);
  }
  void TearDown() override {
    executor.cancel();
    if (spin.joinable()) spin.join();
    if (server) executor.remove_node(server);
    if (clientNode) executor.remove_node(clientNode);
    server.reset(); client.reset(); clientNode.reset();
  }
  template <typename Future> bool ready(Future& future) { return future.wait_for(10s) == std::future_status::ready; }
  rclcpp::Node::SharedPtr server, clientNode;
  rclcpp::executors::SingleThreadedExecutor executor;
  std::thread spin;
  Client::SharedPtr client;
  Action::Goal goal;
  std::unique_ptr<ArmReferencePlanner> fk;
};

TEST_F(DualPlacementAction, SuccessfulTransportReturnsWorldPoseAndVerifiedNamedJointGoal) {
  // Reordered observation tests the transport-to-model mapping end to end.
  std::reverse(goal.joint_names.begin(), goal.joint_names.end());
  std::reverse(goal.joint_positions.begin(), goal.joint_positions.end());
  auto submitted = client->async_send_goal(goal);
  ASSERT_TRUE(ready(submitted));
  auto handle = submitted.get(); ASSERT_NE(handle, nullptr);
  auto future = client->async_get_result(handle); ASSERT_TRUE(ready(future));
  const auto wrapped = future.get();
  ASSERT_EQ(wrapped.code, rclcpp_action::ResultCode::SUCCEEDED);
  const auto& result = *wrapped.result;
  ASSERT_TRUE(result.success) << result.reason;
  EXPECT_EQ(result.status, Action::Result::SUCCESS);
  EXPECT_EQ(result.base_pose.header.frame_id, "world");
  ASSERT_EQ(result.joint_goal.size(), 21);
  ASSERT_EQ(result.joint_names.size(), 21);
  ASSERT_EQ(result.preparation_posture.size(), 21);
  EXPECT_FALSE(result.torso_hypothesis.empty());
  const auto& b = result.base_pose.pose;
  vector_t state(24);
  state.head(3) << b.position.x, b.position.y, 2 * std::atan2(b.orientation.z, b.orientation.w);
  state.tail(21) = Eigen::Map<const vector_t>(result.joint_goal.data(), 21);
  const auto poses = fk->endEffectorPoses(state);
  const std::array<geometry_msgs::msg::PoseStamped, 2> targets{goal.left_target, goal.right_target};
  for (size_t hand = 0; hand < 2; ++hand) {
    const auto& target = targets[hand].pose;
    const Eigen::Vector3d position(target.position.x, target.position.y, target.position.z);
    const Eigen::Quaterniond rotation(target.orientation.w, target.orientation.x, target.orientation.y, target.orientation.z);
    EXPECT_LT((poses[hand].translation() - position).norm(), 0.001);
    EXPECT_LT(Eigen::AngleAxisd(poses[hand].linear().transpose() * rotation.toRotationMatrix()).angle(), 0.005);
  }
  EXPECT_GT(result.candidates_evaluated, 0);
  EXPECT_GT(result.feasible_candidates, 0);
  EXPECT_FALSE(result.evaluated_radii.empty());
  // Result callbacks can immediately submit the next planning task.
  submitted = client->async_send_goal(goal); ASSERT_TRUE(ready(submitted));
  handle = submitted.get(); ASSERT_NE(handle, nullptr);
  future = client->async_get_result(handle); ASSERT_TRUE(ready(future));
  EXPECT_EQ(future.get().code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(DualPlacementAction, ReferenceManagerAdapterReturnsPreparationAndNamedQ21) {
  const auto transform = [](const geometry_msgs::msg::Pose& message) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() << message.position.x, message.position.y, message.position.z;
    pose.linear() = Eigen::Quaterniond(
        message.orientation.w, message.orientation.x,
        message.orientation.y, message.orientation.z).toRotationMatrix();
    return pose;
  };
  MobileManipulatorTarget target;
  target.dualArm = true;
  target.leftEe = transform(goal.left_target.pose);
  target.rightEe = transform(goal.right_target.pose);
  target.currentBasePose.setZero();
  target.armJointNames = goal.joint_names;
  target.armSeed = Eigen::Map<const vector_t>(goal.joint_positions.data(),
                                              goal.joint_positions.size());
  DualArmPlacementOptimizerActionClient adapter(
      clientNode, "world", "/grwv_batch2_test/placement");
  std::promise<OptimizedBasePlacement> promise;
  auto future = promise.get_future();
  std::string rejection;
  ASSERT_TRUE(adapter.request(target, [&promise](OptimizedBasePlacement result) {
    promise.set_value(std::move(result));
  }, rejection)) << rejection;
  ASSERT_TRUE(ready(future));
  const auto result = future.get();
  ASSERT_TRUE(result.success) << result.errorReason;
  const Eigen::Vector2d center = 0.5 *
      (target.leftEe.translation().head<2>() + target.rightEe.translation().head<2>());
  EXPECT_NEAR(result.radialDistance,
              (result.basePose.head<2>() - center).norm(), 1e-12);
  EXPECT_EQ(result.armJointNames.size(), 21U);
  EXPECT_EQ(result.armGoal.size(), 21);
  EXPECT_EQ(result.preparationPosture.size(), 21);
  EXPECT_FALSE(result.torsoHypothesis.empty());
}

TEST_F(DualPlacementAction, RejectsBadFramesNamesQuaternionsAndNonplanarBase) {
  const auto valid = goal;
  for (int scenario = 0; scenario < 4; ++scenario) {
    SCOPED_TRACE(scenario);
    goal = valid;
    if (scenario == 0) goal.right_target.header.frame_id = "unknown";
    if (scenario == 1) goal.joint_names[0] = "missing_joint";
    if (scenario == 2) {
      goal.left_target.pose.orientation.x = 0.0; goal.left_target.pose.orientation.y = 0.0;
      goal.left_target.pose.orientation.z = 0.0; goal.left_target.pose.orientation.w = 0.0;
    }
    if (scenario == 3) goal.current_base.pose.position.z = 1.0;
    auto submitted = client->async_send_goal(goal); ASSERT_TRUE(ready(submitted));
    ASSERT_EQ(submitted.get(), nullptr);
  }
}

TEST_F(DualPlacementAction, UnreachablePairReturnsScopedFailureAndNoJointGoal) {
  goal.left_target.pose.position.z += 5;
  goal.right_target.pose.position.z += 5;
  auto submitted = client->async_send_goal(goal); ASSERT_TRUE(ready(submitted));
  auto handle = submitted.get(); ASSERT_NE(handle, nullptr);
  auto future = client->async_get_result(handle); ASSERT_TRUE(ready(future));
  const auto wrapped = future.get();
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(wrapped.result->status, Action::Result::NO_SOLUTION_IN_SEARCH);
  EXPECT_TRUE(wrapped.result->search_complete);
  EXPECT_EQ(wrapped.result->joint_goal.size(), 0);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_NE(wrapped.result->reason.find("global reachability is unknown"), std::string::npos);
}

TEST_F(DualPlacementAction, BusyRequestIsRejectedAndCancelDoesNotReturnExecutableGoal) {
  auto submitted = client->async_send_goal(goal); ASSERT_TRUE(ready(submitted));
  auto first = submitted.get(); ASSERT_NE(first, nullptr);
  auto future = client->async_get_result(first);
  auto second = client->async_send_goal(goal); ASSERT_TRUE(ready(second));
  ASSERT_EQ(second.get(), nullptr);
  auto cancel = client->async_cancel_goal(first); ASSERT_TRUE(ready(cancel));
  EXPECT_EQ(cancel.get()->return_code, action_msgs::srv::CancelGoal::Response::ERROR_NONE);
  ASSERT_TRUE(ready(future));
  const auto wrapped = future.get();
  EXPECT_EQ(wrapped.code, rclcpp_action::ResultCode::CANCELED);
  EXPECT_EQ(wrapped.result->status, Action::Result::CANCELED);
  EXPECT_FALSE(wrapped.result->success);
  EXPECT_TRUE(wrapped.result->joint_goal.empty());
  EXPECT_TRUE(wrapped.result->joint_names.empty());
}
}  // namespace
}  // namespace ocs2::mobile_manipulator
