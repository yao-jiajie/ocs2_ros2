/******************************************************************************
Copyright (c) 2020, Farbod Farshidian. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

 * Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ******************************************************************************/

#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h>
#include <ocs2_ros_interfaces/mpc/MPC_ROS_Interface.h>
#include <ocs2_ros_interfaces/synchronized_module/RosReferenceManager.h>

#include <thread>

#include "rclcpp/rclcpp.hpp"
#include "ocs2_mobile_manipulator_ros/BasePlacementOptimizerActionClient.h"
#include "ocs2_mobile_manipulator_ros/DualArmPlacementOptimizerActionClient.h"
#include "ocs2_mobile_manipulator_ros/DualArmTaskActionServer.h"
#include "ocs2_mobile_manipulator_ros/MobileManipulatorTaskActionServer.h"

using namespace ocs2;
using namespace mobile_manipulator;

int main(int argc, char** argv)
{
    const std::string robotName = "mobile_manipulator";

    // Initialize ros node
    rclcpp::init(argc, argv);
    rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared(
        robotName + "_mpc",
        rclcpp::NodeOptions()
        .allow_undeclared_parameters(true)
        .automatically_declare_parameters_from_overrides(true));
    // Get node parameters
    std::string taskFile = node->get_parameter("taskFile").as_string();
    std::string libFolder = node->get_parameter("libFolder").as_string();
    std::string urdfFile = node->get_parameter("urdfFile").as_string();
    std::cerr << "Loading task file: " << taskFile << std::endl;
    std::cerr << "Loading library folder: " << libFolder << std::endl;
    std::cerr << "Loading urdf file: " << urdfFile << std::endl;
    // Robot interface
    MobileManipulatorInterface interface(taskFile, libFolder, urdfFile);

    auto referenceManager = std::dynamic_pointer_cast<MobileManipulatorReferenceManager>(
        interface.getReferenceManagerPtr());
    if (!referenceManager) {
        throw std::runtime_error("MobileManipulatorReferenceManager cast failed.");
    }

    const bool enableBasePlacementOptimizer = node->get_parameter_or(
        "enableBasePlacementOptimizer", true);
    if (interface.getRobotTaskConfig().basePlacement.mode == BasePlacementMode::OPTIMIZER &&
        enableBasePlacementOptimizer) {
        if (interface.isDualArm()) {
            const std::string dualPlacementAction = node->get_parameter_or(
                "dualPlacementActionName", std::string("/grwv/optimize_dual_placement"));
            referenceManager->setBasePlacementOptimizer(
                std::make_shared<DualArmPlacementOptimizerActionClient>(
                    node, "world", dualPlacementAction));
            RCLCPP_INFO(node->get_logger(),
                "Dual-arm base placement mode=optimizer; Action=%s frame=world.",
                dualPlacementAction.c_str());
        } else {
            referenceManager->setBasePlacementOptimizer(
                std::make_shared<BasePlacementOptimizerActionClient>(node, "world"));
            RCLCPP_INFO(node->get_logger(),
                "Base placement mode=optimizer; Action client uses verified frame 'world'.");
        }
    } else if (interface.getRobotTaskConfig().phaseManagementActive()) {
        RCLCPP_INFO(node->get_logger(),
            "Base placement simulation profile: deterministic fixed-offset reference.");
    }

    // ROS ReferenceManager
    auto rosReferenceManagerPtr = std::make_shared<RosReferenceManager>(
        robotName, interface.getReferenceManagerPtr());
    rosReferenceManagerPtr->subscribe(node);

    // MPC
    GaussNewtonDDP_MPC mpc(
        interface.mpcSettings(), interface.ddpSettings(), interface.getRollout(),
        interface.getOptimalControlProblem(), interface.getInitializer());
    mpc.getSolverPtr()->setReferenceManager(rosReferenceManagerPtr);

    // The task Action server shares only the thread-safe target buffer and immutable
    // reference snapshots with OCS2. Its callbacks run on a separate node/executor,
    // so feedback, cancellation and completion monitoring never block the MPC spin.
    TaskActionServerSettings taskActionSettings;
    node->get_parameter_or("taskActionFeedbackRate", taskActionSettings.feedbackRate,
                           taskActionSettings.feedbackRate);
    node->get_parameter_or("taskActionTimeout", taskActionSettings.timeout,
                           taskActionSettings.timeout);
    node->get_parameter_or("taskEePositionTolerance", taskActionSettings.eePositionTolerance,
                           taskActionSettings.eePositionTolerance);
    node->get_parameter_or("taskEeOrientationTolerance", taskActionSettings.eeOrientationTolerance,
                           taskActionSettings.eeOrientationTolerance);
    int successStableCycles = static_cast<int>(taskActionSettings.successStableCycles);
    node->get_parameter_or("taskSuccessStableCycles", successStableCycles,
                           successStableCycles);
    if (successStableCycles > 0) {
        taskActionSettings.successStableCycles = static_cast<size_t>(successStableCycles);
    }

    rclcpp::NodeOptions taskActionNodeOptions;
    taskActionNodeOptions.use_global_arguments(false);
    auto taskActionNode = rclcpp::Node::make_shared(
        "mobile_manipulator_task_action_server", taskActionNodeOptions);
    std::shared_ptr<MobileManipulatorTaskActionServer> taskActionServer;
    std::shared_ptr<DualArmTaskActionServer> dualTaskActionServer;
    if (interface.isDualArm()) {
        DualArmTaskActionServerSettings dualSettings;
        dualSettings.feedbackRate = taskActionSettings.feedbackRate;
        dualSettings.timeout = taskActionSettings.timeout;
        dualSettings.basePositionTolerance =
            interface.getRobotTaskConfig().phaseManager.manipulationDistance;
        dualSettings.baseYawTolerance =
            interface.getRobotTaskConfig().phaseManager.manipulationYaw;
        dualSettings.eePositionTolerance = taskActionSettings.eePositionTolerance;
        dualSettings.eeOrientationTolerance = taskActionSettings.eeOrientationTolerance;
        dualSettings.armVelocityTolerance =
            interface.getRobotTaskConfig().armMotion.prepareVelocityTolerance;
        dualSettings.successStableCycles = taskActionSettings.successStableCycles;
        node->get_parameter_or("dualTaskActionName", dualSettings.actionName,
                               dualSettings.actionName);
        dualTaskActionServer = std::make_shared<DualArmTaskActionServer>(
            taskActionNode, referenceManager, interface.getPinocchioInterface(),
            interface.getManipulatorModelInfo(), dualSettings);
    } else {
        node->get_parameter_or("taskActionName", taskActionSettings.actionName,
                               taskActionSettings.actionName);
        taskActionServer = std::make_shared<MobileManipulatorTaskActionServer>(
            taskActionNode, referenceManager, interface.getPinocchioInterface(),
            interface.getManipulatorModelInfo(), taskActionSettings);
    }
    rclcpp::executors::SingleThreadedExecutor taskActionExecutor;
    taskActionExecutor.add_node(taskActionNode);
    std::thread taskActionThread([&taskActionExecutor]() { taskActionExecutor.spin(); });

    // Launch MPC ROS node
    MPC_ROS_Interface mpcNode(mpc, robotName);
    mpcNode.launchNodes(node);

    taskActionExecutor.cancel();
    if (taskActionThread.joinable()) {
        taskActionThread.join();
    }

    // Successful exit
    return 0;
}
