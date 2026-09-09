#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <pinocchio/multibody/model.hpp>

#include <ocs2_robotic_assets/package_path.h>

#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/package_path.h"

namespace ocs2::mobile_manipulator {
namespace {

TEST(GrwvModel, configurationAndInitialState) {
  const std::string taskFile = getPath() + "/config/grwv1_0_0/task.info";
  const std::string urdfFile = ocs2::robotic_assets::getPath() +
                               "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf";
  const std::string libraryFolder = "/tmp/ocs2_grwv_model_test";

  MobileManipulatorInterface interface(taskFile, libraryFolder, urdfFile);
  const auto& modelInfo = interface.getManipulatorModelInfo();

  EXPECT_EQ(modelInfo.manipulatorModelType, ManipulatorModelType::WheelBasedMobileManipulator);
  EXPECT_EQ(modelInfo.stateDim, 24);
  EXPECT_EQ(modelInfo.inputDim, 23);
  EXPECT_EQ(modelInfo.armDim, 21);
  EXPECT_EQ(modelInfo.baseFrame, "base_link");
  EXPECT_EQ(modelInfo.eeFrame, "left_end_effector_link");
  EXPECT_EQ(modelInfo.eeFrame1, "right_end_effector_link");
  EXPECT_TRUE(interface.isDualArm());
  EXPECT_TRUE(interface.getRobotTaskConfig().phaseManagementActive());
  EXPECT_EQ(interface.getRobotTaskConfig().basePlacement.mode,
            BasePlacementMode::OPTIMIZER);
  EXPECT_TRUE(interface.getRobotTaskConfig().armMotion.activate);
  EXPECT_EQ(interface.getRobotTaskConfig().readyPosture.size(), 21);

  const std::vector<std::string> expectedDofNames{
      "lift_lower_joint", "lift_upper_joint", "waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint",
      "head_yaw_joint", "head_pitch_joint",
      "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
      "left_elbow_pitch_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
      "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
      "right_elbow_pitch_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint"};
  EXPECT_EQ(modelInfo.dofNames, expectedDofNames);

  MobileManipulatorPinocchioMapping mapping(modelInfo);
  const vector_t q = mapping.getPinocchioJointPosition(interface.getInitialState());
  const auto& model = interface.getPinocchioInterface().getModel();
  ASSERT_EQ(q.size(), model.nq);
  for (Eigen::Index i = 0; i < q.size(); ++i) {
    EXPECT_GE(q(i), model.lowerPositionLimit(i)) << "position index " << i;
    EXPECT_LE(q(i), model.upperPositionLimit(i)) << "position index " << i;
  }
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
