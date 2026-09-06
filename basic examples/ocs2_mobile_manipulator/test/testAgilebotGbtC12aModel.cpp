#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/SVD>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/multibody/model.hpp>

#include <ocs2_robotic_assets/package_path.h>

#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/package_path.h"

namespace ocs2::mobile_manipulator {
namespace {

TEST(AgilebotGbtC12aModel, fixedArmConfigurationAndInitialState) {
  const std::string taskFile = getPath() + "/config/agilebot_gbt_c12a/task.info";
  const std::string urdfFile = ocs2::robotic_assets::getPath() +
                               "/resources/mobile_manipulator/agilebot_gbt_c12a/urdf/robot_link.urdf";
  const std::string libraryFolder = "/tmp/ocs2_agilebot_gbt_c12a_model_test";

  MobileManipulatorInterface interface(taskFile, libraryFolder, urdfFile);
  const auto& modelInfo = interface.getManipulatorModelInfo();

  EXPECT_EQ(modelInfo.manipulatorModelType, ManipulatorModelType::DefaultManipulator);
  EXPECT_EQ(modelInfo.stateDim, 6);
  EXPECT_EQ(modelInfo.inputDim, 6);
  EXPECT_EQ(modelInfo.armDim, 6);
  EXPECT_EQ(modelInfo.baseFrame, "base_link");
  EXPECT_EQ(modelInfo.eeFrame, "link6");
  EXPECT_FALSE(interface.isDualArm());
  EXPECT_FALSE(interface.isSelfCollisionEnabled());

  const std::vector<std::string> expectedDofNames{
      "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};
  EXPECT_EQ(modelInfo.dofNames, expectedDofNames);

  const vector_t expectedInitialState =
      (vector_t(6) << 0.0, 0.5, 1.0, 0.0, 0.7, 0.0).finished();
  EXPECT_TRUE(interface.getInitialState().isApprox(expectedInitialState));

  MobileManipulatorPinocchioMapping mapping(modelInfo);
  const vector_t q = mapping.getPinocchioJointPosition(interface.getInitialState());
  auto pinocchioInterface = interface.getPinocchioInterface();
  const auto& model = pinocchioInterface.getModel();
  ASSERT_EQ(q.size(), model.nq);
  for (Eigen::Index i = 0; i < q.size(); ++i) {
    EXPECT_GE(q(i), model.lowerPositionLimit(i)) << "position index " << i;
    EXPECT_LE(q(i), model.upperPositionLimit(i)) << "position index " << i;
  }

  const auto endEffectorFrame = model.getFrameId(modelInfo.eeFrame);
  ASSERT_LT(endEffectorFrame, model.nframes);
  pinocchio::forwardKinematics(model, pinocchioInterface.getData(), q);
  pinocchio::updateFramePlacements(model, pinocchioInterface.getData());
  matrix_t jacobian = matrix_t::Zero(6, model.nv);
  pinocchio::computeFrameJacobian(
      model, pinocchioInterface.getData(), q, endEffectorFrame,
      pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED, jacobian);
  const Eigen::JacobiSVD<matrix_t> svd(jacobian);
  ASSERT_EQ(svd.singularValues().size(), 6);
  EXPECT_GT(svd.singularValues().minCoeff(), 1e-3);
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
