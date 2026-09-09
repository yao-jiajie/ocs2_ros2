#include <limits>
#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

#include "ocs2_mobile_manipulator/reference/MobileManipulatorReference.h"

namespace ocs2::mobile_manipulator {
namespace {

Eigen::Isometry3d pose(double x, double y, double yaw) {
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.translation() = Eigen::Vector3d(x, y, 0.8);
  result.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return result;
}

std::shared_ptr<ArmReferenceTrajectory> dualTrajectory() {
  auto trajectory = std::make_shared<ArmReferenceTrajectory>();
  trajectory->startTime = 10.0;
  trajectory->duration = 4.0;
  trajectory->start = vector_t::Zero(21);
  trajectory->goal = vector_t::Ones(21);
  trajectory->initialVelocity = vector_t::Zero(21);
  trajectory->endEffectorReferences = EndEffectorReference(
      {10.0, 12.0, 14.0},
      {{"left_end_effector_link", {pose(0, 0.4, 0), pose(2, 0.4, 0.4), pose(4, 0.4, 0.8)}},
       {"right_end_effector_link", {pose(5, -0.4, 0), pose(3, -0.4, -0.4), pose(1, -0.4, -0.8)}}});
  return trajectory;
}

TEST(EndEffectorReferenceTest, InterpolatesNamedToolsOnOneGridAndClampsEndpoints) {
  const auto trajectory = dualTrajectory();
  const auto& references = trajectory->endEffectorReferences;
  ASSERT_EQ(references.size(), 2U);
  EXPECT_EQ(references.frame(0), "left_end_effector_link");
  EXPECT_EQ(references.frame(1), "right_end_effector_link");
  EXPECT_TRUE(references.evaluate(11.0, 0).matrix().isApprox(pose(1, 0.4, 0.2).matrix(), 1e-12));
  EXPECT_TRUE(references.evaluate(11.0, 1).matrix().isApprox(pose(4, -0.4, -0.2).matrix(), 1e-12));
  EXPECT_TRUE(references.evaluate(12.0, 1).matrix().isApprox(pose(3, -0.4, -0.4).matrix(), 1e-12));
  EXPECT_TRUE(references.evaluate(9.0, 0).matrix().isApprox(pose(0, 0.4, 0).matrix(), 1e-12));
  EXPECT_TRUE(references.evaluate(15.0, 1).matrix().isApprox(pose(1, -0.4, -0.8).matrix(), 1e-12));
  EXPECT_TRUE(trajectory->endEffector(11.0).matrix().isApprox(trajectory->endEffector(11.0, 0).matrix(), 1e-12));
  EXPECT_THROW(references.evaluate(11.0, 2), std::out_of_range);
  EXPECT_THROW(references.evaluate(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(EndEffectorReferenceTest, SingleSampleIsAConstantReference) {
  EndEffectorReference reference({10.0}, {{"tool", {pose(1, 2, 0.3)}}});
  for (const double time : {0.0, 10.0, 20.0}) {
    EXPECT_TRUE(reference.evaluate(time).matrix().isApprox(pose(1, 2, 0.3).matrix(), 1e-12));
  }
}

TEST(EndEffectorReferenceTest, RejectsPartialOrAmbiguousReferenceData) {
  const EndEffectorPoseSamples valid{"tool", {pose(0, 0, 0), pose(1, 0, 0.2)}};
  EXPECT_THROW(EndEffectorReference({}, {valid}), std::invalid_argument);
  EXPECT_THROW(EndEffectorReference({0.0, 1.0}, {}), std::invalid_argument);
  EXPECT_THROW(EndEffectorReference({0.0, 0.0}, {valid}), std::invalid_argument);
  EXPECT_THROW(EndEffectorReference({1.0, 0.0}, {valid}), std::invalid_argument);
  EXPECT_THROW(EndEffectorReference({0.0, std::numeric_limits<double>::infinity()}, {valid}), std::invalid_argument);
  EXPECT_THROW(EndEffectorReference({0.0, 1.0}, {valid, valid}), std::invalid_argument);
  auto invalid = valid;
  invalid.frame.clear();
  EXPECT_THROW(EndEffectorReference({0.0, 1.0}, {invalid}), std::invalid_argument);
  invalid = valid;
  invalid.frame = "right";
  invalid.poses.pop_back();
  EXPECT_THROW(EndEffectorReference({0.0, 1.0}, {valid, invalid}), std::invalid_argument);
  invalid = valid;
  invalid.poses.back().translation().x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(EndEffectorReference({0.0, 1.0}, {invalid}), std::invalid_argument);
}

TEST(EndEffectorReferenceTest, JointOnlySnapshotUsesCorrectStaticTarget) {
  ReferenceSnapshot snapshot;
  snapshot.taskTarget.leftEe = pose(1, 0.3, 0.2);
  snapshot.taskTarget.rightEe = pose(2, -0.3, -0.2);
  EXPECT_EQ(snapshot.taskTarget.endEffectorCount(), 1U);
  EXPECT_TRUE(snapshot.endEffectorReferenceAt(3).matrix().isApprox(snapshot.taskTarget.leftEe.matrix()));
  EXPECT_THROW(snapshot.endEffectorReferenceAt(3, 1), std::out_of_range);
  snapshot.taskTarget.dualArm = true;
  EXPECT_EQ(snapshot.taskTarget.endEffectorCount(), 2U);
  EXPECT_TRUE(snapshot.endEffectorReferenceAt(3, 1).matrix().isApprox(snapshot.taskTarget.rightEe.matrix()));
  EXPECT_THROW(snapshot.taskTarget.endEffectorTarget(2), std::out_of_range);
  snapshot.armTrajectory = std::make_shared<ArmReferenceTrajectory>();
  EXPECT_TRUE(snapshot.endEffectorReferenceAt(3, 0).matrix().isApprox(snapshot.taskTarget.leftEe.matrix()));
  EXPECT_TRUE(snapshot.endEffectorReferenceAt(3, 1).matrix().isApprox(snapshot.taskTarget.rightEe.matrix()));
  EXPECT_THROW(snapshot.armTrajectory->endEffector(3), std::logic_error);
}

TEST(EndEffectorReferenceTest, RejectsTaskTrajectoryCountMismatchInsteadOfJumpingToFinalTarget) {
  ReferenceSnapshot snapshot;
  snapshot.taskTarget.dualArm = true;
  auto trajectory = dualTrajectory();
  trajectory->endEffectorReferences = EndEffectorReference(
      {10.0}, {{"left_end_effector_link", {pose(0, 0.4, 0)}}});
  snapshot.armTrajectory = trajectory;
  EXPECT_THROW(snapshot.endEffectorReferenceAt(10.0, 0), std::logic_error);
  EXPECT_THROW(snapshot.endEffectorReferenceAt(10.0, 1), std::logic_error);
  snapshot.taskTarget.dualArm = false;
  snapshot.armTrajectory = dualTrajectory();
  EXPECT_THROW(snapshot.endEffectorReferenceAt(10.0), std::logic_error);
}

TEST(EndEffectorReferenceTest, BothHandsAndAllJointsUseTheSameBoundedClock) {
  ReferenceSnapshot snapshot;
  snapshot.taskTarget.dualArm = true;
  snapshot.armTrajectory = dualTrajectory();
  snapshot.phase = Phase::MANIPULATE;
  snapshot.currentTime = 100.0;
  snapshot.armReferenceTime = 11.0;
  snapshot.armExecutedTime = 10.9;
  snapshot.armReferenceLeadMax = 0.25;
  snapshot.armExecutionRatio = 0.5;
  EXPECT_NEAR(snapshot.armTimeAt(100.2), 11.1, 1e-12);
  for (const double time : {101.0, 102.0}) {
    EXPECT_NEAR(snapshot.armTimeAt(time), 11.15, 1e-12);
    EXPECT_TRUE(snapshot.endEffectorReferenceAt(time, 0).matrix().isApprox(pose(1.15, 0.4, 0.23).matrix(), 1e-12));
    EXPECT_TRUE(snapshot.endEffectorReferenceAt(time, 1).matrix().isApprox(pose(3.85, -0.4, -0.23).matrix(), 1e-12));
    EXPECT_TRUE(snapshot.armReferenceAt(time).isApprox(snapshot.armTrajectory->position(11.15), 1e-12));
  }
  snapshot.armPaused = true;
  EXPECT_NEAR(snapshot.armTimeAt(102.0), 11.0, 1e-12);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(snapshot.endEffectorReferenceAt(102.0, i).matrix().isApprox(
        snapshot.endEffectorReferenceAt(100.0, i).matrix(), 1e-12));
  }
  snapshot.armPaused = false;
  snapshot.armReferenceTime = 11.5;
  EXPECT_NEAR(snapshot.armTimeAt(102.0), 11.5, 1e-12);
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
