#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <ocs2_robotic_assets/package_path.h>
#include "ocs2_mobile_manipulator/FactoryFunctions.h"
#include "ocs2_mobile_manipulator/package_path.h"
#include "ocs2_mobile_manipulator/reference/DualArmPlacementPlanner.h"

namespace ocs2::mobile_manipulator {
namespace {
class DualArmPlacement : public testing::Test {
 protected:
  void SetUp() override {
    pin = std::make_unique<PinocchioInterface>(createPinocchioInterface(ocs2::robotic_assets::getPath() +
        "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf", ManipulatorModelType::WheelBasedMobileManipulator));
    const auto info = createManipulatorModelInfo(*pin, ManipulatorModelType::WheelBasedMobileManipulator,
        "base_link", "left_end_effector_link", "right_end_effector_link");
    config = std::make_shared<RobotTaskConfig>(*loadRobotTaskConfig(getPath() + "/config/grwv1_0_0/task.info", info));
    config->armMotion.referenceVelocity = 0.4; config->armMotion.referenceAcceleration = 0.8;
    settings = loadDualArmPlacementSettings(getPath() + "/config/grwv1_0_0/placement.info", info);
    fk = std::make_unique<ArmReferencePlanner>(*pin, config);
    request.currentBase.setZero();
    request.jointNames = info.dofNames;
    request.jointPositions = settings.preparationPosture;
    vector_t state(24); state << request.currentBase, request.jointPositions;
    const auto targets = fk->endEffectorPoses(state);
    request.targets = {targets[0], targets[1]};
  }
  DualArmPlacementPlanner planner() const { return DualArmPlacementPlanner(*pin, config, settings); }
  void expectSolution(const DualArmPlacementResult& result) {
    ASSERT_TRUE(result.success()) << result.reason << " stop=" << result.searchStop;
    const Eigen::Vector2d center = 0.5 * (request.targets[0].translation().head<2>() + request.targets[1].translation().head<2>());
    const Eigen::Vector2d currentOffset = request.currentBase.head<2>() - center;
    const double currentAngle = currentOffset.norm() > 1e-9
        ? std::atan2(currentOffset.y(), currentOffset.x()) : request.currentBase.z() + M_PI;
    const Eigen::Vector2d candidateOffset = result.basePose.head<2>() - center;
    const double angleError = std::atan2(candidateOffset.y(), candidateOffset.x()) - currentAngle;
    EXPECT_LE(std::abs(std::atan2(std::sin(angleError), std::cos(angleError))), settings.currentSideHalfAngle + 1e-9);
    EXPECT_EQ(result.jointNames, config->modelInfo.dofNames);
    ASSERT_EQ(result.jointGoal.size(), 21);
    ASSERT_EQ(result.preparationPosture.size(), 21);
    const auto hypothesis = std::find_if(settings.torsoHypotheses.begin(), settings.torsoHypotheses.end(),
        [&](const auto& h) { return h.name == result.torsoHypothesis; });
    ASSERT_NE(hypothesis, settings.torsoHypotheses.end());
    EXPECT_TRUE(result.jointGoal.head(5).isApprox(hypothesis->position, 1e-12));
    EXPECT_TRUE(result.jointGoal.segment(5, 2).isApprox(request.jointPositions.segment(5, 2), 1e-12));
    vector_t state(24); state << result.basePose, result.jointGoal;
    const auto poses = fk->endEffectorPoses(state);
    EXPECT_TRUE(planner().targetsInFront(result.basePose, result.jointGoal, request.targets));
    for (size_t hand = 0; hand < 2; ++hand) {
      const double positionError = (poses[hand].translation() - request.targets[hand].translation()).norm();
      const double rotationError = Eigen::AngleAxisd(poses[hand].linear().transpose() * request.targets[hand].linear()).angle();
      EXPECT_LE(positionError, settings.positionTolerance);
      EXPECT_LE(rotationError, settings.orientationTolerance);
      EXPECT_NEAR(positionError, result.positionError[hand], 1e-10);
      EXPECT_NEAR(rotationError, result.orientationError[hand], 1e-10);
    }
    EXPECT_TRUE((result.jointGoal.array() >= fk->lowerBound().array()).all());
    EXPECT_TRUE((result.jointGoal.array() <= fk->upperBound().array()).all());
    state.tail(21) = result.preparationPosture;
    const auto path = fk->plan(0, state, vector_t::Zero(21), result.jointGoal, result.basePose, true);
    ASSERT_NE(path, nullptr);
    EXPECT_NEAR(path->duration, result.referenceDuration, 1e-10);
    for (int i = 0; i <= 1000; ++i) {
      const double t = path->duration * i / 1000.0;
      EXPECT_TRUE((path->position(t).array() >= fk->lowerBound().array() - 1e-9).all());
      EXPECT_TRUE((path->position(t).array() <= fk->upperBound().array() + 1e-9).all());
      EXPECT_LE(path->velocity(t).cwiseAbs().maxCoeff(), 0.40001);
      EXPECT_LE(path->acceleration(t).cwiseAbs().maxCoeff(), 0.80001);
    }
    EXPECT_GT(result.minJointMargin, 0.0);
    EXPECT_TRUE(std::isfinite(result.quality));
    EXPECT_LE(result.candidatesEvaluated, settings.maxCandidates);
    std::cout << "[DualPlacement] stop=" << result.searchStop << " candidates=" << result.candidatesEvaluated
              << " feasible=" << result.feasibleCandidates << " ik_calls=" << result.ikCalls
              << " rings=" << result.evaluatedRadii.size() << " torso=" << result.torsoHypothesis
              << " left_error=" << result.positionError[0] << " right_error=" << result.positionError[1]
              << " elapsed_ms=" << 1000 * result.elapsedSeconds << '\n';
  }
  void useSingleKnownBase() {
    const Eigen::Vector2d center = 0.5 * (request.targets[0].translation().head<2>() + request.targets[1].translation().head<2>());
    settings.radiusMin = settings.radiusMax = settings.nominalRadius = center.norm();
    settings.angularSamples = 1; settings.yawOffsets = {0.0};
    settings.torsoHypotheses.resize(1);
    settings.adaptiveRadius = false;
  }
  std::unique_ptr<PinocchioInterface> pin;
  std::shared_ptr<RobotTaskConfig> config;
  std::unique_ptr<ArmReferencePlanner> fk;
  DualArmPlacementSettings settings;
  DualArmPlacementRequest request;
};

TEST_F(DualArmPlacement, DefaultAdaptiveSearchReturnsNamedVerifiedJointBranch) {
  auto search = planner();
  const auto result = search.search(request);
  expectSolution(result);
  EXPECT_LT(result.candidatesEvaluated, 864);
  EXPECT_EQ(result.searchStop, "adaptive_quality_satisfied");
  EXPECT_FALSE(result.searchComplete);
  EXPECT_GE(result.evaluatedRadii.size(), settings.initialRings);
  for (double radius : result.evaluatedRadii) {
    EXPECT_GE(radius, settings.radiusMin); EXPECT_LE(radius, settings.radiusMax);
  }
  const auto repeat = search.search(request);
  ASSERT_TRUE(repeat.success());
  EXPECT_TRUE(result.basePose.isApprox(repeat.basePose, 1e-12));
  EXPECT_TRUE(result.jointGoal.isApprox(repeat.jointGoal, 1e-12));
}

TEST_F(DualArmPlacement, JointNamesAreMatchedAndHeadIsHeld) {
  useSingleKnownBase();
  request.jointPositions(5) = 0.2; request.jointPositions(6) = 0.05;
  const auto original = request.jointPositions;
  std::reverse(request.jointNames.begin(), request.jointNames.end());
  request.jointPositions = request.jointPositions.reverse().eval();
  const auto result = planner().search(request);
  ASSERT_TRUE(result.success()) << result.reason;
  EXPECT_TRUE(result.jointGoal.isApprox(original, 1e-6));
  EXPECT_TRUE(result.preparationPosture.segment(5, 2).isApprox(original.segment(5, 2), 1e-12));
}

TEST_F(DualArmPlacement, TranslatedRearTargetsDoNotSelectTheOppositeTaskSide) {
  request.currentBase << 2.0, -0.4, 0.0;
  vector_t witness(24);
  witness << -0.6, -0.4, 0.0,
      -0.3, 0.5, -0.2, 0.0, 0.0, 0.0, 0.0,
      -0.4, 0.5, 0.0, -1.0, 0.0, 0.0, 0.0,
      -0.4, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0;
  const auto poses = fk->endEffectorPoses(witness);
  request.targets = {poses[0], poses[1]};
  const Eigen::Vector2d center = 0.5 * (poses[0].translation().head<2>() + poses[1].translation().head<2>());
  const auto result = planner().search(request);
  std::cout << "[RearPlacement] current=[" << request.currentBase.transpose()
            << "] selected=[" << result.basePose.transpose() << "] success=" << result.success()
            << " reason=" << result.reason << '\n';
  if (result.success()) {
    EXPECT_GT((result.basePose.head<2>() - center).dot(request.currentBase.head<2>() - center), 0.0);
    expectSolution(result);
  } else {
    EXPECT_NE(result.reason.find("current-side"), std::string::npos);
    EXPECT_EQ(result.jointGoal.size(), 0);
  }
}

TEST_F(DualArmPlacement, RotatedRearTaskFacesTheGoalFromTheCurrentSide) {
  request.currentBase << 2.0, -0.4, 0.7;
  const Eigen::Rotation2Dd rotation(request.currentBase.z());
  vector_t witness(24);
  witness.head<2>() = request.currentBase.head<2>() + rotation * Eigen::Vector2d(-0.8, 0.0);
  witness(2) = request.currentBase.z() + M_PI;
  witness.tail(21) << -0.3, 0.5, -0.2, 0.0, 0.0, 0.0, 0.0,
      -0.4, 0.5, 0.0, -1.0, 0.0, 0.0, 0.0,
      -0.4, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0;
  const auto poses = fk->endEffectorPoses(witness);
  request.targets = {poses[0], poses[1]};
  const auto result = planner().search(request);
  ASSERT_TRUE(result.success()) << result.reason;
  const Eigen::Vector2d center = 0.5 * (poses[0].translation().head<2>() + poses[1].translation().head<2>());
  EXPECT_GT((result.basePose.head<2>() - center).dot(request.currentBase.head<2>() - center), 0.0);
  EXPECT_LT(std::cos(result.basePose.z() - request.currentBase.z()), 0.0);
  expectSolution(result);
}

TEST_F(DualArmPlacement, KnownPoseRequiresOnlyArmsToMoveAndAllowsDifferentHeights) {
  vector_t state(24); state << request.currentBase, settings.preparationPosture;
  state(10) = -0.2; state(13) = -1.2;
  state(17) = -0.6; state(20) = -0.7;
  const auto poses = fk->endEffectorPoses(state);
  request.targets = {poses[0], poses[1]};
  expectSolution(planner().search(request));
}

TEST_F(DualArmPlacement, BothBaseAndTorsoFrontSectorsMustPass) {
  const auto search = planner();
  EXPECT_TRUE(search.targetsInFront(Eigen::Vector3d::Zero(), request.jointPositions, request.targets));
  EXPECT_FALSE(search.targetsInFront(Eigen::Vector3d(0, 0, M_PI), request.jointPositions, request.targets));
  auto joints = request.jointPositions;
  joints(4) = 2.5;
  EXPECT_FALSE(search.targetsInFront(Eigen::Vector3d::Zero(), joints, request.targets));
  auto behind = request.targets;
  behind[1].translation().x() = -0.1;
  EXPECT_FALSE(search.targetsInFront(Eigen::Vector3d::Zero(), request.jointPositions, behind));
  settings.yawOffsets.push_back(M_PI);
  EXPECT_THROW(planner(), std::invalid_argument);
}

TEST_F(DualArmPlacement, OneReachableHandDoesNotMakeDualTaskFeasible) {
  useSingleKnownBase();
  // Preserve the task center so the sole candidate stays at the same known base.
  request.targets[1].translation().z() += 2.0;
  const auto result = planner().search(request);
  EXPECT_EQ(result.status, DualPlacementStatus::NO_SOLUTION_IN_SEARCH);
  EXPECT_TRUE(result.searchComplete);
  EXPECT_EQ(result.jointGoal.size(), 0);
  EXPECT_EQ(result.feasibleCandidates, 0);
  EXPECT_NE(result.reason.find("global reachability is unknown"), std::string::npos);
}

TEST_F(DualArmPlacement, ExpandsConfiguredRadiiAndReportsBudgetOrCancellation) {
  request.targets[0].translation().z() += 5.0;
  request.targets[1].translation().z() += 5.0;
  settings.angularSamples = 2; settings.yawOffsets = {0}; settings.timeout = 10;
  auto result = planner().search(request);
  EXPECT_EQ(result.status, DualPlacementStatus::NO_SOLUTION_IN_SEARCH);
  EXPECT_EQ(result.evaluatedRadii.size(), 6);
  EXPECT_TRUE(result.searchComplete);
  settings.maxCandidates = 1;
  result = planner().search(request);
  EXPECT_EQ(result.status, DualPlacementStatus::BUDGET_EXHAUSTED);
  EXPECT_EQ(result.searchStop, "candidate_budget");
  EXPECT_EQ(result.candidatesEvaluated, 1);
  EXPECT_FALSE(result.searchComplete);
  settings.maxCandidates = settings.angularSamples * settings.yawOffsets.size() * settings.torsoHypotheses.size();
  result = planner().search(request);
  EXPECT_EQ(result.status, DualPlacementStatus::BUDGET_EXHAUSTED);
  EXPECT_EQ(result.evaluatedRadii.size(), 1); // No empty next ring in reported search scope.
  result = planner().search(request, [] { return true; });
  EXPECT_EQ(result.status, DualPlacementStatus::CANCELED);
  EXPECT_EQ(result.candidatesEvaluated, 0);
  EXPECT_EQ(result.jointGoal.size(), 0);
  settings.timeout = 1e-9;
  result = planner().search(request);
  EXPECT_EQ(result.status, DualPlacementStatus::BUDGET_EXHAUSTED);
  EXPECT_EQ(result.searchStop, "time_budget");
}

TEST_F(DualArmPlacement, RejectsInvalidNamesPosesAndJointLimits) {
  auto search = planner();
  const auto valid = request;
  request.jointNames[0] = "missing_joint";
  EXPECT_EQ(search.search(request).status, DualPlacementStatus::INVALID_REQUEST);
  request = valid; request.jointNames[0] = request.jointNames[1];
  EXPECT_EQ(search.search(request).status, DualPlacementStatus::INVALID_REQUEST);
  request = valid; request.jointPositions(0) = 1.0;
  EXPECT_EQ(search.search(request).status, DualPlacementStatus::INVALID_REQUEST);
  request = valid; request.targets[1].linear().setZero();
  EXPECT_EQ(search.search(request).status, DualPlacementStatus::INVALID_REQUEST);
  request = valid; request.currentBase.x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(search.search(request).status, DualPlacementStatus::INVALID_REQUEST);
  request = valid; request.jointPositions(0) = 0.0; // Raw observation may be at a URDF limit.
  EXPECT_NO_THROW(search.validateRequest(request));
}

TEST_F(DualArmPlacement, ValidatesConfiguredJointChainsAndTorsoHypotheses) {
  const auto good = settings;
  std::swap(settings.sharedJoints[0], settings.headJoints[0]);
  EXPECT_THROW(planner(), std::invalid_argument);
  settings = good; settings.armJoints[0] = settings.armJoints[1];
  EXPECT_THROW(planner(), std::invalid_argument);
  settings = good; settings.torsoHypotheses[0].position(0) = 1.0;
  EXPECT_THROW(planner(), std::invalid_argument);
  settings = good; settings.preparationPosture(0) = 0.0;
  EXPECT_THROW(planner(), std::invalid_argument);
  settings = good; settings.radiusStep = 0.0;
  EXPECT_THROW(planner(), std::invalid_argument);
  for (const double invalidAngle : {0.0, -0.1, M_PI + 0.1, std::numeric_limits<double>::quiet_NaN()}) {
    settings = good;
    settings.currentSideHalfAngle = invalidAngle;
    EXPECT_THROW(planner(), std::invalid_argument);
  }
}
}  // namespace
}  // namespace ocs2::mobile_manipulator
