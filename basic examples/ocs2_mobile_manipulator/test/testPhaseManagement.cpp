#include <algorithm>
#include <cmath>

#include <gtest/gtest.h>

#include <ocs2_core/PreComputation.h>

#include "ocs2_mobile_manipulator/cost/BaseTrackingCost.h"
#include "ocs2_mobile_manipulator/cost/ReadyPostureCost.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementPlanner.h"
#include "ocs2_mobile_manipulator/reference/BaseReferenceGenerator.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"
#include "ocs2_mobile_manipulator/reference/PhaseManager.h"
#include "ocs2_mobile_manipulator/reference/YawReference.h"

namespace ocs2::mobile_manipulator {
namespace {

class FakePlacementOptimizer final : public BasePlacementOptimizerInterface {
 public:
  bool request(const MobileManipulatorTarget& target, Completion completion,
               std::string&) override {
    requests.push_back(target);
    callbacks.push_back(std::move(completion));
    return true;
  }

  std::vector<MobileManipulatorTarget> requests;
  std::vector<Completion> callbacks;
};

ManipulatorModelInfo ridgebackModelInfo() {
  ManipulatorModelInfo info;
  info.manipulatorModelType = ManipulatorModelType::WheelBasedMobileManipulator;
  info.stateDim = 9;
  info.inputDim = 8;
  info.armDim = 6;
  info.baseFrame = "base_link";
  info.eeFrame = "tool0";
  return info;
}

TEST(BasePlacementPlanner, fixedSe3OffsetIsProjectedToSe2) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.baseToEeNominal.translation() = Eigen::Vector3d(0.65, 0.0, 0.35);
  BasePlacementPlanner planner(settings);

  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(1.0, 2.0, 0.8);
  const BasePlacementResult result = planner.plan(target);

  ASSERT_TRUE(result.valid);
  EXPECT_TRUE(result.basePose.isApprox(Eigen::Vector3d(0.35, 2.0, 0.0), 1e-12));
  EXPECT_FALSE(result.basePose.head<2>().isApprox(target.leftEe.translation().head<2>()));
}

TEST(BasePlacementPlanner, dualArmRequiresAnOptimizerOverride) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.mode = BasePlacementMode::OPTIMIZER;
  BasePlacementPlanner planner(settings);
  MobileManipulatorTarget target;
  target.dualArm = true;
  EXPECT_FALSE(planner.plan(target).valid);
  settings.optimizerOverride->set(Eigen::Vector3d(0.4, -0.2, 0.3));
  const auto result = planner.plan(target);
  ASSERT_TRUE(result.valid);
  EXPECT_TRUE(result.basePose.isApprox(Eigen::Vector3d(0.4, -0.2, 0.3), 1e-12));
}

TEST(BaseReferenceGenerator, generatesCurrentPoseAwareApproachPoseAndYaw) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.approachDistance = 0.5;
  settings.baseToEeNominal.translation() = Eigen::Vector3d(0.5, 0.0, 0.2);
  BaseReferenceGenerator generator(settings);

  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(1.0, 2.0, 0.8);
  target.leftEe.linear() = Eigen::AngleAxisd(M_PI_2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const BaseReference reference = generator.generate(target, Eigen::Vector3d(0.0, 0.0, 0.0));

  EXPECT_TRUE(reference.manipulationPose().isApprox(
      Eigen::Vector3d(1.0, 1.5, M_PI_2), 1e-12));
  const Eigen::Vector2d displacement(1.0, 1.5);
  const Eigen::Vector2d expectedApproach =
      displacement - 0.5 * displacement.normalized();
  EXPECT_TRUE(reference.approachPose().head<2>().isApprox(expectedApproach, 1e-12));
  EXPECT_NEAR(reference.approachPose().z(), std::atan2(1.5, 1.0), 1e-12);
}

TEST(BaseReferenceGenerator, holdsCurrentPositionInsideApproachRadius) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.approachDistance = 0.5;
  BaseReferenceGenerator generator(settings);

  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(0.3, 0.4, 0.8);
  const Eigen::Vector3d currentBasePose(0.0, 0.0, M_PI_2);
  const BaseReference reference = generator.generate(target, currentBasePose);

  EXPECT_TRUE(reference.manipulationPose().isApprox(Eigen::Vector3d(0.3, 0.4, 0.0), 1e-12));
  EXPECT_TRUE(reference.approachPose().isApprox(
      Eigen::Vector3d(0.0, 0.0, std::atan2(0.4, 0.3)), 1e-12));
}

TEST(BaseReferenceGenerator, forwardOnlyApproachTurnsTowardRearWaypoint) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.allowReverseApproach = false;
  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(-1.0, 0.0, 0.8);
  const auto reference = BaseReferenceGenerator(settings).generate(target, Eigen::Vector3d::Zero());
  EXPECT_NEAR(std::cos(reference.approach_yaw), -1.0, 1e-12);
  EXPECT_NEAR(reference.approach_x, -0.5, 1e-12);
  for (const auto phase : {Phase::APPROACH, Phase::PREPARE}) {
    const auto yaw = computeYawReference(phase, true, Eigen::Vector3d::Zero(),
        reference.approachPose(), reference.manipulationPose(), reference.approach_yaw,
        0.1, 0.2, settings.allowReverseApproach);
    EXPECT_FALSE(yaw.selectedReverse);
    EXPECT_NEAR(std::cos(yaw.activeYaw), -1.0, 1e-12);
  }
}

TEST(BaseReferenceGenerator, preservesCurrentYawWhenManipulationPositionCoincides) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.approachDistance = 0.5;
  BaseReferenceGenerator generator(settings);

  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(0.0, 0.0, 0.8);
  const Eigen::Vector3d currentBasePose(0.0, 0.0, -2.4);
  const BaseReference reference = generator.generate(target, currentBasePose);

  EXPECT_TRUE(reference.approachPose().head<2>().isApprox(Eigen::Vector2d::Zero(), 1e-12));
  EXPECT_NEAR(reference.approachPose().z(), -2.4, 1e-12);
}

TEST(BaseReferenceGenerator, choosesReverseApproachYawWhenCurrentHeadingFavorsReverse) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.approachDistance = 0.5;
  settings.baseToEeNominal = Eigen::Isometry3d::Identity();
  BaseReferenceGenerator generator(settings);

  MobileManipulatorTarget target;
  target.leftEe.translation() = Eigen::Vector3d(1.0, 0.0, 0.8);
  const BaseReference reference = generator.generate(
      target, Eigen::Vector3d(0.0, 0.0, M_PI));

  EXPECT_TRUE(reference.approachPose().head<2>().isApprox(
      Eigen::Vector2d(0.5, 0.0), 1e-12));
  EXPECT_NEAR(std::abs(std::atan2(std::sin(reference.approachPose().z() - M_PI),
                                  std::cos(reference.approachPose().z() - M_PI))),
              0.0, 1e-12);
}

TEST(BasePlacementPlanner, optimizerOverrideFeedsExistingGeneratorForBothExperimentTargets) {
  BasePlacementSettings settings;
  settings.activate = true;
  settings.mode = BasePlacementMode::OPTIMIZER;
  settings.approachDistance = 0.5;
  const Eigen::Vector3d optimizedPose(0.72, -0.41, 1.2);
  settings.optimizerOverride->set(optimizedPose);
  BasePlacementPlanner planner(settings);
  BaseReferenceGenerator generator(settings);

  MobileManipulatorTarget initialTarget;
  initialTarget.leftEe.translation() = Eigen::Vector3d(0.8, 0.0, 0.7);
  const auto initialPlacement = planner.plan(initialTarget);
  ASSERT_TRUE(initialPlacement.valid);
  EXPECT_TRUE(initialPlacement.basePose.isApprox(optimizedPose));
  EXPECT_TRUE(generator.generate(initialTarget, Eigen::Vector3d::Zero()).manipulationPose().isApprox(optimizedPose));

  MobileManipulatorTarget rvizTarget;
  rvizTarget.leftEe.translation() =
      Eigen::Vector3d(1.5875754, -1.2428432, 0.8293589);
  const auto rvizPlacement = planner.plan(rvizTarget);
  ASSERT_TRUE(rvizPlacement.valid);
  EXPECT_TRUE(rvizPlacement.basePose.isApprox(optimizedPose));
  EXPECT_TRUE(generator.generate(rvizTarget, Eigen::Vector3d::Zero()).manipulationPose().isApprox(optimizedPose));
}

TEST(PhaseManager, usesSeparateApproachAndManipulationCriteria) {
  const RobotLayout layout(ridgebackModelInfo());
  PhaseManagerSettings settings;
  settings.stableCycles = 2;
  settings.readyStableCycles = 2;
  // Isolate the stable-cycle gates from the position reference slew limit.
  settings.prepareReferenceSpeed = 10.0;
  settings.transitionTime = 0.0;
  settings.prepareTransitionTime = 1.0;
  PhaseManager manager(settings);

  const Eigen::Vector3d approachPose(0.5, -0.5, 2.8);
  const Eigen::Vector3d manipulationPose(1.0, -0.5, 0.2);
  vector_t state = vector_t::Zero(9);

  EXPECT_EQ(manager.update(0.0, state, layout, approachPose, manipulationPose, true).phase,
            Phase::APPROACH);
  state.head<3>() << approachPose.x(), approachPose.y(), -2.0;
  EXPECT_EQ(manager.update(0.1, state, layout, approachPose, manipulationPose, false).phase,
            Phase::APPROACH);
  EXPECT_EQ(manager.update(0.2, state, layout, approachPose, manipulationPose, false).phase,
            Phase::PREPARE);

  state.head<3>() = manipulationPose;
  EXPECT_EQ(manager.update(0.3, state, layout, approachPose, manipulationPose, false).phase,
            Phase::PREPARE);
  EXPECT_DOUBLE_EQ(manager.info().baseReferenceProgress, 1.0);
  // The reference has finished, but actual-state stable cycles still gate entry.
  EXPECT_EQ(manager.update(1.2, state, layout, approachPose, manipulationPose, false).phase,
            Phase::MANIPULATE);
  const PhaseInfo manipulate = manager.info();
  ASSERT_EQ(manipulate.phase, Phase::MANIPULATE);
  EXPECT_TRUE(manipulate.baseHoldPose.isApprox(manipulationPose));

  state.head<3>() << 3.0, 2.0, -1.0;
  const PhaseInfo stillManipulating =
      manager.update(1.4, state, layout, approachPose, manipulationPose, false);
  EXPECT_EQ(stillManipulating.phase, Phase::MANIPULATE);
  EXPECT_TRUE(stillManipulating.baseHoldPose.isApprox(manipulationPose));

  EXPECT_EQ(manager.update(1.5, state, layout, approachPose, manipulationPose, true).phase,
            Phase::APPROACH);
}

TEST(PhaseManager, prepareTranslationStartsAtPhaseEntry) {
  const RobotLayout layout(ridgebackModelInfo());
  PhaseManagerSettings settings;
  settings.stableCycles = 1;
  settings.readyStableCycles = 5;
  settings.transitionTime = 0.0;
  settings.prepareTransitionTime = 1.0;
  PhaseManager manager(settings);

  const Eigen::Vector3d approachPose(0.0, 0.0, 0.0);
  const Eigen::Vector3d manipulationPose(1.0, 0.0, 0.0);
  vector_t state = vector_t::Zero(9);
  state.head<3>() << -1.0, 0.0, M_PI_2;

  ASSERT_EQ(manager.update(0.0, state, layout, approachPose, manipulationPose, true).phase,
            Phase::APPROACH);
  state.head<3>() << approachPose.x(), approachPose.y(), M_PI_2;
  const PhaseInfo enteringPrepare =
      manager.update(0.1, state, layout, approachPose, manipulationPose, false);
  ASSERT_EQ(enteringPrepare.phase, Phase::PREPARE);
  EXPECT_DOUBLE_EQ(enteringPrepare.baseReferenceProgress, 0.0);

  state.head<3>() << 0.5, 0.0, M_PI_2;
  const PhaseInfo translating =
      manager.update(0.6, state, layout, approachPose, manipulationPose, false);
  EXPECT_NEAR(translating.alongTrackProgress, 0.5, 1e-12);
  EXPECT_NEAR(translating.baseReferenceProgress, 0.05, 1e-12);
}

TEST(PhaseManager, spatialLookaheadCompletesWithPersistentTrackingResidual) {
  const RobotLayout layout(ridgebackModelInfo());
  // Includes the short reverse path from the recorded failure, a longer
  // forward path, and translation along world Y followed by a yaw change.
  const Eigen::Vector3d goals[] = {
      {-0.118343, -2.48142e-5, 0.392699}, {0.5, 0.0, 0.3}, {0.0, 0.12, -3.1}};
  for (const auto& goal : goals) {
    for (const scalar_t residual : {0.0005, 0.04}) {
      SCOPED_TRACE(::testing::Message() << "goal=" << goal.transpose()
                                      << " residual=" << residual);
      PhaseManagerSettings settings;
      settings.stableCycles = 1;
      PhaseManager manager(settings);
      Eigen::Vector3d approach = Eigen::Vector3d::Zero();
      if (goal.y() > 0.1) approach.z() = M_PI_2;
      vector_t state = vector_t::Zero(9);
      state.head<3>() = approach;
      const Eigen::Vector2d direction = goal.head<2>().normalized();
      const scalar_t length = goal.head<2>().norm();
      scalar_t previousProgress = 0.0;
      bool yawStartedBefore95Percent = false;
      for (size_t k = 0; k < 2000; ++k) {
        const scalar_t time = k * 0.01;
        const auto info = manager.update(time, state, layout, approach, goal, k == 0);
        if (info.phase == Phase::MANIPULATE) break;
        EXPECT_GE(info.baseReferenceProgress, previousProgress);
        EXPECT_LE((info.baseReferenceProgress - previousProgress) * length,
                  settings.prepareReferenceSpeed * 0.01 + 1e-12);
        previousProgress = info.baseReferenceProgress;
        if (info.yawTransitionStarted && info.alongTrackProgress < 0.95) {
          yawStartedBefore95Percent = true;
        }
        BaseReferenceSchedule schedule;
        schedule.predictionHorizonScheduling = true;
        schedule.phase = info.phase;
        schedule.prepareStartPose = approach;
        schedule.manipulationPose = goal;
        schedule.referenceProgress = info.baseReferenceProgress;
        schedule.yawTransitionStarted = info.yawTransitionStarted;
        schedule.yawTransitionStartTime = info.yawTransitionStartTime;
        schedule.yawTransitionTime = settings.yawTransitionTime;
        const auto reference = schedule.evaluate(time);
        EXPECT_TRUE(reference.head<2>().isApprox(schedule.evaluate(time + 100).head<2>(), 1e-12));
        // A soft tracker can retain a bias: never artificially place it at M.
        state.head<2>() = reference.head<2>() - residual * direction;
        state(2) = reference.z();
      }
      EXPECT_EQ(manager.info().phase, Phase::MANIPULATE);
      EXPECT_NEAR((state.head<2>() - goal.head<2>()).norm(), residual, 1e-12);
      if (residual == 0.04) EXPECT_TRUE(yawStartedBefore95Percent);
    }
  }
}

TEST(PhaseManager, stationaryOrWrongWayBaseCannotAdvanceBeyondLookahead) {
  const RobotLayout layout(ridgebackModelInfo());
  PhaseManagerSettings settings;
  settings.stableCycles = 1;
  PhaseManager manager(settings);
  const Eigen::Vector3d approach = Eigen::Vector3d::Zero();
  const Eigen::Vector3d goal(-0.5, 0.0, 0.4);
  vector_t state = vector_t::Zero(9);
  manager.update(0.0, state, layout, approach, goal, true);
  state(0) = 0.0382;
  for (size_t k = 1; k <= 1000; ++k) {
    manager.update(k * 0.01, state, layout, approach, goal, false);
  }
  EXPECT_EQ(manager.info().phase, Phase::PREPARE);
  EXPECT_DOUBLE_EQ(manager.info().alongTrackProgress, 0.0);
  EXPECT_NEAR(manager.info().baseReferenceProgress, 0.2, 1e-12);
  EXPECT_FALSE(manager.info().yawTransitionStarted);
}

TEST(PhaseManager, yawLatchRequiresActualDistanceAndResetsWithNewTask) {
  const RobotLayout layout(ridgebackModelInfo());
  PhaseManagerSettings settings;
  settings.stableCycles = 1;
  PhaseManager manager(settings);
  const Eigen::Vector3d approach = Eigen::Vector3d::Zero();
  const Eigen::Vector3d goal(-0.12, 0.0, 1.0);
  vector_t state = vector_t::Zero(9);
  manager.update(0.0, state, layout, approach, goal, true);
  // Projected past the endpoint but far off the path: no final turn or phase entry.
  state.head<3>() << -0.13, 0.3, 0.0;
  manager.update(2.0, state, layout, approach, goal, false);
  ASSERT_DOUBLE_EQ(manager.info().baseReferenceProgress, 1.0);
  EXPECT_FALSE(manager.info().yawTransitionStarted);
  state.head<3>() << -0.08, 0.0, 0.0;
  manager.update(2.1, state, layout, approach, goal, false);
  ASSERT_TRUE(manager.info().yawTransitionStarted);
  const auto yawStart = manager.info().yawTransitionStartTime;
  state(1) = 0.3;
  manager.update(2.2, state, layout, approach, goal, false);
  EXPECT_EQ(manager.info().phase, Phase::PREPARE);
  EXPECT_EQ(manager.info().yawTransitionStartTime, yawStart);
  state.setZero();
  manager.update(100.0, state, layout, approach, goal, true);
  EXPECT_FALSE(manager.info().yawTransitionStarted);
  EXPECT_DOUBLE_EQ(manager.info().baseReferenceProgress, 0.0);
  manager.update(100.01, state, layout, approach, goal, false);
  const auto progress = manager.info().baseReferenceProgress;
  manager.update(100.01, state, layout, approach, goal, false);
  EXPECT_DOUBLE_EQ(manager.info().baseReferenceProgress, progress);
  EXPECT_NEAR(progress * 0.12, 0.001, 1e-12);
}

TEST(PhaseManager, coincidentWaypointsAllowRotationWithoutTranslation) {
  const RobotLayout layout(ridgebackModelInfo());
  PhaseManagerSettings settings;
  settings.stableCycles = 1;
  PhaseManager manager(settings);
  const Eigen::Vector3d approach = Eigen::Vector3d::Zero();
  const Eigen::Vector3d goal(0.0, 0.0, M_PI_2);
  vector_t state = vector_t::Zero(9);
  const auto info = manager.update(0.0, state, layout, approach, goal, true);
  EXPECT_EQ(info.phase, Phase::PREPARE);
  EXPECT_DOUBLE_EQ(info.baseReferenceProgress, 1.0);
  EXPECT_TRUE(info.yawTransitionStarted);
  state.head<3>() = goal;
  for (size_t k = 1; k <= settings.readyStableCycles; ++k) {
    manager.update(k * 0.01, state, layout, approach, goal, false);
  }
  EXPECT_EQ(manager.info().phase, Phase::MANIPULATE);
}

TEST(ReferenceManager, publishesOnePhaseSnapshotPerSolverRun) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal.translation() = Eigen::Vector3d(0.5, 0.0, 0.2);
  config->phaseManager.activate = true;
  config->phaseManager.stableCycles = 1;
  config->phaseManager.readyStableCycles = 1;
  config->phaseManager.prepareReferenceSpeed = 1.0;
  config->phaseManager.transitionTime = 0.0;
  config->phaseManager.prepareTransitionTime = 1.0;
  config->readyPosture = vector_t::Zero(6);
  config->approachWeights = {1.0, 1.0, 0.01, 0.01};
  config->prepareWeights = {1.0, 1.0, 0.1, 0.1};
  config->manipulateWeights = {0.2, 0.0, 1.0, 1.0};

  MobileManipulatorReferenceManager manager(config);
  vector_t target(7);
  target << 1.5, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));

  vector_t state = vector_t::Zero(9);
  manager.preSolverRun(0.0, 1.0, state);
  auto snapshot = manager.snapshot();
  ASSERT_EQ(snapshot->phase, Phase::APPROACH);
  EXPECT_TRUE(snapshot->baseReference.isApprox(Eigen::Vector3d(0.5, 0.0, 0.0)));
  const size_t firstGeneration = snapshot->generation;

  state.head<3>() = snapshot->baseReference;
  manager.preSolverRun(0.1, 1.1, state);
  ASSERT_EQ(manager.snapshot()->phase, Phase::PREPARE);
  EXPECT_TRUE(manager.snapshot()->baseReference.isApprox(
      Eigen::Vector3d(0.5, 0.0, 0.0), 1e-12));

  state.head<3>() << 1.0, 0.0, 0.0;
  manager.preSolverRun(1.1, 2.1, state);
  snapshot = manager.snapshot();
  ASSERT_EQ(snapshot->phase, Phase::MANIPULATE);
  EXPECT_GT(snapshot->generation, firstGeneration);
  EXPECT_TRUE(snapshot->baseReference.isApprox(Eigen::Vector3d(1.0, 0.0, 0.0)));
  EXPECT_DOUBLE_EQ(snapshot->weights.runningEndEffector, 1.0);
}

TEST(ReferenceManager, quaternionSignFlipDoesNotResetPhase) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal = Eigen::Isometry3d::Identity();
  config->phaseManager.activate = true;
  config->phaseManager.stableCycles = 1;
  config->phaseManager.readyStableCycles = 10;
  config->phaseManager.transitionTime = 0.0;
  config->phaseManager.prepareTransitionTime = 1.0;
  config->readyPosture = vector_t::Zero(6);

  MobileManipulatorReferenceManager manager(config);
  vector_t target(7);
  target << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(
      TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));

  vector_t state = vector_t::Zero(9);
  manager.preSolverRun(0.0, 1.0, state);
  state.head<3>() = manager.snapshot()->baseReference;
  manager.preSolverRun(0.1, 1.1, state);
  ASSERT_EQ(manager.snapshot()->phase, Phase::PREPARE);

  target.tail<4>() *= -1.0;
  manager.setTargetTrajectories(
      TargetTrajectories({0.2}, {target}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.2, 1.2, state);

  EXPECT_EQ(manager.snapshot()->phase, Phase::PREPARE);
  EXPECT_TRUE(manager.snapshot()->taskTarget.leftEe.rotation().isApprox(
      Eigen::Matrix3d::Identity(), 1e-12));
}

TEST(ReferenceManager, lineOfSightYawDecouplesNonholonomicApproachHeading) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.lineOfSightYaw = true;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal.translation() = Eigen::Vector3d(0.5, 0.0, 0.2);
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);

  MobileManipulatorReferenceManager manager(config);
  vector_t target(7);
  target << 1.5, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));

  vector_t state = vector_t::Zero(9);
  state.head<2>() << 0.0, 1.0;
  manager.preSolverRun(0.0, 1.0, state);
  const auto snapshot = manager.snapshot();
  ASSERT_EQ(snapshot->phase, Phase::APPROACH);
  const Eigen::Vector2d currentPosition(0.0, 1.0);
  const Eigen::Vector2d manipulationPosition(1.0, 0.0);
  const Eigen::Vector2d expectedApproach = manipulationPosition -
      0.5 * (manipulationPosition - currentPosition).normalized();
  EXPECT_TRUE(snapshot->baseReference.head<2>().isApprox(expectedApproach, 1e-12));
  EXPECT_NEAR(snapshot->baseReference.z(),
              std::atan2(-1.0, 1.0), 1e-12);
}

TEST(ReferenceManager, forwardApproachHoldsTranslationUntilAlignedAcrossTheHorizon) {
  for (const bool horizonScheduling : {false, true}) {
    for (const double distance : {0.3, 1.0}) {
      SCOPED_TRACE(horizonScheduling);
      SCOPED_TRACE(distance);
      const auto info = ridgebackModelInfo();
      auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
      config->basePlacement.activate = true;
      config->basePlacement.allowReverseApproach = false;
      config->phaseManager.activate = true;
      config->phaseManager.predictionHorizonScheduling = horizonScheduling;
      config->phaseManager.stableCycles = 1;
      config->readyPosture = vector_t::Zero(6);
      MobileManipulatorReferenceManager manager(config);
      vector_t target(7);
      target << -distance, 0.0, 0.8, 0.0, 0.0, 1.0, 0.0;
      manager.setTargetTrajectories(TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));
      vector_t state = vector_t::Zero(9);
      manager.preSolverRun(0.0, 1.0, state);
      manager.preSolverRun(0.5, 1.5, state);
      const auto turningSnapshot = manager.snapshot();
      EXPECT_EQ(turningSnapshot->phase, distance < 0.5 ? Phase::PREPARE : Phase::APPROACH);
      for (const double time : {0.5, 1.0, 1.5, 100.0}) {
        const auto reference = turningSnapshot->baseReferenceAt(time);
        EXPECT_TRUE(reference.head<2>().isApprox(state.head<2>(), 1e-12));
        EXPECT_NEAR(std::cos(reference.z()), -1.0, 1e-12);
      }
      state(2) = -M_PI + config->basePlacement.approachYawTolerance;
      manager.preSolverRun(0.55, 1.55, state);
      const auto releaseBoundarySnapshot = manager.snapshot();
      for (const double time : {0.55, 1.0, 1.55, 100.0}) {
        EXPECT_TRUE(releaseBoundarySnapshot->baseReferenceAt(time).head<2>().isApprox(
            state.head<2>(), 1e-12));
      }

      state(2) = -M_PI + config->basePlacement.approachYawTolerance -
          0.5 * config->basePlacement.approachYawReleaseBand;
      manager.preSolverRun(0.6, 1.6, state);
      const auto halfReleaseSnapshot = manager.snapshot();
      EXPECT_LT(halfReleaseSnapshot->baseReference.x(), state(0));
      if (distance == 1.0) {
        EXPECT_NEAR(halfReleaseSnapshot->baseReference.x(), -0.25, 1e-12);
      }
      for (const double time : {0.6, 1.0, 1.6, 100.0}) {
        EXPECT_TRUE(halfReleaseSnapshot->baseReferenceAt(time).head<2>().isApprox(
            halfReleaseSnapshot->baseReference.head<2>(), 1e-12));
      }

      state(2) = -M_PI + config->basePlacement.approachYawTolerance -
          config->basePlacement.approachYawReleaseBand;
      manager.preSolverRun(0.65, 1.65, state);
      if (distance == 1.0) {
        EXPECT_NEAR(manager.snapshot()->baseReference.x(), -0.5, 1e-12);
      } else {
        EXPECT_LT(manager.snapshot()->baseReference.x(), state(0));
      }
      EXPECT_TRUE(turningSnapshot->baseReferenceAt(1.0).head<2>().isApprox(state.head<2>(), 1e-12));
    }
  }
}

TEST(ReferenceManager, usesCurrentPoseWhenInsideApproachRadius) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal = Eigen::Isometry3d::Identity();
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);

  MobileManipulatorReferenceManager manager(config);
  vector_t target(7);
  target << -0.2, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(
      TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));

  const vector_t state = vector_t::Zero(9);
  manager.preSolverRun(0.0, 1.0, state);
  const auto snapshot = manager.snapshot();
  ASSERT_EQ(snapshot->phase, Phase::APPROACH);
  EXPECT_TRUE(snapshot->baseReference.head<2>().isApprox(Eigen::Vector2d::Zero(), 1e-12));
}

YawReferenceResult prepareYawAtDistance(
    scalar_t distance, scalar_t currentYaw = 0.0,
    scalar_t manipulationYaw = M_PI_2) {
  const Eigen::Vector3d currentBasePose(-distance, 0.0, currentYaw);
  const Eigen::Vector3d approachPose(-0.5, 0.0, 0.0);
  const Eigen::Vector3d manipulationPose(0.0, 0.0, manipulationYaw);
  return computeYawReference(
      Phase::PREPARE, true, currentBasePose, approachPose, manipulationPose,
      0.0, 0.05, 0.15);
}

TEST(YawReferenceHandover, BeyondAlignmentDistanceUsesLos) {
  const auto result = prepareYawAtDistance(0.20);
  EXPECT_DOUBLE_EQ(result.blend, 0.0);
  EXPECT_NEAR(result.activeYaw, result.losYaw, 1e-12);
}

TEST(YawReferenceHandover, AtAlignmentDistanceUsesLos) {
  const auto result = prepareYawAtDistance(0.15);
  EXPECT_DOUBLE_EQ(result.blend, 0.0);
  EXPECT_NEAR(result.activeYaw, result.losYaw, 1e-12);
}

TEST(YawReferenceHandover, MidBlendUsesShortestAngleMidpoint) {
  const auto result = prepareYawAtDistance(0.10);
  EXPECT_NEAR(result.blend, 0.5, 1e-12);
  EXPECT_NEAR(result.activeYaw, M_PI_4, 1e-12);
}

TEST(YawReferenceHandover, AtManipulationDistanceUsesFinalYaw) {
  const auto result = prepareYawAtDistance(0.05);
  EXPECT_DOUBLE_EQ(result.blend, 1.0);
  EXPECT_NEAR(result.activeYaw, result.manipulationYaw, 1e-12);
}

TEST(YawReferenceHandover, InsideManipulationDistanceUsesFinalYaw) {
  const auto result = prepareYawAtDistance(0.04);
  EXPECT_DOUBLE_EQ(result.blend, 1.0);
  EXPECT_NEAR(result.activeYaw, result.manipulationYaw, 1e-12);
}

TEST(YawReferenceHandover, WrapsAcrossPlusMinusPiOnShortestPath) {
  constexpr scalar_t degrees = M_PI / 180.0;
  const scalar_t losYaw = 179.0 * degrees;
  const scalar_t distance = 0.10;
  const Eigen::Vector2d displacement(
      distance * std::cos(losYaw), distance * std::sin(losYaw));
  Eigen::Vector3d currentBasePose;
  currentBasePose << -displacement, losYaw;
  const Eigen::Vector3d manipulationPose(0.0, 0.0, -179.0 * degrees);
  const auto result = computeYawReference(
      Phase::PREPARE, true, currentBasePose, Eigen::Vector3d::Zero(),
      manipulationPose, 0.0, 0.05, 0.15);

  EXPECT_NEAR(result.blend, 0.5, 1e-12);
  EXPECT_NEAR(std::abs(result.activeYaw), M_PI, 1e-12);
  EXPECT_NEAR(std::abs(std::atan2(
      std::sin(result.activeYaw - result.losYaw),
      std::cos(result.activeYaw - result.losYaw))), degrees, 1e-12);
}

TEST(YawReferenceHandover, SelectsExistingReverseLosBeforeBlending) {
  const auto result = prepareYawAtDistance(0.10, M_PI, M_PI_2);
  ASSERT_TRUE(result.selectedReverse);
  EXPECT_NEAR(std::abs(result.losYaw), M_PI, 1e-12);
  EXPECT_NEAR(result.blend, 0.5, 1e-12);
  EXPECT_NEAR(result.activeYaw, 3.0 * M_PI_4, 1e-12);
}

TEST(YawReferenceHandover, WrapsAcrossPlusMinusPiOnShortestPathForSchedule) {
  constexpr scalar_t degrees = M_PI / 180.0;
  const scalar_t activeYaw = computeBlendedYaw(
      179.0 * degrees, -179.0 * degrees, 0.5);
  EXPECT_NEAR(std::abs(activeYaw), M_PI, 1e-12);
}

TEST(YawReferenceHandover, ReverseLosIsSelectedBeforeBlend) {
  const auto raw = prepareYawAtDistance(0.10, M_PI, M_PI_2);
  ASSERT_TRUE(raw.selectedReverse);
  const scalar_t activeYaw = computeBlendedYaw(
      raw.losYaw, raw.manipulationYaw, 0.75);
  EXPECT_NEAR(activeYaw, 5.0 * M_PI / 8.0, 1e-12);
}

TEST(ReferenceManager, holdsOldReferenceUntilAsynchronousOptimizerResult) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal.translation() = Eigen::Vector3d(0.5, 0.0, 0.2);
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);

  MobileManipulatorReferenceManager manager(config);
  auto optimizer = std::make_shared<FakePlacementOptimizer>();
  manager.setBasePlacementOptimizer(optimizer);
  vector_t state = vector_t::Zero(9);

  vector_t firstTarget(7);
  firstTarget << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {firstTarget}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.0, state);
  ASSERT_EQ(optimizer->callbacks.size(), 1U);
  EXPECT_TRUE(manager.snapshot()->baseReference.isApprox(state.head<3>()));
  EXPECT_DOUBLE_EQ(manager.snapshot()->weights.baseTracking, 0.0);
  EXPECT_DOUBLE_EQ(manager.snapshot()->weights.readyPosture, 0.0);
  EXPECT_DOUBLE_EQ(manager.snapshot()->weights.runningEndEffector, 0.0);
  EXPECT_DOUBLE_EQ(manager.snapshot()->weights.finalEndEffector, 0.0);

  // Complete the first request so the second request has an established
  // reference to hold while its optimizer result is pending.
  OptimizedBasePlacement firstResult;
  firstResult.success = true;
  firstResult.basePose << 0.5, 0.0, 0.0;
  optimizer->callbacks.front()(firstResult);
  manager.preSolverRun(0.05, 1.05, state);
  const Eigen::Vector3d oldManipulation = manager.snapshot()->baseHoldPose;
  const size_t oldGeneration = manager.snapshot()->generation;

  vector_t secondTarget(7);
  secondTarget << 1.5875754, -1.2428432, 0.8293589, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories(
      {0.1}, {secondTarget}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.1, 1.1, state);
  ASSERT_EQ(optimizer->callbacks.size(), 2U);
  EXPECT_EQ(manager.snapshot()->generation, oldGeneration);
  EXPECT_TRUE(manager.snapshot()->baseHoldPose.isApprox(oldManipulation));

  OptimizedBasePlacement result;
  result.success = true;
  result.basePose << 0.7, -0.4, 1.1;
  result.manipulability = 0.2;
  result.radialDistance = 0.8;
  result.compositeScore = 0.725;
  optimizer->callbacks.back()(result);
  manager.preSolverRun(0.2, 1.2, state);
  EXPECT_GT(manager.snapshot()->generation, oldGeneration);
  EXPECT_TRUE(manager.snapshot()->baseHoldPose.isApprox(result.basePose));
}

TEST(ReferenceManager, staleHoldRequestDoesNotRejectReplacementTarget) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.approachDistance = 0.5;
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);
  MobileManipulatorReferenceManager manager(config);
  vector_t oldTarget(7), newTarget(7);
  oldTarget << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  newTarget << 1.2, 0.1, 0.9, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {oldTarget}, {vector_t::Zero(8)}));
  manager.requestHold("STALE_CANCEL", oldTarget);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.1}, {newTarget}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.1, 1.1, vector_t::Zero(9));
  EXPECT_FALSE(manager.snapshot()->taskFailed);
  EXPECT_TRUE(manager.snapshot()->taskTarget.leftEe.translation().isApprox(
      newTarget.head<3>(), 1e-12));
}

TEST(ReferenceManager, equivalentQuaternionHoldCancelsThePhysicalTarget) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);
  MobileManipulatorReferenceManager manager(config);

  const Eigen::Quaterniond orientation(
      Eigen::AngleAxisd(3.5, Eigen::Vector3d::UnitZ()));
  ASSERT_LT(orientation.w(), 0.0);
  vector_t target(7);
  target << 1.0, 0.0, 0.8, orientation.coeffs();
  const vector_t state = vector_t::Zero(9);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.0, state);

  manager.requestHold("TASK_CANCELED", target);
  manager.preSolverRun(0.1, 1.1, state);

  ASSERT_TRUE(manager.snapshot()->taskFailed);
  EXPECT_EQ(manager.snapshot()->failureReason, "TASK_CANCELED");
}

TEST(ReferenceManager, optimizerWithoutCallbackTimesOut) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  config->basePlacement.optimizerResultTimeout = 0.5;
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);
  MobileManipulatorReferenceManager manager(config);
  auto optimizer = std::make_shared<FakePlacementOptimizer>();
  manager.setBasePlacementOptimizer(optimizer);

  vector_t target(7);
  target << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  const vector_t state = vector_t::Zero(9);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.0, state);
  ASSERT_EQ(optimizer->callbacks.size(), 1U);

  manager.preSolverRun(0.6, 1.6, state);
  ASSERT_TRUE(manager.snapshot()->taskFailed);
  EXPECT_EQ(manager.snapshot()->failureReason, "OPTIMIZER_RESULT_TIMEOUT");
}

TEST(ReferenceManager, replacementWaitsForSupersededOptimizerRequest) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);
  MobileManipulatorReferenceManager manager(config);
  auto optimizer = std::make_shared<FakePlacementOptimizer>();
  manager.setBasePlacementOptimizer(optimizer);
  const vector_t state = vector_t::Zero(9);

  vector_t firstTarget(7), replacementTarget(7);
  firstTarget << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  replacementTarget << -1.0, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0;
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {firstTarget}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.0, state);
  ASSERT_EQ(optimizer->requests.size(), 1U);

  manager.setTargetTrajectories(TargetTrajectories(
      {0.1}, {replacementTarget}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.1, 1.1, state);
  EXPECT_EQ(optimizer->requests.size(), 1U);

  OptimizedBasePlacement supersededResult;
  supersededResult.success = true;
  supersededResult.basePose << 0.5, 0.0, 0.0;
  optimizer->callbacks.front()(supersededResult);
  manager.preSolverRun(0.2, 1.2, state);
  ASSERT_EQ(optimizer->requests.size(), 2U);
  EXPECT_TRUE(optimizer->requests.back().leftEe.translation().isApprox(
      replacementTarget.head<3>(), 1e-12));

  OptimizedBasePlacement replacementResult;
  replacementResult.success = true;
  replacementResult.basePose << -0.6, 0.1, 2.8;
  optimizer->callbacks.back()(replacementResult);
  manager.preSolverRun(0.3, 1.3, state);
  EXPECT_TRUE(manager.snapshot()->baseHoldPose.isApprox(
      replacementResult.basePose, 1e-12));
  EXPECT_TRUE(manager.snapshot()->taskTarget.leftEe.translation().isApprox(
      replacementTarget.head<3>(), 1e-12));
}

TEST(ReferenceManager, rejectedBusyOptimizerRequestRetriesWithBackoff) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  config->phaseManager.activate = true;
  config->readyPosture = vector_t::Zero(6);
  MobileManipulatorReferenceManager manager(config);
  auto optimizer = std::make_shared<FakePlacementOptimizer>();
  manager.setBasePlacementOptimizer(optimizer);

  vector_t target(7);
  target << 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0;
  const vector_t state = vector_t::Zero(9);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.0, state);
  ASSERT_EQ(optimizer->callbacks.size(), 1U);

  OptimizedBasePlacement rejected;
  rejected.errorReason = "GOAL_REJECTED";
  optimizer->callbacks.front()(rejected);
  manager.preSolverRun(0.01, 1.01, state);
  EXPECT_EQ(optimizer->requests.size(), 1U);
  EXPECT_FALSE(manager.snapshot()->taskFailed);
  manager.preSolverRun(0.05, 1.05, state);
  EXPECT_EQ(optimizer->requests.size(), 1U);
  manager.preSolverRun(0.12, 1.12, state);
  EXPECT_EQ(optimizer->requests.size(), 2U);
}

TEST(PhaseCosts, haveExactQuadraticDerivativesForFixedSnapshot) {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  const RobotLayout layout(info);
  ReferenceSnapshot snapshot;
  snapshot.baseReference << 1.0, 2.0, 0.25;
  snapshot.readyPosture = vector_t::Constant(6, 0.5);
  snapshot.weights.baseTracking = 2.0;
  snapshot.weights.readyPosture = 3.0;
  auto store = std::make_shared<ReferenceSnapshotStore>(snapshot);
  BaseTrackingCost baseCost(layout, matrix_t::Identity(3, 3), store);
  ReadyPostureCost readyCost(layout, matrix_t::Identity(6, 6), store);

  vector_t state = vector_t::Zero(9);
  state.head<3>() << 2.0, 4.0, 0.75;
  state.tail(6).setConstant(1.5);
  const TargetTrajectories targets;
  const PreComputation preComp;

  const auto baseApprox = baseCost.getQuadraticApproximation(0.0, state, targets, preComp);
  EXPECT_DOUBLE_EQ(baseApprox.f, 5.25);
  EXPECT_TRUE(baseApprox.dfdx.head<3>().isApprox(Eigen::Vector3d(2.0, 4.0, 1.0)));
  EXPECT_TRUE((baseApprox.dfdxx.topLeftCorner<3, 3>().isApprox(2.0 * Eigen::Matrix3d::Identity())));

  const auto readyApprox = readyCost.getQuadraticApproximation(0.0, state, targets, preComp);
  EXPECT_DOUBLE_EQ(readyApprox.f, 9.0);
  EXPECT_TRUE(readyApprox.dfdx.head<3>().isZero());
  EXPECT_TRUE(readyApprox.dfdx.tail(6).isApprox(vector_t::Constant(6, 3.0)));
  EXPECT_TRUE(readyApprox.dfdxx.bottomRightCorner(6, 6).isApprox(3.0 * matrix_t::Identity(6, 6)));
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
