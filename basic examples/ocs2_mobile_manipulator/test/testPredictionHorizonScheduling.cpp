#include <cmath>
#include <memory>
#include <string>

#include <gtest/gtest.h>

#include <ocs2_core/PreComputation.h>

#include "ocs2_mobile_manipulator/cost/BaseTrackingCost.h"
#include "ocs2_mobile_manipulator/cost/ReadyPostureCost.h"
#include "ocs2_mobile_manipulator/cost/SnapshotScaledStateCost.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementOptimizerInterface.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"

namespace ocs2::mobile_manipulator {
namespace {

constexpr scalar_t kDegrees = M_PI / 180.0;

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

PhaseWeights approachWeights() {
  return {1.0, 1.0, 0.02, 0.02};
}

PhaseWeights prepareWeights() {
  return {1.0, 1.0, 0.10, 0.10};
}

PhaseWeights manipulateWeights() {
  return {10.0, 0.20, 1.0, 1.0};
}

void expectWeightsNear(
    const PhaseWeights& actual, const PhaseWeights& expected,
    scalar_t tolerance = 1e-12) {
  EXPECT_NEAR(actual.baseTracking, expected.baseTracking, tolerance);
  EXPECT_NEAR(actual.readyPosture, expected.readyPosture, tolerance);
  EXPECT_NEAR(actual.runningEndEffector, expected.runningEndEffector, tolerance);
  EXPECT_NEAR(actual.finalEndEffector, expected.finalEndEffector, tolerance);
}

BaseReferenceSchedule makePrepareBaseSchedule() {
  BaseReferenceSchedule schedule;
  schedule.predictionHorizonScheduling = true;
  schedule.phase = Phase::PREPARE;
  schedule.frozenReference << -1.0, -1.0, 0.0;
  schedule.approachPose << 0.0, 0.0, 0.0;
  schedule.prepareStartPose = schedule.approachPose;
  schedule.manipulationPose << 2.0, 4.0, 0.0;
  schedule.referenceProgress = 0.5;
  schedule.prepareMotionStartTime = 10.0;
  schedule.prepareTransitionTime = 2.0;
  return schedule;
}

TaskWeightSchedule makePrepareWeightSchedule() {
  TaskWeightSchedule schedule;
  schedule.predictionHorizonScheduling = true;
  schedule.phase = Phase::PREPARE;
  schedule.frozenWeights = prepareWeights();
  schedule.approachWeights = approachWeights();
  schedule.prepareWeights = prepareWeights();
  schedule.manipulateWeights = manipulateWeights();
  schedule.prepareMotionStartTime = 10.0;
  schedule.prepareTransitionTime = 2.0;
  schedule.priorityTransitionTime = 0.5;
  return schedule;
}

TaskWeightSchedule makeManipulateWeightSchedule() {
  TaskWeightSchedule schedule;
  schedule.predictionHorizonScheduling = true;
  schedule.phase = Phase::MANIPULATE;
  schedule.phaseEntryTime = 20.0;
  schedule.frozenWeights = prepareWeights();
  schedule.approachWeights = approachWeights();
  schedule.prepareWeights = prepareWeights();
  schedule.manipulateWeights = manipulateWeights();
  schedule.priorityTransitionTime = 0.5;
  return schedule;
}

std::shared_ptr<RobotTaskConfig> makeManagerConfig() {
  const ManipulatorModelInfo info = ridgebackModelInfo();
  auto config = std::make_shared<RobotTaskConfig>(info, RobotLayout(info));
  config->basePlacement.activate = true;
  config->basePlacement.approachDistance = 0.5;
  config->basePlacement.baseToEeNominal.translation() =
      Eigen::Vector3d(0.5, 0.0, 0.2);
  config->phaseManager.activate = true;
  config->phaseManager.predictionHorizonScheduling = true;
  config->phaseManager.stableCycles = 1;
  config->phaseManager.readyStableCycles = 100;
  config->phaseManager.transitionTime = 0.5;
  config->phaseManager.prepareTransitionTime = 2.0;
  config->readyPosture = vector_t::Zero(6);
  config->baseTrackingQ = matrix_t::Identity(3, 3);
  config->readyPostureQ = matrix_t::Identity(6, 6);
  config->approachWeights = approachWeights();
  config->prepareWeights = prepareWeights();
  config->manipulateWeights = manipulateWeights();
  return config;
}

vector_t targetAt(scalar_t x, scalar_t yaw = 0.0) {
  vector_t target(7);
  const scalar_t halfYaw = 0.5 * yaw;
  target << x, 0.0, 0.8, 0.0, 0.0,
            std::sin(halfYaw), std::cos(halfYaw);
  return target;
}

class FakePlacementOptimizer final : public BasePlacementOptimizerInterface {
 public:
  bool request(const MobileManipulatorTarget&, Completion completion,
               std::string&) override {
    completions.push_back(std::move(completion));
    return true;
  }

  std::vector<Completion> completions;
};

class TestStateCost final : public StateCost {
 public:
  TestStateCost* clone() const override { return new TestStateCost(*this); }

  scalar_t getValue(scalar_t, const vector_t&, const TargetTrajectories&,
                    const PreComputation&) const override {
    return 2.0;
  }

  ScalarFunctionQuadraticApproximation getQuadraticApproximation(
      scalar_t, const vector_t& state, const TargetTrajectories&,
      const PreComputation&) const override {
    ScalarFunctionQuadraticApproximation approximation;
    approximation.f = 2.0;
    approximation.dfdx = vector_t::Ones(state.size());
    approximation.dfdxx = matrix_t::Identity(state.size(), state.size());
    return approximation;
  }
};

TEST(PredictionHorizonSchedule, approachRemainsStaticForAllFutureTimes) {
  BaseReferenceSchedule base;
  base.predictionHorizonScheduling = true;
  base.phase = Phase::APPROACH;
  base.frozenReference << 0.4, -0.2, 0.3;

  TaskWeightSchedule weights;
  weights.predictionHorizonScheduling = true;
  weights.phase = Phase::APPROACH;
  weights.approachWeights = approachWeights();
  weights.prepareWeights = prepareWeights();
  weights.manipulateWeights = manipulateWeights();

  for (const scalar_t time : {0.0, 0.75, 1.5, 100.0}) {
    EXPECT_TRUE(base.evaluate(time).isApprox(base.frozenReference, 1e-12));
    expectWeightsNear(weights.evaluate(time), approachWeights());
  }
}

TEST(PredictionHorizonSchedule, preparePositionPreservesGeometricLookahead) {
  const scalar_t progressValues[] = {0.0, 0.25, 0.5, 0.75, 1.0};
  for (size_t index = 0; index < 5; ++index) {
    auto schedule = makePrepareBaseSchedule();
    schedule.referenceProgress = progressValues[index];
    const Eigen::Vector3d expected =
        progressValues[index] * schedule.manipulationPose;
    // The current-state snapshot fixes the progress for the complete
    // horizon; query time must no longer advance the PREPARE position.
    for (const scalar_t time : {10.0, 10.5, 11.0, 12.0, 100.0}) {
      EXPECT_TRUE(schedule.evaluate(time).isApprox(expected, 1e-12));
    }
  }
}

TEST(PredictionHorizonSchedule, prepareYawUsesShortestWrappedPath) {
  BaseReferenceSchedule schedule = makePrepareBaseSchedule();
  schedule.prepareStartPose.z() = 179.0 * kDegrees;
  schedule.manipulationPose.z() = -179.0 * kDegrees;
  schedule.referenceProgress = 1.0;
  schedule.yawTransitionStarted = true;
  schedule.yawTransitionStartTime = 10.0;
  schedule.yawTransitionTime = 2.0;

  const scalar_t startYaw = schedule.evaluate(10.0).z();
  const scalar_t midpointYaw = schedule.evaluate(11.0).z();
  const scalar_t endYaw = schedule.evaluate(12.0).z();
  EXPECT_NEAR(startYaw, 179.0 * kDegrees, 1e-12);
  EXPECT_NEAR(std::abs(midpointYaw), M_PI, 1e-12);
  EXPECT_NEAR(endYaw, -179.0 * kDegrees, 1e-12);
  EXPECT_LT(std::abs(std::atan2(
      std::sin(endYaw - midpointYaw), std::cos(endYaw - midpointYaw))),
      2.0 * kDegrees);
}

TEST(PredictionHorizonSchedule, prepareYawRemainsApproachYawUntilLatched) {
  BaseReferenceSchedule schedule = makePrepareBaseSchedule();
  schedule.prepareStartPose << -1.0, 0.0, 0.0;
  schedule.manipulationPose << 0.0, 0.0, M_PI_2;
  schedule.referenceProgress = 0.5;
  for (const scalar_t time : {10.0, 10.5, 11.0, 12.0}) {
    EXPECT_DOUBLE_EQ(schedule.evaluate(time).z(), 0.0);
  }

  schedule.yawTransitionStarted = true;
  schedule.yawTransitionStartTime = 20.0;
  schedule.yawTransitionTime = 1.0;
  EXPECT_DOUBLE_EQ(schedule.evaluate(20.0).head<2>().x(), 0.0);
  EXPECT_NEAR(schedule.evaluate(21.0).z(), M_PI_2, 1e-12);
}

TEST(PredictionHorizonSchedule, prepareUsesCapturedLineOfSightYawUntilLatched) {
  BaseReferenceSchedule schedule = makePrepareBaseSchedule();
  schedule.lineOfSightYaw = true;
  schedule.prepareLosYaw = -0.73;

  for (const scalar_t time : {10.0, 10.5, 12.0}) {
    EXPECT_DOUBLE_EQ(schedule.evaluate(time).z(), -0.73);
  }
}

TEST(PredictionHorizonSchedule, prepareWeightsRemainStateGatedAfterBaseMotionEnds) {
  const TaskWeightSchedule schedule = makePrepareWeightSchedule();
  expectWeightsNear(schedule.evaluate(10.0), prepareWeights());
  expectWeightsNear(schedule.evaluate(11.49), prepareWeights());
  expectWeightsNear(schedule.evaluate(11.5), prepareWeights());
  expectWeightsNear(schedule.evaluate(11.75), prepareWeights());
  expectWeightsNear(schedule.evaluate(12.0), prepareWeights());
  expectWeightsNear(schedule.evaluate(13.0), prepareWeights());
}

TEST(PredictionHorizonSchedule, manipulateWeightsTransitionFromActualPhaseEntry) {
  const TaskWeightSchedule schedule = makeManipulateWeightSchedule();
  expectWeightsNear(schedule.evaluate(19.9), prepareWeights());
  expectWeightsNear(schedule.evaluate(20.0), prepareWeights());

  PhaseWeights midpoint;
  midpoint.baseTracking = 5.5;
  midpoint.readyPosture = 0.6;
  midpoint.runningEndEffector = 0.55;
  midpoint.finalEndEffector = 0.55;
  expectWeightsNear(schedule.evaluate(20.25), midpoint);
  expectWeightsNear(schedule.evaluate(20.5), manipulateWeights());
  expectWeightsNear(schedule.evaluate(21.0), manipulateWeights());
}

TEST(PredictionHorizonSchedule, oneGenerationKeepsStateAwareBaseReferenceFixedAcrossHorizon) {
  ReferenceSnapshot snapshot;
  snapshot.generation = 42;
  snapshot.baseReferenceSchedule = makePrepareBaseSchedule();
  snapshot.taskWeightSchedule = makePrepareWeightSchedule();

  const size_t generation = snapshot.generation;
  EXPECT_TRUE(snapshot.baseReferenceAt(10.0).isApprox(
      snapshot.baseReferenceAt(11.75), 1e-12));
  EXPECT_TRUE(snapshot.baseReferenceAt(11.75).isApprox(
      snapshot.baseReferenceAt(12.0), 1e-12));
  EXPECT_TRUE(snapshot.weightsAt(11.5).baseTracking ==
              snapshot.weightsAt(11.75).baseTracking);
  EXPECT_TRUE(snapshot.weightsAt(11.75).baseTracking ==
              snapshot.weightsAt(12.0).baseTracking);
  EXPECT_TRUE(snapshot.weightsAt(11.5).readyPosture ==
              snapshot.weightsAt(12.0).readyPosture);
  EXPECT_EQ(snapshot.generation, generation);
}

TEST(PredictionHorizonSchedule, frozenCompatibilityIgnoresFutureQueryTime) {
  ReferenceSnapshot snapshot;
  snapshot.baseReference << 0.3, -0.1, 0.2;
  snapshot.weights = {2.0, 3.0, 4.0, 5.0};
  snapshot.baseReferenceSchedule = makePrepareBaseSchedule();
  snapshot.taskWeightSchedule = makePrepareWeightSchedule();
  snapshot.baseReferenceSchedule.predictionHorizonScheduling = false;
  snapshot.taskWeightSchedule.predictionHorizonScheduling = false;

  for (const scalar_t time : {10.0, 11.0, 12.0, 20.0}) {
    EXPECT_TRUE(snapshot.baseReferenceAt(time).isApprox(snapshot.baseReference, 1e-12));
    expectWeightsNear(snapshot.weightsAt(time), snapshot.weights);
  }
}

TEST(PredictionHorizonSchedule, newTaskResetsPrepareTimeline) {
  auto config = makeManagerConfig();
  MobileManipulatorReferenceManager manager(config);
  vector_t state = vector_t::Zero(9);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {targetAt(1.5)}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.5, state);
  state.head<3>() = manager.snapshot()->baseReference;
  manager.preSolverRun(0.1, 1.6, state);

  const auto prepareSnapshot = manager.snapshot();
  ASSERT_EQ(prepareSnapshot->phase, Phase::PREPARE);
  ASSERT_TRUE(prepareSnapshot->prepareMotionStartTime.has_value());
  const Eigen::Vector3d oldManipulation =
      prepareSnapshot->baseReferenceSchedule.manipulationPose;

  manager.setTargetTrajectories(TargetTrajectories(
      {0.2}, {targetAt(2.5, M_PI_2)}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.2, 1.7, state);
  const auto newSnapshot = manager.snapshot();
  ASSERT_EQ(newSnapshot->phase, Phase::APPROACH);
  EXPECT_FALSE(newSnapshot->prepareMotionStartTime.has_value());
  EXPECT_FALSE(newSnapshot->baseReferenceSchedule.prepareMotionStartTime.has_value());
  EXPECT_FALSE(newSnapshot->baseReferenceSchedule.manipulationPose.isApprox(
      oldManipulation, 1e-12));
  EXPECT_TRUE(newSnapshot->baseReferenceAt(0.2).isApprox(
      newSnapshot->baseReferenceAt(1.7), 1e-12));
}

TEST(PredictionHorizonSchedule, delayedOptimizerResultBuildsNewGenerationSchedule) {
  auto config = makeManagerConfig();
  config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  MobileManipulatorReferenceManager manager(config);
  auto optimizer = std::make_shared<FakePlacementOptimizer>();
  manager.setBasePlacementOptimizer(optimizer);
  const vector_t state = vector_t::Zero(9);

  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {targetAt(1.5)}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.0, 1.5, state);
  ASSERT_EQ(optimizer->completions.size(), 1U);
  const size_t oldGeneration = manager.snapshot()->generation;
  const Eigen::Vector3d oldManipulation =
      manager.snapshot()->baseReferenceSchedule.manipulationPose;

  manager.setTargetTrajectories(TargetTrajectories(
      {0.1}, {targetAt(2.5)}, {vector_t::Zero(8)}));
  manager.preSolverRun(0.1, 1.6, state);
  EXPECT_GT(manager.snapshot()->generation, oldGeneration);
  EXPECT_EQ(manager.snapshot()->phase, Phase::APPROACH);

  OptimizedBasePlacement result;
  result.success = true;
  result.basePose << 0.7, -0.4, 1.1;
  optimizer->completions.back()(result);
  manager.preSolverRun(0.2, 1.7, state);
  ASSERT_EQ(optimizer->completions.size(), 2U);
  optimizer->completions.back()(result);
  manager.preSolverRun(0.3, 1.8, state);
  const auto newSnapshot = manager.snapshot();
  EXPECT_GT(newSnapshot->generation, oldGeneration);
  EXPECT_TRUE(newSnapshot->baseReferenceSchedule.manipulationPose.isApprox(
      result.basePose, 1e-12));
  EXPECT_FALSE(newSnapshot->baseReferenceSchedule.manipulationPose.isApprox(
      oldManipulation, 1e-12));
  EXPECT_FALSE(newSnapshot->prepareMotionStartTime.has_value());
}

ReferenceSnapshot derivativeSnapshot() {
  ReferenceSnapshot snapshot;
  snapshot.readyPosture = vector_t::Constant(6, 0.5);
  snapshot.baseReferenceSchedule = makePrepareBaseSchedule();
  snapshot.baseReferenceSchedule.prepareStartPose << 1.0, 2.0, 0.25;
  snapshot.baseReferenceSchedule.manipulationPose =
      snapshot.baseReferenceSchedule.prepareStartPose;
  snapshot.taskWeightSchedule = makePrepareWeightSchedule();
  return snapshot;
}

TEST(PredictionHorizonCosts, baseDerivativesUseQueryTimeReferenceAndWeight) {
  const RobotLayout layout(ridgebackModelInfo());
  auto store = std::make_shared<ReferenceSnapshotStore>(derivativeSnapshot());
  BaseTrackingCost cost(layout, matrix_t::Identity(3, 3), store);
  vector_t state = vector_t::Zero(9);
  state.head<3>() << 2.0, 4.0, 0.75;
  const TargetTrajectories targets;
  const PreComputation preComp;

  const auto approximation =
      cost.getQuadraticApproximation(11.75, state, targets, preComp);
  EXPECT_NEAR(approximation.f, 2.625, 1e-12);
  EXPECT_TRUE(approximation.dfdx.head<3>().isApprox(
      Eigen::Vector3d(1.0, 2.0, 0.5), 1e-12));
  EXPECT_TRUE((approximation.dfdxx.topLeftCorner<3, 3>().isApprox(
      Eigen::Matrix3d::Identity(), 1e-12)));
}

TEST(PredictionHorizonCosts, readyDerivativesUseQueryTimeWeight) {
  const RobotLayout layout(ridgebackModelInfo());
  auto store = std::make_shared<ReferenceSnapshotStore>(derivativeSnapshot());
  ReadyPostureCost cost(layout, matrix_t::Identity(6, 6), store);
  vector_t state = vector_t::Zero(9);
  state.tail(6).setConstant(1.5);
  const TargetTrajectories targets;
  const PreComputation preComp;

  const auto approximation =
      cost.getQuadraticApproximation(11.75, state, targets, preComp);
  EXPECT_NEAR(approximation.f, 3.0, 1e-12);
  EXPECT_TRUE(approximation.dfdx.tail(6).isApprox(
      vector_t::Ones(6), 1e-12));
  EXPECT_TRUE(approximation.dfdxx.bottomRightCorner(6, 6).isApprox(
      matrix_t::Identity(6, 6), 1e-12));
}

TEST(PredictionHorizonCosts, runningAndFinalEeScalingUseTheirQueryTimes) {
  auto store = std::make_shared<ReferenceSnapshotStore>(derivativeSnapshot());
  SnapshotScaledStateCost running(
      std::make_unique<TestStateCost>(), SnapshotWeight::RunningEndEffector, store);
  SnapshotScaledStateCost terminal(
      std::make_unique<TestStateCost>(), SnapshotWeight::FinalEndEffector, store);
  const vector_t state = vector_t::Zero(9);
  const TargetTrajectories targets;
  const PreComputation preComp;

  const auto runningApproximation =
      running.getQuadraticApproximation(11.75, state, targets, preComp);
  EXPECT_NEAR(runningApproximation.f, 0.2, 1e-12);
  EXPECT_TRUE(runningApproximation.dfdx.isApprox(
      vector_t::Constant(9, 0.1), 1e-12));
  EXPECT_TRUE(runningApproximation.dfdxx.isApprox(
      0.1 * matrix_t::Identity(9, 9), 1e-12));

  EXPECT_DOUBLE_EQ(terminal.getValue(11.5, state, targets, preComp), 0.2);
  EXPECT_DOUBLE_EQ(terminal.getValue(12.0, state, targets, preComp), 0.2);
}

TEST(PredictionHorizonCosts, clonesObserveTheSamePublishedScheduleStore) {
  const RobotLayout layout(ridgebackModelInfo());
  ReferenceSnapshot initial = derivativeSnapshot();
  auto store = std::make_shared<ReferenceSnapshotStore>(initial);
  BaseTrackingCost originalBase(layout, matrix_t::Identity(3, 3), store);
  ReadyPostureCost originalReady(layout, matrix_t::Identity(6, 6), store);
  SnapshotScaledStateCost originalEe(
      std::make_unique<TestStateCost>(), SnapshotWeight::RunningEndEffector, store);
  std::unique_ptr<StateCost> clonedBase(originalBase.clone());
  std::unique_ptr<StateCost> clonedReady(originalReady.clone());
  std::unique_ptr<StateCost> clonedEe(originalEe.clone());

  ReferenceSnapshot updated = derivativeSnapshot();
  updated.baseReferenceSchedule.prepareStartPose << -1.0, -2.0, -0.25;
  updated.baseReferenceSchedule.manipulationPose =
      updated.baseReferenceSchedule.prepareStartPose;
  updated.taskWeightSchedule.prepareWeights = {3.0, 4.0, 0.25, 0.5};
  updated.taskWeightSchedule.manipulateWeights =
      updated.taskWeightSchedule.prepareWeights;
  store->publish(updated);

  const vector_t state = vector_t::Zero(9);
  const TargetTrajectories targets;
  const PreComputation preComp;
  EXPECT_DOUBLE_EQ(originalBase.getValue(10.0, state, targets, preComp),
                   clonedBase->getValue(10.0, state, targets, preComp));
  EXPECT_DOUBLE_EQ(originalReady.getValue(10.0, state, targets, preComp),
                   clonedReady->getValue(10.0, state, targets, preComp));
  EXPECT_DOUBLE_EQ(originalEe.getValue(10.0, state, targets, preComp),
                   clonedEe->getValue(10.0, state, targets, preComp));
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
