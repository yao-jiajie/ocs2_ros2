#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <ocs2_core/augmented_lagrangian/AugmentedLagrangian.h>
#include <ocs2_core/constraint/LinearStateInputConstraint.h>
#include <ocs2_core/penalties/penalties/QuadraticPenalty.h>
#include <ocs2_core/penalties/Penalties.h>
#include <ocs2_core/soft_constraint/StateSoftConstraint.h>
#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mpc/MPC_MRT_Interface.h>
#include <ocs2_robotic_assets/package_path.h>

#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/JointVelocityCommandFilter.h"
#include "ocs2_mobile_manipulator/constraint/EndEffectorConstraint.h"
#include "ocs2_mobile_manipulator/cost/ReadyPostureCost.h"
#include "ocs2_mobile_manipulator/package_path.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementOptimizerInterface.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"

namespace ocs2::mobile_manipulator {
namespace {

class GrwvReference : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    interface = std::make_unique<MobileManipulatorInterface>(
        getPath() + "/config/grwv1_0_0/task.info", "/tmp/ocs2_grwv_reference_test",
        ocs2::robotic_assets::getPath() + "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf");
  }
  static void TearDownTestSuite() { interface.reset(); }

  void SetUp() override {
    config = std::make_shared<RobotTaskConfig>(interface->getRobotTaskConfig());
    config->armMotion.referenceVelocity = 0.4;
    config->armMotion.referenceAcceleration = 0.8;
    planner = std::make_unique<ArmReferencePlanner>(interface->getPinocchioInterface(), config);
    initial = interface->getInitialState();
    goal = initial.tail(21);
    goal(7) = -0.35;
    goal(8) = 0.7;
    goal(10) = -1.35;
    goal(12) = 0.3;
    goal(14) = -0.2;
    goal(15) = -0.65;
    goal(17) = -1.45;
    goal(19) = -0.25;
    trajectory = planner->plan(0.0, initial, vector_t::Zero(21), goal, initial.head<3>(), true);
    ASSERT_NE(trajectory, nullptr);
    snapshot.phase = Phase::MANIPULATE;
    snapshot.armTrajectory = trajectory;
    snapshot.readyPosture = initial.tail(21);
    snapshot.weights.readyPosture = 1.0;
    snapshot.taskTarget.dualArm = true;
    vector_t finalState = initial;
    finalState.tail(21) = goal;
    const auto poses = planner->endEffectorPoses(finalState);
    snapshot.taskTarget.leftEe = poses[0];
    snapshot.taskTarget.rightEe = poses[1];
    store = std::make_shared<ReferenceSnapshotStore>(snapshot);
    referenceManager = std::make_shared<ReferenceManager>();
    vector_t task(14);
    for (size_t hand = 0; hand < 2; ++hand) {
      task.segment<3>(7 * hand) = poses[hand].translation();
      task.segment<4>(7 * hand + 3) = Eigen::Quaterniond(poses[hand].linear()).coeffs();
    }
    referenceManager->setTargetTrajectories(TargetTrajectories({0.0}, {task}, {vector_t::Zero(23)}));
  }

  std::unique_ptr<EndEffectorConstraint> constraint(std::shared_ptr<const ReferenceSnapshotStore> snapshots) const {
    const auto& info = config->modelInfo;
    MobileManipulatorPinocchioMapping mapping(info);
    PinocchioEndEffectorKinematics kinematics(interface->getPinocchioInterface(), mapping, {info.eeFrame, info.eeFrame1});
    return std::make_unique<EndEffectorConstraint>(kinematics, *referenceManager, true, std::move(snapshots));
  }

  std::unique_ptr<StateCost> eeCost() const {
    // Both hands use muPosition=muOrientation=50 in the GRWV baseline.
    return std::make_unique<StateSoftConstraint>(constraint(store), std::make_unique<QuadraticPenalty>(50.0));
  }

  vector_t at(double time) const {
    vector_t state = initial;
    state.tail(21) = trajectory->position(time);
    return state;
  }

  inline static std::unique_ptr<MobileManipulatorInterface> interface;
  std::shared_ptr<RobotTaskConfig> config;
  std::unique_ptr<ArmReferencePlanner> planner;
  vector_t initial, goal;
  std::shared_ptr<const ArmReferenceTrajectory> trajectory;
  ReferenceSnapshot snapshot;
  std::shared_ptr<ReferenceSnapshotStore> store;
  std::shared_ptr<ReferenceManager> referenceManager;
};

TEST_F(GrwvReference, BothFramesMatchFullStateFkAndRespectMotionBounds) {
  ASSERT_EQ(trajectory->endEffectorReferences.size(), 2);
  EXPECT_EQ(trajectory->endEffectorReferences.frame(0), config->modelInfo.eeFrame);
  EXPECT_EQ(trajectory->endEffectorReferences.frame(1), config->modelInfo.eeFrame1);
  auto pin = interface->getPinocchioInterface();
  MobileManipulatorPinocchioMapping mapping(config->modelInfo);
  for (const double t : trajectory->endEffectorReferences.sampleTimes()) {
    const vector_t state = at(t);
    pinocchio::forwardKinematics(pin.getModel(), pin.getData(), mapping.getPinocchioJointPosition(state));
    pinocchio::updateFramePlacements(pin.getModel(), pin.getData());
    for (size_t hand = 0; hand < 2; ++hand) {
      const auto id = pin.getModel().getFrameId(hand == 0 ? "left_end_effector_link" : "right_end_effector_link");
      const auto pose = trajectory->endEffector(t, hand);
      EXPECT_TRUE(pose.translation().isApprox(pin.getData().oMf[id].translation(), 1e-12));
      EXPECT_TRUE(pose.linear().isApprox(pin.getData().oMf[id].rotation(), 1e-12));
    }
  }
  // Inspect between FK knots too: interpolated poses approximate FK of the quintic.
  for (int i = 0; i <= 2000; ++i) {
    const double t = trajectory->duration * i / 2000.0;
    const auto state = at(t);
    EXPECT_TRUE(state.head(10).isApprox(initial.head(10), 1e-12));
    EXPECT_TRUE((state.tail(21).array() >= planner->lowerBound().array()).all());
    EXPECT_TRUE((state.tail(21).array() <= planner->upperBound().array()).all());
    EXPECT_LE(trajectory->velocity(t).cwiseAbs().maxCoeff(), 0.40001);
    EXPECT_LE(trajectory->acceleration(t).cwiseAbs().maxCoeff(), 0.80001);
    const auto poses = planner->endEffectorPoses(state);
    for (size_t hand = 0; hand < 2; ++hand) {
      const auto reference = trajectory->endEffector(t, hand);
      EXPECT_LT((reference.translation() - poses[hand].translation()).norm(), 5e-5);
      EXPECT_LT(Eigen::AngleAxisd(reference.linear().transpose() * poses[hand].linear()).angle(), 1e-4);
    }
  }
  vector_t invalidGoal = goal;
  invalidGoal(10) = planner->lowerBound()(10) - 0.01;
  EXPECT_EQ(planner->plan(0, initial, vector_t::Zero(21), invalidGoal, initial.head<3>(), true), nullptr);
  EXPECT_THROW(planner->solveGoal(initial.head<3>(), snapshot.taskTarget.leftEe, goal), std::logic_error);
}

TEST_F(GrwvReference, WholeBodyIkRefinesOneSharedQ21ForBothHands) {
  vector_t targetState = initial;
  targetState.tail(21) = goal;
  const auto targets = planner->endEffectorPoses(targetState);
  vector_t optimizerGoal = goal;
  optimizerGoal(10) += 0.03;
  optimizerGoal(17) -= 0.03;
  const vector_t solution = planner->solveDualArmGoal(
      initial.head<3>(), targets[0], targets[1], initial.tail(21), optimizerGoal);
  ASSERT_EQ(solution.size(), 21);
  vector_t solvedState = initial;
  solvedState.tail(21) = solution;
  const auto solved = planner->endEffectorPoses(solvedState);
  for (size_t hand = 0; hand < 2; ++hand) {
    EXPECT_LT((solved[hand].translation() - targets[hand].translation()).norm(), 1e-3);
    EXPECT_LT(std::abs(Eigen::AngleAxisd(
        solved[hand].rotation().transpose() * targets[hand].rotation()).angle()), 1e-3);
  }
  EXPECT_EQ(planner->solveDualArmGoal(
      initial.head<3>(), targets[0], targets[1], initial.tail(21), vector_t()).size(), 0);
}

TEST_F(GrwvReference, ReferenceManagerConsumesSelectedPreparationAndLatchesHold) {
  class ImmediateDualOptimizer final : public BasePlacementOptimizerInterface {
   public:
    explicit ImmediateDualOptimizer(OptimizedBasePlacement result)
        : result_(std::move(result)) {}
    bool request(const MobileManipulatorTarget& target, Completion completion,
                 std::string&) override {
      ++requestCount;
      requestedBase = target.currentBasePose;
      requestedDual = target.dualArm;
      completion(result_);
      return true;
    }
    OptimizedBasePlacement result_;
    size_t requestCount = 0;
    Eigen::Vector3d requestedBase = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    bool requestedDual = false;
  };

  vector_t targetState = initial;
  targetState.tail(21) = goal;
  const auto poses = planner->endEffectorPoses(targetState);
  vector_t target(14);
  for (size_t hand = 0; hand < 2; ++hand) {
    target.segment<3>(7 * hand) = poses[hand].translation();
    target.segment<4>(7 * hand + 3) = Eigen::Quaterniond(poses[hand].linear()).coeffs();
  }
  OptimizedBasePlacement result;
  result.success = true;
  result.basePose = initial.head<3>();
  result.armJointNames = config->modelInfo.dofNames;
  result.armGoal = goal;
  result.preparationPosture = config->readyPosture;
  result.preparationPosture(2) -= 0.05;
  result.torsoHypothesis = "fixture";
  auto optimizer = std::make_shared<ImmediateDualOptimizer>(result);
  MobileManipulatorReferenceManager manager(config);
  manager.setArmReferencePlanner(std::make_shared<ArmReferencePlanner>(
      interface->getPinocchioInterface(), config));
  manager.setBasePlacementOptimizer(optimizer);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(23)}));
  manager.preSolverRun(0.0, 1.0, initial);
  ASSERT_FALSE(manager.snapshot()->taskFailed) << manager.snapshot()->failureReason;
  EXPECT_EQ(optimizer->requestCount, 1U);
  EXPECT_TRUE(optimizer->requestedDual);
  EXPECT_TRUE(optimizer->requestedBase.isApprox(initial.head<3>(), 1e-12));
  EXPECT_TRUE(manager.snapshot()->readyPosture.isApprox(result.preparationPosture, 1e-12));
  EXPECT_EQ(manager.snapshot()->armTrajectory->endEffectorReferences.size(), 0U);

  manager.requestHold("TEST_CONTROLLED_HOLD");
  vector_t disturbed = initial;
  disturbed(3) += 0.02;
  manager.preSolverRun(0.1, 1.1, disturbed);
  ASSERT_TRUE(manager.snapshot()->taskFailed);
  EXPECT_EQ(manager.snapshot()->failureReason, "TEST_CONTROLLED_HOLD");
  EXPECT_TRUE(manager.snapshot()->baseReference.isApprox(disturbed.head<3>(), 1e-12));
  EXPECT_TRUE(manager.snapshot()->readyPosture.isApprox(disturbed.tail(21), 1e-12));
}

TEST_F(GrwvReference, ReadyArmCanWaitBeyondTimeoutDuringLongApproach) {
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

  vector_t readyState = initial;
  readyState.tail(21) = config->readyPosture;
  vector_t targetState = readyState;
  targetState(0) = 20.0;
  targetState.tail(21) = goal;
  const auto targets = planner->endEffectorPoses(targetState);
  vector_t target(14);
  for (size_t hand = 0; hand < 2; ++hand) {
    target.segment<3>(7 * hand) = targets[hand].translation();
    target.segment<4>(7 * hand + 3) =
        Eigen::Quaterniond(targets[hand].linear()).coeffs();
  }

  OptimizedBasePlacement result;
  result.success = true;
  result.basePose = targetState.head<3>();
  result.armJointNames = config->modelInfo.dofNames;
  result.armGoal = goal;
  result.preparationPosture = config->readyPosture;
  auto optimizer = std::make_shared<ImmediateDualOptimizer>(result);
  MobileManipulatorReferenceManager manager(config);
  manager.setArmReferencePlanner(std::make_shared<ArmReferencePlanner>(
      interface->getPinocchioInterface(), config));
  manager.setBasePlacementOptimizer(optimizer);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(23)}));
  manager.preSolverRun(0.0, 1.0, readyState);
  manager.preSolverRun(1.0, 2.0, readyState);
  ASSERT_EQ(manager.snapshot()->phase, Phase::APPROACH);

  readyState(0) = 5.0;
  manager.preSolverRun(config->armMotion.timeout + 1.0,
                       config->armMotion.timeout + 2.0, readyState);
  EXPECT_FALSE(manager.snapshot()->taskFailed)
      << manager.snapshot()->failureReason;
}

TEST_F(GrwvReference, ExplicitResubmissionRetriesTheSameRejectedTarget) {
  class MutableImmediateOptimizer final : public BasePlacementOptimizerInterface {
   public:
    bool request(const MobileManipulatorTarget&, Completion completion,
                 std::string&) override {
      ++requestCount;
      completion(result);
      return true;
    }
    size_t requestCount = 0;
    OptimizedBasePlacement result;
  };

  const auto targets = planner->endEffectorPoses(initial);
  vector_t target(14);
  for (size_t hand = 0; hand < 2; ++hand) {
    target.segment<3>(7 * hand) = targets[hand].translation();
    target.segment<4>(7 * hand + 3) =
        Eigen::Quaterniond(targets[hand].linear()).coeffs();
  }
  auto optimizer = std::make_shared<MutableImmediateOptimizer>();
  optimizer->result.errorReason = "NO_VALID_CANDIDATES";
  MobileManipulatorReferenceManager manager(config);
  manager.setArmReferencePlanner(std::make_shared<ArmReferencePlanner>(
      interface->getPinocchioInterface(), config));
  manager.setBasePlacementOptimizer(optimizer);
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(23)}));
  manager.preSolverRun(0.0, 1.0, initial);
  ASSERT_TRUE(manager.snapshot()->taskFailed);
  ASSERT_EQ(optimizer->requestCount, 1U);

  optimizer->result.success = true;
  optimizer->result.errorReason.clear();
  optimizer->result.basePose = initial.head<3>();
  optimizer->result.armJointNames = config->modelInfo.dofNames;
  optimizer->result.armGoal = initial.tail(21);
  optimizer->result.preparationPosture = config->readyPosture;
  manager.setTargetTrajectories(TargetTrajectories(
      {0.1}, {target}, {vector_t::Zero(23)}));
  manager.preSolverRun(0.1, 1.1, initial);

  EXPECT_EQ(optimizer->requestCount, 2U);
  EXPECT_FALSE(manager.snapshot()->taskFailed)
      << manager.snapshot()->failureReason;
}

TEST_F(GrwvReference, StagedManagerBuildsOneDualManipulationTrajectory) {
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

  auto stagedConfig = std::make_shared<RobotTaskConfig>(*config);
  stagedConfig->phaseManager.stableCycles = 1;
  stagedConfig->phaseManager.readyStableCycles = 1;
  stagedConfig->phaseManager.transitionTime = 0.0;
  vector_t targetState = initial;
  targetState.tail(21) = goal;
  const auto targets = planner->endEffectorPoses(targetState);
  vector_t target(14);
  for (size_t hand = 0; hand < 2; ++hand) {
    target.segment<3>(7 * hand) = targets[hand].translation();
    target.segment<4>(7 * hand + 3) = Eigen::Quaterniond(targets[hand].linear()).coeffs();
  }
  OptimizedBasePlacement result;
  result.success = true;
  result.basePose = initial.head<3>();
  result.armJointNames = stagedConfig->modelInfo.dofNames;
  result.armGoal = goal;
  result.preparationPosture = initial.tail(21);
  auto stagedPlanner = std::make_shared<ArmReferencePlanner>(
      interface->getPinocchioInterface(), stagedConfig);
  MobileManipulatorReferenceManager manager(stagedConfig);
  manager.setArmReferencePlanner(stagedPlanner);
  manager.setBasePlacementOptimizer(
      std::make_shared<ImmediateDualOptimizer>(result));
  manager.setTargetTrajectories(TargetTrajectories(
      {0.0}, {target}, {vector_t::Zero(23)}));

  manager.preSolverRun(0.0, 1.0, initial);
  ASSERT_EQ(manager.snapshot()->phase, Phase::PREPARE);
  ASSERT_TRUE(manager.snapshot()->armTrajectory);
  EXPECT_TRUE(manager.snapshot()->armTrajectory->endEffectorReferences.empty());
  const double prepareEnd = manager.snapshot()->armTrajectory->startTime +
                            manager.snapshot()->armTrajectory->duration;
  manager.preSolverRun(prepareEnd, prepareEnd + 1.0, initial);
  manager.preSolverRun(prepareEnd + 0.1, prepareEnd + 1.1, initial);
  ASSERT_EQ(manager.snapshot()->phase, Phase::MANIPULATE);
  ASSERT_TRUE(manager.snapshot()->armTrajectory);
  EXPECT_EQ(manager.snapshot()->armTrajectory->endEffectorReferences.size(), 2U);
  vector_t finalState = initial;
  finalState.tail(21) = manager.snapshot()->armTrajectory->goal;
  const auto finalPoses = stagedPlanner->endEffectorPoses(finalState);
  for (size_t hand = 0; hand < 2; ++hand) {
    EXPECT_LT((finalPoses[hand].translation() - targets[hand].translation()).norm(), 1e-3);
    EXPECT_LT(std::abs(Eigen::AngleAxisd(
        finalPoses[hand].rotation().transpose() * targets[hand].rotation()).angle()), 1e-3);
  }
}

TEST_F(GrwvReference, RunningAndTerminalCostsUseSharedPredictedTime) {
  snapshot.currentTime = 10.0;
  snapshot.armReferenceTime = 0.2;
  snapshot.armExecutedTime = 0.2;
  snapshot.armExecutionRatio = 0.5;
  snapshot.armReferenceLeadMax = 0.25;
  store->publish(snapshot);
  auto running = eeCost();
  std::unique_ptr<StateCost> terminal(running->clone());
  ReadyPostureCost joints(config->layout, matrix_t::Identity(21, 21), store);
  auto problem = interface->getOptimalControlProblem();
  auto& precomp = *problem.preComputationPtr;
  TargetTrajectories unused;
  for (const double query : {10.0, 10.2, 11.0}) {
    const auto state = at(snapshot.armTimeAt(query));
    precomp.request(Request::Cost + Request::SoftConstraint + Request::Approximation, query, state, vector_t::Zero(23));
    EXPECT_LT(running->getValue(query, state, unused, precomp), 1e-6);
    EXPECT_NEAR(joints.getValue(query, state, unused, precomp), 0.0, 1e-12);
    precomp.requestFinal(Request::Cost + Request::SoftConstraint + Request::Approximation, query, state);
    EXPECT_LT(terminal->getValue(query, state, unused, precomp), 1e-6);
    vector_t finalState = initial;
    finalState.tail(21) = goal;
    precomp.requestFinal(Request::Cost + Request::SoftConstraint, query, finalState);
    EXPECT_GT(terminal->getValue(query, finalState, unused, precomp), 0.1);
  }
  snapshot.armPaused = true;
  store->publish(snapshot);
  const auto state = at(snapshot.armReferenceTime);
  precomp.requestFinal(Request::Cost + Request::SoftConstraint, 20.0, state);
  EXPECT_LT(terminal->getValue(20.0, state, unused, precomp), 1e-6);

  auto swapped = std::make_shared<ArmReferenceTrajectory>(*trajectory);
  swapped->endEffectorReferences = EndEffectorReference({0.0}, {
      {config->modelInfo.eeFrame1, {snapshot.taskTarget.rightEe}},
      {config->modelInfo.eeFrame, {snapshot.taskTarget.leftEe}}});
  snapshot.armTrajectory = swapped;
  store->publish(snapshot);
  EXPECT_THROW(running->getValue(10.0, state, unused, precomp), std::logic_error);
}

TEST_F(GrwvReference, RetargetStartsAtMeasuredPositionAndVelocityForBothHands) {
  const double switchTime = trajectory->duration * 0.4;
  const vector_t state = at(switchTime);
  const vector_t velocity = trajectory->velocity(switchTime);
  vector_t nextGoal = goal;
  nextGoal(10) -= 0.2;
  nextGoal(17) -= 0.1;
  const auto next = planner->plan(switchTime, state, velocity, nextGoal, state.head<3>(), true);
  ASSERT_NE(next, nullptr);
  EXPECT_TRUE(next->position(switchTime).isApprox(state.tail(21), 1e-12));
  EXPECT_TRUE(next->velocity(switchTime).isApprox(velocity, 1e-12));
  const auto poses = planner->endEffectorPoses(state);
  for (size_t hand = 0; hand < 2; ++hand) {
    EXPECT_TRUE(next->endEffector(switchTime, hand).matrix().isApprox(poses[hand].matrix(), 1e-12));
  }
  for (int i = 0; i <= 2000; ++i) {
    const double time = switchTime + next->duration * i / 2000.0;
    EXPECT_TRUE((next->position(time).array() >= planner->lowerBound().array()).all());
    EXPECT_TRUE((next->position(time).array() <= planner->upperBound().array()).all());
    EXPECT_LE(next->velocity(time).cwiseAbs().maxCoeff(), 0.40001);
    EXPECT_LE(next->acceleration(time).cwiseAbs().maxCoeff(), 0.80001);
  }
}

TEST_F(GrwvReference, DualPoseJacobianMatchesFiniteDifferences) {
  snapshot.armReferenceTime = trajectory->duration * 0.7;
  snapshot.armPaused = true;
  store->publish(snapshot);
  const vector_t state = at(trajectory->duration * 0.3);
  auto costConstraint = constraint(store);
  auto problem = interface->getOptimalControlProblem();
  auto& precomp = *problem.preComputationPtr;
  precomp.request(Request::Constraint + Request::Approximation, 0.0, state, vector_t::Zero(23));
  const auto linear = costConstraint->getLinearApproximation(0.0, state, precomp);
  EXPECT_TRUE(linear.f.isApprox(costConstraint->getValue(0.0, state, precomp), 1e-12));
  matrix_t numerical(12, 24);
  for (int j = 0; j < 24; ++j) {
    vector_t plus = state, minus = state;
    plus(j) += 1e-6;
    minus(j) -= 1e-6;
    precomp.request(Request::Constraint, 0.0, plus, vector_t::Zero(23));
    const vector_t high = costConstraint->getValue(0.0, plus, precomp);
    precomp.request(Request::Constraint, 0.0, minus, vector_t::Zero(23));
    numerical.col(j) = (high - costConstraint->getValue(0.0, minus, precomp)) / 2e-6;
  }
  EXPECT_LT((linear.dfdx - numerical).cwiseAbs().maxCoeff(), 1e-7);
  EXPECT_LT(linear.dfdx.block(0, 17, 6, 7).norm(), 1e-12);
  EXPECT_LT(linear.dfdx.block(6, 10, 6, 7).norm(), 1e-12);
  EXPECT_GT(linear.dfdx.block(0, 3, 6, 5).norm(), 0.1);
  EXPECT_GT(linear.dfdx.block(6, 3, 6, 5).norm(), 0.1);
}

TEST_F(GrwvReference, LegacyDualTargetsStillInterpolateWithoutSnapshots) {
  vector_t startTarget(14), goalTarget(14);
  const auto startPoses = planner->endEffectorPoses(initial);
  const auto endPoses = planner->endEffectorPoses(at(trajectory->duration));
  for (int hand = 0; hand < 2; ++hand) {
    startTarget.segment<3>(7 * hand) = startPoses[hand].translation();
    startTarget.segment<4>(7 * hand + 3) = Eigen::Quaterniond(startPoses[hand].linear()).coeffs();
    goalTarget.segment<3>(7 * hand) = endPoses[hand].translation();
    goalTarget.segment<4>(7 * hand + 3) = Eigen::Quaterniond(endPoses[hand].linear()).coeffs();
  }
  referenceManager->setTargetTrajectories(TargetTrajectories({0.0, 1.0}, {startTarget, goalTarget}, {}));
  referenceManager->preSolverRun(0.0, 1.0, initial);
  auto legacy = constraint(nullptr);
  auto problem = interface->getOptimalControlProblem();
  auto& precomp = *problem.preComputationPtr;
  precomp.request(Request::Constraint, 0.5, initial, vector_t::Zero(23));
  const auto error = legacy->getValue(0.5, initial, precomp);
  for (int hand = 0; hand < 2; ++hand) {
    EXPECT_TRUE(error.segment<3>(6 * hand).isApprox(
        0.5 * (startPoses[hand].translation() - endPoses[hand].translation()), 1e-12));
  }
  precomp.requestFinal(Request::Constraint, 1.0, at(trajectory->duration));
  EXPECT_LT(legacy->getValue(1.0, at(trajectory->duration), precomp).norm(), 1e-12);
}

TEST_F(GrwvReference, FixedBaseDualArmMpcClosesTheLoop) {
  auto problem = interface->getOptimalControlProblem();
  ASSERT_TRUE(problem.stateCostPtr->erase("baseTracking"));
  ASSERT_TRUE(problem.stateCostPtr->erase("readyPosture"));
  ASSERT_TRUE(problem.stateSoftConstraintPtr->erase("endEffector"));
  ASSERT_TRUE(problem.finalSoftConstraintPtr->erase("finalEndEffector"));
  problem.stateSoftConstraintPtr->add("endEffector", eeCost());
  problem.finalSoftConstraintPtr->add("finalEndEffector", eeCost());
  problem.stateCostPtr->add("jointReference", std::make_unique<ReadyPostureCost>(
      config->layout, 5.0 * matrix_t::Identity(21, 21), store));
  // Hard velocity equalities lock base, shared torso and head in prediction.
  matrix_t fixedInput = matrix_t::Zero(9, 23);
  fixedInput.leftCols(9).setIdentity();
  problem.equalityConstraintPtr->add("fixedBaseAndSharedPosture", std::make_unique<LinearStateInputConstraint>(
      vector_t::Zero(9), matrix_t::Zero(9, 24), fixedInput));
  JointInputLimits limits = interface->getExecutionInputLimits();
  limits.lowerInput = vector_t::Constant(23, -1.0);
  limits.upperInput = vector_t::Constant(23, 1.0);
  limits.lowerInput.head(9).setZero();
  limits.upperInput.head(9).setZero();
  limits.lowerPosition = planner->lowerBound();
  limits.upperPosition = planner->upperBound();
  limits.diagnostics = std::make_shared<InputLimitDiagnostics>();
  JointVelocityCommandFilter commandFilter(limits, vector_t::Constant(21, config->armMotion.referenceAcceleration));
  auto inputBounds = [&]() {
    vector_t e(84);
    e << -limits.lowerInput.tail(21), limits.upperInput.tail(21),
        -limits.boundaryGain * limits.lowerPosition, limits.boundaryGain * limits.upperPosition;
    matrix_t C = matrix_t::Zero(84, 24), D = matrix_t::Zero(84, 23);
    D.block(0, 2, 21, 21).setIdentity();
    D.block(21, 2, 21, 21) = -matrix_t::Identity(21, 21);
    D.block(42, 2, 21, 21).setIdentity();
    D.block(63, 2, 21, 21) = -matrix_t::Identity(21, 21);
    C.block(42, 3, 21, 21) = limits.boundaryGain * matrix_t::Identity(21, 21);
    C.block(63, 3, 21, 21) = -limits.boundaryGain * matrix_t::Identity(21, 21);
    return std::make_unique<LinearStateInputConstraint>(e, C, D);
  };
  ASSERT_TRUE(problem.inequalityConstraintPtr->erase("armInputLimits"));
  ASSERT_TRUE(problem.inequalityLagrangianPtr->erase("armInputLimits"));
  problem.inequalityConstraintPtr->add("armInputLimits", inputBounds());
  problem.inequalityLagrangianPtr->add("armInputLimits", create(inputBounds(),
      augmented::SlacknessSquaredHingePenalty::create({2000.0, 0.2})));

  auto ddpSettings = interface->ddpSettings();
  ddpSettings.nThreads_ = 1;
  ddpSettings.threadPriority_ = 0;
  GaussNewtonDDP_MPC mpc(interface->mpcSettings(), ddpSettings, interface->getRollout(), problem, interface->getInitializer());
  mpc.getSolverPtr()->setReferenceManager(referenceManager);
  MPC_MRT_Interface mrt(mpc);
  mrt.initRollout(&interface->getRollout());
  mrt.addMrtObserver(std::make_shared<JointInputLimitMrtObserver>(limits));
  SystemObservation obs;
  obs.time = 0.0;
  obs.state = initial;
  obs.input = vector_t::Zero(23);
  std::vector<double> solveMs;
  double peakSpeed = 0.0, peakRaw = 0.0, peakAcceleration = 0.0, peakFixed = 0.0, peakPredictedFixed = 0.0;
  double peakLead = 0.0, convergenceTime = -1.0, stableTime = 0.0;
  size_t rateLimitedCommands = 0;
  vector_t previousInput = obs.input;
  const double finish = trajectory->duration + 4.0;
  while (obs.time < finish) {
    const double previousCursor = snapshot.armReferenceTime;
    snapshot.currentTime = obs.time;
    snapshot.armExecutedTime = trajectory->projectTime(obs.state.tail(21), snapshot.armExecutedTime,
        std::min(trajectory->duration, snapshot.armExecutedTime + 0.05));
    snapshot.armReferenceTime = std::min(trajectory->duration, std::max(previousCursor,
        std::min(obs.time, snapshot.armExecutedTime + snapshot.armReferenceLeadMax)));
    ++snapshot.generation;
    store->publish(snapshot);
    ASSERT_GE(snapshot.armReferenceTime, previousCursor);
    peakLead = std::max(peakLead, snapshot.armReferenceTime - snapshot.armExecutedTime);
    mrt.setCurrentObservation(obs);
    const auto before = std::chrono::steady_clock::now();
    mrt.advanceMpc();
    solveMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count());
    ASSERT_TRUE(mrt.updatePolicy());
    for (const auto& predicted : mrt.getPolicy().stateTrajectory_) {
      peakPredictedFixed = std::max(peakPredictedFixed, (predicted.head(10) - initial.head(10)).cwiseAbs().maxCoeff());
    }
    const auto* guard = dynamic_cast<const JointInputLimitedController*>(mrt.getPolicy().controllerPtr_.get());
    ASSERT_NE(guard, nullptr);
    peakRaw = std::max(peakRaw, guard->rawInput(obs.time, obs.state).tail(21).cwiseAbs().maxCoeff());
    for (int substep = 0; substep < 4; ++substep) {
      peakRaw = std::max(peakRaw, guard->rawInput(obs.time, obs.state).tail(21).cwiseAbs().maxCoeff());
      const vector_t proposed = mrt.getPolicy().controllerPtr_->computeInput(obs.time, obs.state);
      const auto command = commandFilter.filter(obs.state, proposed, previousInput, 0.0025);
      ASSERT_TRUE(command.has_value()) << "No command satisfies both boundary and acceleration limits.";
      if (!command->isApprox(proposed, 1e-10)) ++rateLimitedCommands;
      // Fixed-base fixture: qdot=u, held base inputs are exactly zero. Integrate
      // the actually applied, zero-order-held command on the 400 Hz actuator grid.
      obs.input = *command;
      ASSERT_LE(obs.input.head(9).cwiseAbs().maxCoeff(), 1e-12);
      obs.state.tail(21) += 0.0025 * obs.input.tail(21);
      obs.time += 0.0025;
      ASSERT_TRUE(obs.state.allFinite());
      ASSERT_TRUE(obs.input.allFinite());
      ASSERT_TRUE((obs.state.tail(21).array() >= limits.lowerPosition.array() - 1e-8).all());
      ASSERT_TRUE((obs.state.tail(21).array() <= limits.upperPosition.array() + 1e-8).all());
      peakSpeed = std::max(peakSpeed, obs.input.tail(21).cwiseAbs().maxCoeff());
      peakAcceleration = std::max(peakAcceleration, (obs.input - previousInput).cwiseAbs().maxCoeff() / 0.0025);
      previousInput = obs.input;
      peakFixed = std::max(peakFixed, (obs.state.head(10) - initial.head(10)).cwiseAbs().maxCoeff());
    }
    const auto poses = planner->endEffectorPoses(obs.state);
    bool converged = true;
    for (size_t hand = 0; hand < 2; ++hand) {
      const auto& target = snapshot.taskTarget.endEffectorTarget(hand);
      converged = converged && (poses[hand].translation() - target.translation()).norm() < 0.005 &&
          Eigen::AngleAxisd(poses[hand].linear().transpose() * target.linear()).angle() < 0.01;
    }
    stableTime = converged ? stableTime + 0.01 : 0.0;
    if (stableTime >= 0.5 && convergenceTime < 0.0) convergenceTime = obs.time - 0.5;
  }
  const auto finalPoses = planner->endEffectorPoses(obs.state);
  for (size_t hand = 0; hand < 2; ++hand) {
    const auto& target = snapshot.taskTarget.endEffectorTarget(hand);
    const double positionError = (finalPoses[hand].translation() - target.translation()).norm();
    const double rotationError = Eigen::AngleAxisd(finalPoses[hand].linear().transpose() * target.linear()).angle();
    std::cout << "[GrwvDualReference] hand=" << hand << " position_error=" << positionError
              << " orientation_error=" << rotationError << '\n';
    EXPECT_LT(positionError, 0.005);
    EXPECT_LT(rotationError, 0.01);
  }
  std::sort(solveMs.begin(), solveMs.end());
  std::cout << "[GrwvDualReference] duration=" << trajectory->duration << " convergence=" << convergenceTime
            << " peak_speed=" << peakSpeed << " peak_raw_speed=" << peakRaw
            << " peak_acceleration=" << peakAcceleration << " fixed_drift=" << peakFixed
            << " predicted_fixed_drift=" << peakPredictedFixed << " peak_lead=" << peakLead
            << " limited=" << limits.diagnostics->limitedEvaluations.load()
            << " rate_limited_commands=" << rateLimitedCommands
            << " solver_mean_ms=" << std::accumulate(solveMs.begin(), solveMs.end(), 0.0) / solveMs.size()
            << " solver_p95_ms=" << solveMs[static_cast<size_t>(0.95 * (solveMs.size() - 1))]
            << " solver_max_ms=" << solveMs.back() << '\n';
  EXPECT_GT(convergenceTime, 0.0);
  EXPECT_GT(stableTime, 1.0);
  EXPECT_LE(peakSpeed, 1.000001);
  EXPECT_LE(peakRaw, 1.0);
  EXPECT_LE(peakAcceleration, config->armMotion.referenceAcceleration + 1e-8);
  EXPECT_LT(peakFixed, 1e-10);
  EXPECT_LT(peakPredictedFixed, 1e-8);
  EXPECT_LE(peakLead, snapshot.armReferenceLeadMax + 1e-9);
  EXPECT_EQ(limits.diagnostics->rejectedEvaluations.load(), 0);
  EXPECT_LT((obs.state.tail(21) - goal).cwiseAbs().maxCoeff(), 0.01);
}

TEST_F(GrwvReference, CommandAccelerationGuardRejectsIncompatibleBoundaryMotion) {
  auto limits = interface->getExecutionInputLimits();
  limits.lowerInput = vector_t::Constant(23, -1.0);
  limits.upperInput = vector_t::Constant(23, 1.0);
  limits.lowerPosition = planner->lowerBound();
  limits.upperPosition = planner->upperBound();
  JointVelocityCommandFilter filter(limits, vector_t::Constant(21, 0.8));
  vector_t requested = vector_t::Constant(23, 0.5);
  const auto command = filter.filter(initial, requested, vector_t::Zero(23), 0.0025);
  ASSERT_TRUE(command.has_value());
  EXPECT_LE(command->tail(21).cwiseAbs().maxCoeff(), 0.002 + 1e-12);
  EXPECT_TRUE(command->head(2).isApprox(requested.head(2), 1e-12));
  vector_t boundaryState = initial;
  boundaryState(13) = limits.upperPosition(10);
  vector_t previous = vector_t::Zero(23);
  previous(12) = 0.5;
  EXPECT_FALSE(filter.filter(boundaryState, requested, previous, 0.0025).has_value());
  boundaryState(13) -= 0.05;
  const auto longPeriodCommand = filter.filter(boundaryState, requested, vector_t::Zero(23), 0.5);
  ASSERT_TRUE(longPeriodCommand.has_value());
  EXPECT_LE(boundaryState(13) + 0.5 * (*longPeriodCommand)(12), limits.upperPosition(10) + 1e-12);
  EXPECT_FALSE(filter.filter(initial, requested, previous, 0.0).has_value());
  requested(2) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(filter.filter(initial, requested, previous, 0.0025).has_value());
}

TEST_F(GrwvReference, CommandAccelerationGuardLimitsBaseAndArmAtTheCommandPeriod) {
  auto limits = interface->getExecutionInputLimits();
  limits.lowerInput = vector_t::Constant(23, -1.0);
  limits.upperInput = vector_t::Constant(23, 1.0);
  limits.lowerPosition = planner->lowerBound();
  limits.upperPosition = planner->upperBound();
  vector_t baseAccelerationLimits(2);
  baseAccelerationLimits << 0.5, 1.0;
  JointVelocityCommandFilter filter(
      limits, vector_t::Constant(21, 0.8), baseAccelerationLimits);
  const vector_t requested = vector_t::Constant(23, 0.5);
  vector_t previous = vector_t::Zero(23);
  constexpr scalar_t period = 0.0025;
  for (size_t cycle = 0; cycle < 10; ++cycle) {
    const auto command = filter.filter(initial, requested, previous, period);
    ASSERT_TRUE(command.has_value());
    EXPECT_LE(std::abs((*command)(0) - previous(0)), 0.5 * period + 1e-12);
    EXPECT_LE(std::abs((*command)(1) - previous(1)), 1.0 * period + 1e-12);
    EXPECT_LE((command->tail(21) - previous.tail(21)).cwiseAbs().maxCoeff(),
              0.8 * period + 1e-12);
    if (cycle == 0) {
      EXPECT_NEAR((*command)(0), 0.00125, 1e-12);
      EXPECT_NEAR((*command)(1), 0.0025, 1e-12);
      EXPECT_NEAR(command->tail(21).maxCoeff(), 0.002, 1e-12);
    }
    previous = *command;
  }
  for (const scalar_t commandPeriod : {0.0025, 0.01}) {
    previous.setZero();
    for (const scalar_t direction : {1.0, 0.0, -1.0, 1.0}) {
      vector_t desired = vector_t::Zero(23);
      desired.head<2>() << 0.5 * direction, direction;
      for (size_t cycle = 0; cycle < 800; ++cycle) {
        const auto command = filter.filter(initial, desired, previous, commandPeriod);
        ASSERT_TRUE(command);
        EXPECT_LE(std::abs((*command)(0) - previous(0)), 0.5 * commandPeriod + 1e-12);
        EXPECT_LE(std::abs((*command)(1) - previous(1)), commandPeriod + 1e-12);
        EXPECT_TRUE((command->array() >= limits.lowerInput.array()).all());
        EXPECT_TRUE((command->array() <= limits.upperInput.array()).all());
        previous = *command;
      }
      EXPECT_NEAR(previous(0), desired(0), 1e-12);
      EXPECT_NEAR(previous(1), desired(1), 1e-12);
    }
  }
}

TEST_F(GrwvReference, CommandAccelerationGuardRejectsInvalidBaseLimitsAndCommands) {
  const auto limits = interface->getExecutionInputLimits();
  const vector_t armLimits = vector_t::Constant(21, 0.8);
  EXPECT_THROW(JointVelocityCommandFilter(limits, armLimits, vector_t::Ones(1)), std::invalid_argument);
  EXPECT_THROW(JointVelocityCommandFilter(limits, armLimits, vector_t::Zero(2)), std::invalid_argument);
  EXPECT_THROW(JointVelocityCommandFilter(limits, armLimits, -vector_t::Ones(2)), std::invalid_argument);
  EXPECT_THROW(JointVelocityCommandFilter(limits, armLimits,
      vector_t::Constant(2, std::numeric_limits<scalar_t>::infinity())), std::invalid_argument);
  JointVelocityCommandFilter filter(limits, armLimits, vector_t::Ones(2));
  vector_t previous = vector_t::Zero(23);
  previous(0) = limits.upperInput(0) + 1.0;
  EXPECT_FALSE(filter.filter(initial, vector_t::Zero(23), previous, 0.0025));
  previous.setZero();
  vector_t proposed = vector_t::Zero(23);
  proposed(1) = std::numeric_limits<scalar_t>::quiet_NaN();
  EXPECT_FALSE(filter.filter(initial, proposed, previous, 0.0025));
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
