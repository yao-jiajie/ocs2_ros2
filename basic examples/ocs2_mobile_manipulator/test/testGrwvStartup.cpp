#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>

#include <gtest/gtest.h>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mpc/MPC_MRT_Interface.h>
#include <ocs2_robotic_assets/package_path.h>

#include "ocs2_mobile_manipulator/JointVelocityCommandFilter.h"
#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/dynamics/PlanarBaseIntegration.h"
#include "ocs2_mobile_manipulator/package_path.h"
#include "ocs2_mobile_manipulator/reference/DualArmPlacementPlanner.h"
#include "ocs2_mobile_manipulator/reference/BaseReferenceGenerator.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"
#include "ocs2_mobile_manipulator/reference/SimulationTarget.h"

namespace ocs2::mobile_manipulator {
namespace {

TEST(PlanarBaseIntegration, PreservesContinuousYawAcrossBothPiBoundaries) {
  constexpr double period = 0.0025;
  for (const double direction : {-1.0, 1.0}) {
    const Eigen::Vector3d pose(2.0, -0.4, direction * (M_PI - 0.001));
    const Eigen::Vector2d input(0.5, direction);
    const auto next = integratePlanarBasePose(pose, input, period);
    EXPECT_NEAR(next.z() - pose.z(), period * direction, 1e-12);
    EXPECT_GT(std::abs(next.z()), M_PI);
    EXPECT_NEAR(next.x(), pose.x() + input(0) / input(1) *
        (std::sin(next.z()) - std::sin(pose.z())), 1e-12);
    EXPECT_NEAR(next.y(), pose.y() - input(0) / input(1) *
        (std::cos(next.z()) - std::cos(pose.z())), 1e-12);
  }
}

TEST(PlanarBaseIntegration, HandlesStraightMotionSmallTurnsAndStops) {
  const Eigen::Vector3d pose(2.0, -0.4, 0.7);
  constexpr double period = 0.0025;
  for (const double angularVelocity : {0.0, -1e-10, 1e-10}) {
    const auto next = integratePlanarBasePose(pose, Eigen::Vector2d(-0.5, angularVelocity), period);
    EXPECT_NEAR(next.x(), pose.x() - 0.5 * period * std::cos(pose.z()), 1e-12);
    EXPECT_NEAR(next.y(), pose.y() - 0.5 * period * std::sin(pose.z()), 1e-12);
    EXPECT_NEAR(next.z(), pose.z() + period * angularVelocity, 1e-12);
  }
  EXPECT_TRUE(integratePlanarBasePose(pose, Eigen::Vector2d::Zero(), period).isApprox(pose, 1e-12));
}

class StartupPlacementOptimizer final : public BasePlacementOptimizerInterface {
 public:
  explicit StartupPlacementOptimizer(DualArmPlacementPlanner planner) : planner_(std::move(planner)) {}

  bool request(const MobileManipulatorTarget& target, Completion completion, std::string&) override {
    DualArmPlacementRequest request;
    request.currentBase = target.currentBasePose;
    request.jointNames = target.armJointNames;
    request.jointPositions = target.armSeed;
    request.targets = {target.leftEe, target.rightEe};
    result = planner_.search(request);
    OptimizedBasePlacement output;
    output.success = result.success();
    output.basePose = result.basePose;
    output.armJointNames = result.jointNames;
    output.armGoal = result.jointGoal;
    output.preparationPosture = result.preparationPosture;
    output.torsoHypothesis = result.torsoHypothesis;
    output.quality = result.quality;
    output.estimatedMotionTime = result.motionTime;
    output.errorReason = result.reason;
    completion(std::move(output));
    return true;
  }

  DualArmPlacementResult result;

 private:
  DualArmPlacementPlanner planner_;
};

class GrwvStartup : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    interface = std::make_unique<MobileManipulatorInterface>(getPath() + "/config/grwv1_0_0/task.info",
        "/tmp/ocs2_grwv_startup_test", ocs2::robotic_assets::getPath() +
        "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf");
  }

  static void TearDownTestSuite() { interface.reset(); }

  void runClosedLoop(bool rearTask, const Eigen::Vector3d& initialBase = Eigen::Vector3d::Zero());

  inline static std::unique_ptr<MobileManipulatorInterface> interface;
};

TEST_F(GrwvStartup, UnmodifiedInitialStateSupportsTheFirstLimitedCommand) {
  const auto& limits = interface->getExecutionInputLimits();
  const auto& settings = interface->getRobotTaskConfig();
  EXPECT_DOUBLE_EQ(settings.baseMotion.linearAcceleration, 0.5);
  EXPECT_DOUBLE_EQ(settings.baseMotion.angularAcceleration, 1.0);
  EXPECT_DOUBLE_EQ(settings.basePlacement.approachYawReleaseBand, 0.10);
  const auto& initial = interface->getInitialState();
  const vector_t joints = settings.layout.getArmState(initial);
  EXPECT_TRUE((joints.array() > limits.lowerPosition.array()).all());
  EXPECT_TRUE((joints.array() < limits.upperPosition.array()).all());
  JointVelocityCommandFilter filter(limits, vector_t::Constant(21, settings.armMotion.referenceAcceleration));
  const vector_t zero = vector_t::Zero(23);
  const double period = 1.0 / interface->mpcSettings().mrtDesiredFrequency_;
  ASSERT_TRUE(filter.filter(initial, zero, zero, period));
  ASSERT_TRUE(filter.filter(initial, vector_t::Ones(23), zero, period));
  vector_t oldInitial = initial;
  oldInitial(3) = 0.0;
  oldInitial(5) = 0.0;
  EXPECT_FALSE(filter.filter(oldInitial, zero, zero, period));
}

TEST_F(GrwvStartup, BaseMotionSettingsValidateLimitsAndPreserveNarrowYawTolerance) {
  const std::string path = "/tmp/ocs2_grwv_startup_test/base_motion_settings.info";
  const auto load = [&](const std::string& text) {
    std::ofstream file(path);
    file << text;
    file.close();
    return loadRobotTaskConfig(path, interface->getManipulatorModelInfo());
  };
  const auto defaults = load("");
  EXPECT_DOUBLE_EQ(defaults->baseMotion.linearAcceleration, 0.5);
  EXPECT_DOUBLE_EQ(defaults->baseMotion.angularAcceleration, 1.0);
  EXPECT_DOUBLE_EQ(defaults->basePlacement.approachYawReleaseBand, 0.1);
  const auto narrow = load("basePlacement\n{\n approachYawTolerance 0.05\n}\n");
  EXPECT_DOUBLE_EQ(narrow->basePlacement.approachYawReleaseBand, 0.05);
  const auto custom = load("baseMotion\n{\n linearAcceleration 0.3\n angularAcceleration 0.6\n}\n"
                           "basePlacement\n{\n approachYawReleaseBand 0.02\n}\n");
  EXPECT_DOUBLE_EQ(custom->baseMotion.linearAcceleration, 0.3);
  EXPECT_DOUBLE_EQ(custom->baseMotion.angularAcceleration, 0.6);
  EXPECT_DOUBLE_EQ(custom->basePlacement.approachYawReleaseBand, 0.02);
  for (const std::string& invalid : {
      "baseMotion\n{\n linearAcceleration 0\n}\n",
      "baseMotion\n{\n angularAcceleration -1\n}\n",
      "basePlacement\n{\n approachYawReleaseBand 0\n}\n",
      "basePlacement\n{\n approachYawReleaseBand 0.2\n}\n"}) {
    SCOPED_TRACE(invalid);
    EXPECT_THROW(load(invalid), std::invalid_argument);
  }
  std::filesystem::remove(path);
}

TEST_F(GrwvStartup, PreparationPosturesKeepBothHandsNearTheWaist) {
  const auto& config = interface->getRobotTaskConfig();
  const auto settings = loadDualArmPlacementSettings(getPath() + "/config/grwv1_0_0/placement.info", config.modelInfo);
  ASSERT_TRUE(config.readyPosture.isApprox(settings.preparationPosture, 1e-12));
  const auto& limits = interface->getExecutionInputLimits();
  auto pinocchio = interface->getPinocchioInterface();
  MobileManipulatorPinocchioMapping mapping(config.modelInfo);
  const auto& model = pinocchio.getModel();
  const auto waistFrame = model.getFrameId("waist_pitch_link");
  ASSERT_LT(waistFrame, model.nframes);
  ASSERT_FALSE(settings.torsoHypotheses.empty());
  for (const auto& hypothesis : settings.torsoHypotheses) {
    SCOPED_TRACE(hypothesis.name);
    vector_t state = interface->getInitialState();
    state.tail(21) = config.readyPosture;
    state.segment(3, 5) = hypothesis.position;
    EXPECT_TRUE((state.tail(21).array() > limits.lowerPosition.array()).all());
    EXPECT_TRUE((state.tail(21).array() < limits.upperPosition.array()).all());
    pinocchio::forwardKinematics(model, pinocchio.getData(), mapping.getPinocchioJointPosition(state));
    pinocchio::updateFramePlacements(model, pinocchio.getData());
    const auto& waist = pinocchio.getData().oMf[waistFrame];
    for (const auto& frame : {config.modelInfo.eeFrame, config.modelInfo.eeFrame1}) {
      SCOPED_TRACE(frame);
      const auto frameId = model.getFrameId(frame);
      ASSERT_LT(frameId, model.nframes);
      const Eigen::Vector3d relative = (waist.inverse() * pinocchio.getData().oMf[frameId]).translation();
      EXPECT_GT(relative.x(), 0.05);
      EXPECT_LT(relative.x(), 0.25);
      EXPECT_GT(std::abs(relative.y()), 0.20);
      EXPECT_LT(std::abs(relative.y()), 0.30);
      EXPECT_LT(std::abs(relative.z()), 0.05);
      EXPECT_GT(frame == config.modelInfo.eeFrame ? relative.y() : -relative.y(), 0.0);
    }
  }
}

TEST_F(GrwvStartup, ConfiguredTargetsMatchFullRobotFkAndPlacementSearch) {
  const auto config = std::make_shared<RobotTaskConfig>(interface->getRobotTaskConfig());
  ArmReferencePlanner fk(interface->getPinocchioInterface(), config);
  const auto targets = loadDualArmSimulationTargets(getPath() + "/config/grwv1_0_0/task.info");
  ASSERT_TRUE(targets);
  vector_t witness = interface->getInitialState();
  witness.head<3>() << 0.8, 0.0, 0.0;
  witness.tail(21) << -0.3, 0.5, -0.2, 0.0, 0.0, 0.0, 0.0,
      -0.4, 0.5, 0.0, -1.0, 0.0, 0.0, 0.0,
      -0.4, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0;
  const auto poses = fk.endEffectorPoses(witness);
  DualArmPlacementRequest request;
  request.currentBase = interface->getInitialState().head<3>();
  request.jointNames = config->modelInfo.dofNames;
  request.jointPositions = config->layout.getArmState(interface->getInitialState());
  for (size_t hand = 0; hand < 2; ++hand) {
    EXPECT_LT((poses[hand].translation() - targets->at(hand).position).norm(), 1e-12);
    EXPECT_LT(Eigen::AngleAxisd(poses[hand].linear().transpose() *
        targets->at(hand).orientation.toRotationMatrix()).angle(), 1e-12);
    request.targets[hand] = Eigen::Isometry3d::Identity();
    request.targets[hand].translation() = targets->at(hand).position;
    request.targets[hand].linear() = targets->at(hand).orientation.toRotationMatrix();
  }
  DualArmPlacementPlanner placement(interface->getPinocchioInterface(), config,
      loadDualArmPlacementSettings(getPath() + "/config/grwv1_0_0/placement.info", config->modelInfo));
  const auto result = placement.search(request);
  ASSERT_TRUE(result.success()) << result.reason;
  EXPECT_TRUE(placement.targetsInFront(result.basePose, result.jointGoal, request.targets));
  const vector_t refined = fk.solveDualArmGoal(result.basePose, request.targets[0], request.targets[1],
                                              result.preparationPosture, result.jointGoal);
  ASSERT_EQ(refined.size(), 21);
  EXPECT_NE(fk.plan(0.0, interface->getInitialState(), vector_t::Zero(21), result.preparationPosture,
                   request.currentBase, false), nullptr);
}

TEST_F(GrwvStartup, RearPlacementUsesForwardApproachHeading) {
  auto settings = interface->getRobotTaskConfig().basePlacement;
  settings.optimizerOverride = std::make_shared<BasePlacementOverrideStore>();
  settings.optimizerOverride->set(Eigen::Vector3d(-1.0, 0.0, M_PI));
  MobileManipulatorTarget target;
  target.dualArm = true;
  const auto reference = BaseReferenceGenerator(settings).generate(target, Eigen::Vector3d::Zero());
  EXPECT_NEAR(std::cos(reference.approach_yaw), -1.0, 1e-12);
  EXPECT_NEAR(std::sin(reference.approach_yaw), 0.0, 1e-12);
}

TEST_F(GrwvStartup, ShippedConfigurationCompletesAllThreePhases) {
  runClosedLoop(false);
}

TEST_F(GrwvStartup, RearTaskTurnsAndCompletesAllThreePhases) {
  runClosedLoop(true);
}

TEST_F(GrwvStartup, RearTaskFromANonzeroBasePoseCompletesAllThreePhases) {
  runClosedLoop(true, Eigen::Vector3d(2.0, -0.4, -0.7));
}

void GrwvStartup::runClosedLoop(bool rearTask, const Eigen::Vector3d& initialBase) {
  interface = std::make_unique<MobileManipulatorInterface>(getPath() + "/config/grwv1_0_0/task.info",
      "/tmp/ocs2_grwv_startup_test", ocs2::robotic_assets::getPath() +
      "/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf");
  const auto config = std::make_shared<RobotTaskConfig>(interface->getRobotTaskConfig());
  auto targets = loadDualArmSimulationTargets(getPath() + "/config/grwv1_0_0/task.info");
  ASSERT_TRUE(targets);
  const Eigen::Quaterniond rotation(Eigen::AngleAxisd(initialBase.z() + (rearTask ? M_PI : 0.0),
                                                     Eigen::Vector3d::UnitZ()));
  const Eigen::Vector3d origin(initialBase.x(), initialBase.y(), 0.0);
  for (auto& hand : *targets) {
    hand.position = origin + rotation * hand.position;
    hand.orientation = rotation * hand.orientation;
  }
  vector_t target(14);
  for (size_t hand = 0; hand < 2; ++hand) {
    target.segment<3>(7 * hand) = targets->at(hand).position;
    target.segment<4>(7 * hand + 3) = targets->at(hand).orientation.coeffs();
  }
  auto manager = std::dynamic_pointer_cast<MobileManipulatorReferenceManager>(interface->getReferenceManagerPtr());
  ASSERT_NE(manager, nullptr);
  auto optimizer = std::make_shared<StartupPlacementOptimizer>(DualArmPlacementPlanner(
      interface->getPinocchioInterface(), config,
      loadDualArmPlacementSettings(getPath() + "/config/grwv1_0_0/placement.info", config->modelInfo)));
  manager->setBasePlacementOptimizer(optimizer);
  manager->setTargetTrajectories(TargetTrajectories({0.0}, {target}, {vector_t::Zero(23)}));
  auto ddp = interface->ddpSettings();
  ddp.nThreads_ = 1;
  ddp.threadPriority_ = 0;
  GaussNewtonDDP_MPC mpc(interface->mpcSettings(), ddp, interface->getRollout(),
                       interface->getOptimalControlProblem(), interface->getInitializer());
  mpc.getSolverPtr()->setReferenceManager(manager);
  MPC_MRT_Interface mrt(mpc);
  mrt.initRollout(&interface->getRollout());
  const auto& limits = interface->getExecutionInputLimits();
  mrt.addMrtObserver(std::make_shared<JointInputLimitMrtObserver>(limits));
  vector_t baseAccelerationLimits(2);
  baseAccelerationLimits << config->baseMotion.linearAcceleration,
      config->baseMotion.angularAcceleration;
  JointVelocityCommandFilter filter(
      limits, vector_t::Constant(21, config->armMotion.referenceAcceleration),
      baseAccelerationLimits);
  ArmReferencePlanner fk(interface->getPinocchioInterface(), config);
  SystemObservation observation;
  observation.state = interface->getInitialState();
  observation.state.head<3>() = initialBase;
  observation.input = vector_t::Zero(23);
  observation.time = 0.0;
  const double period = 1.0 / interface->mpcSettings().mrtDesiredFrequency_;
  const size_t substeps = static_cast<size_t>(std::lround(interface->mpcSettings().mrtDesiredFrequency_ /
                                                        interface->mpcSettings().mpcDesiredFrequency_));
  std::array<bool, 3> visited{};
  std::array<double, 2> positionError{}, orientationError{};
  std::vector<double> solveMs;
  double stableTime = 0.0;
  double peakVelocity = 0.0;
  double peakAcceleration = 0.0;
  double peakLinearAcceleration = 0.0;
  double peakAngularAcceleration = 0.0;
  double peakYawExcursion = 0.0;
  double peakYawOvershoot = 0.0;
  double peakAlongTrackOvershoot = 0.0;
  double minimumLinearVelocity = 0.0;
  double turnTranslation = 0.0;
  size_t linearVelocitySignChanges = 0;
  size_t angularVelocitySignChanges = 0;
  int previousLinearVelocitySign = 0;
  int previousAngularVelocitySign = 0;
  Eigen::Vector2d baseTravelDirection = Eigen::Vector2d::Zero();
  double baseTravelDistance = 0.0;
  double targetYawTravel = 0.0;
  double targetYawDirection = 1.0;
  bool baseMetricsInitialized = false;
  const auto updateSignChanges = [](double value, int& previousSign, size_t& signChanges) {
    constexpr double significantVelocity = 0.02;
    const int sign = value > significantVelocity ? 1 : value < -significantVelocity ? -1 : 0;
    if (sign != 0) {
      signChanges += previousSign != 0 && sign != previousSign;
      previousSign = sign;
    }
  };
  bool initialAlignmentReached = !rearTask;
  while (observation.time < 40.0 && stableTime < 0.5) {
    mrt.setCurrentObservation(observation);
    const auto before = std::chrono::steady_clock::now();
    mrt.advanceMpc();
    solveMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count());
    ASSERT_TRUE(mrt.updatePolicy());
    const auto snapshot = manager->snapshot();
    ASSERT_FALSE(snapshot->taskFailed) << snapshot->failureReason << " at " << observation.time;
    ASSERT_TRUE(optimizer->result.success()) << optimizer->result.reason;
    if (!baseMetricsInitialized) {
      const Eigen::Vector2d baseTravel = optimizer->result.basePose.head<2>() - initialBase.head<2>();
      baseTravelDistance = baseTravel.norm();
      ASSERT_GT(baseTravelDistance, 0.0);
      baseTravelDirection = baseTravel / baseTravelDistance;
      const double targetYawDelta = optimizer->result.basePose.z() - initialBase.z();
      targetYawTravel = std::abs(targetYawDelta);
      targetYawDirection = std::copysign(1.0, targetYawDelta);
      baseMetricsInitialized = true;
    }
    visited.at(static_cast<size_t>(snapshot->phase)) = true;
    if (snapshot->phase == Phase::MANIPULATE) {
      EXPECT_LE(snapshot->armReferenceTime - snapshot->armExecutedTime,
                config->armMotion.referenceLeadMax + 1e-9);
    }
    for (size_t substep = 0; substep < substeps; ++substep) {
      SystemObservation next;
      next.time = observation.time + period;
      mrt.rolloutPolicy(observation.time, observation.state, period, next.state, next.input, next.mode);
      const auto filtered = filter.filter(observation.state, next.input, observation.input, period);
      ASSERT_TRUE(filtered) << "Infeasible executed command at " << observation.time;
      next.input = *filtered;
      next.state.head<3>() = integratePlanarBasePose(observation.state.head<3>(), next.input.head<2>(), period);
      EXPECT_NEAR(next.state(2) - observation.state(2), period * next.input(1), 1e-12);
      next.state.tail(21) = observation.state.tail(21) + period * next.input.tail(21);
      peakVelocity = std::max(peakVelocity, next.input.tail(21).cwiseAbs().maxCoeff());
      peakAcceleration = std::max(peakAcceleration,
          ((next.input - observation.input).tail(21) / period).cwiseAbs().maxCoeff());
      peakLinearAcceleration = std::max(
          peakLinearAcceleration, std::abs(next.input(0) - observation.input(0)) / period);
      peakAngularAcceleration = std::max(
          peakAngularAcceleration, std::abs(next.input(1) - observation.input(1)) / period);
      minimumLinearVelocity = std::min(minimumLinearVelocity, next.input(0));
      updateSignChanges(next.input(0), previousLinearVelocitySign, linearVelocitySignChanges);
      updateSignChanges(next.input(1), previousAngularVelocitySign, angularVelocitySignChanges);
      ASSERT_TRUE((next.state.tail(21).array() >= limits.lowerPosition.array() - 1e-9).all());
      ASSERT_TRUE((next.state.tail(21).array() <= limits.upperPosition.array() + 1e-9).all());
      ASSERT_TRUE((next.input.array() >= limits.lowerInput.array() - 1e-9).all());
      ASSERT_TRUE((next.input.array() <= limits.upperInput.array() + 1e-9).all());
      observation = std::move(next);
      const double yawDelta = observation.state(2) - initialBase.z();
      peakYawExcursion = std::max(peakYawExcursion, std::abs(std::atan2(std::sin(yawDelta), std::cos(yawDelta))));
      const double yawProgress = targetYawDirection * yawDelta;
      peakYawOvershoot = std::max(peakYawOvershoot, std::max(0.0, yawProgress - targetYawTravel));
      const double alongTrackProgress =
          (observation.state.head<2>() - initialBase.head<2>()).dot(baseTravelDirection);
      peakAlongTrackOvershoot =
          std::max(peakAlongTrackOvershoot, std::max(0.0, alongTrackProgress - baseTravelDistance));
      if (!initialAlignmentReached) {
        turnTranslation = std::max(turnTranslation, (observation.state.head<2>() - initialBase.head<2>()).norm());
        const double yawError = observation.state(2) - snapshot->baseReference.z();
        initialAlignmentReached = std::abs(std::atan2(std::sin(yawError), std::cos(yawError))) <=
            config->basePlacement.approachYawTolerance;
      }
    }
    const auto poses = fk.endEffectorPoses(observation.state);
    bool converged = snapshot->phase == Phase::MANIPULATE && snapshot->armTrajectory &&
        observation.time >= snapshot->armTrajectory->startTime + snapshot->armTrajectory->duration + 1.0 &&
        observation.input.tail(21).cwiseAbs().maxCoeff() < 0.01 &&
        (observation.state.head<2>() - optimizer->result.basePose.head<2>()).norm() < 0.01;
    for (size_t hand = 0; hand < 2; ++hand) {
      positionError[hand] = (poses[hand].translation() - targets->at(hand).position).norm();
      orientationError[hand] = Eigen::AngleAxisd(poses[hand].linear().transpose() *
          targets->at(hand).orientation.toRotationMatrix()).angle();
      converged = converged && positionError[hand] < 0.01 && orientationError[hand] < 0.02;
    }
    stableTime = converged ? stableTime + substeps * period : 0.0;
  }
  std::sort(solveMs.begin(), solveMs.end());
  const auto finalSnapshot = manager->snapshot();
  const double referenceEndGap = finalSnapshot->armTrajectory ? finalSnapshot->armTrajectory->startTime +
      finalSnapshot->armTrajectory->duration - finalSnapshot->armReferenceTime : -1.0;
  std::cout << "[GrwvStartup] rear=" << rearTask << " time=" << observation.time << " stable=" << stableTime
            << " phases=" << visited[0] << visited[1] << visited[2]
            << " selected_base=[" << optimizer->result.basePose.transpose() << ']'
            << " actual_base=[" << observation.state.head<3>().transpose() << ']'
            << " peak_yaw_excursion=" << peakYawExcursion
            << " peak_yaw_overshoot=" << peakYawOvershoot
            << " peak_along_track_overshoot=" << peakAlongTrackOvershoot
            << " minimum_linear_velocity=" << minimumLinearVelocity
            << " linear_velocity_sign_changes=" << linearVelocitySignChanges
            << " angular_velocity_sign_changes=" << angularVelocitySignChanges
            << " initial_turn_translation=" << turnTranslation
            << " position_error=" << positionError[0] << ',' << positionError[1]
            << " orientation_error=" << orientationError[0] << ',' << orientationError[1]
            << " peak_velocity=" << peakVelocity << " peak_acceleration=" << peakAcceleration
            << " peak_linear_acceleration=" << peakLinearAcceleration
            << " peak_angular_acceleration=" << peakAngularAcceleration
            << " reference_end_gap=" << referenceEndGap
            << " solver_mean_ms=" << std::accumulate(solveMs.begin(), solveMs.end(), 0.0) / solveMs.size()
            << " solver_p95_ms=" << solveMs.at(static_cast<size_t>(0.95 * (solveMs.size() - 1)))
            << " solver_max_ms=" << solveMs.back() << '\n';
  EXPECT_TRUE(optimizer->result.success()) << optimizer->result.reason;
  EXPECT_TRUE(std::all_of(visited.begin(), visited.end(), [](bool phase) { return phase; }));
  EXPECT_GE(stableTime, 0.5);
  EXPECT_GT((observation.state.head<2>() - initialBase.head<2>()).norm(), 0.2);
  EXPECT_GT((observation.state.tail(21) - interface->getInitialState().tail(21)).norm(), 0.2);
  EXPECT_LE(peakAcceleration, config->armMotion.referenceAcceleration + 1e-8);
  EXPECT_LE(peakLinearAcceleration, config->baseMotion.linearAcceleration + 1e-8);
  EXPECT_LE(peakAngularAcceleration, config->baseMotion.angularAcceleration + 1e-8);
  EXPECT_LT(peakAlongTrackOvershoot, 0.01);
  EXPECT_GE(minimumLinearVelocity, -0.02);
  EXPECT_EQ(linearVelocitySignChanges, 0U);
  if (rearTask) {
    const Eigen::Vector2d center = 0.5 * (targets->at(0).position.head<2>() + targets->at(1).position.head<2>());
    EXPECT_GT((optimizer->result.basePose.head<2>() - center).dot(
        initialBase.head<2>() - center), 0.0);
    EXPECT_GT(peakYawExcursion, M_PI / 2);
    EXPECT_LT(peakYawOvershoot, 0.05);
    EXPECT_LE(angularVelocitySignChanges, 1U);
    EXPECT_LT(turnTranslation, 0.01);
    EXPECT_LT(std::cos(observation.state(2) - initialBase.z()), -0.9);
    const double yawError = observation.state(2) - optimizer->result.basePose.z();
    EXPECT_LT(std::abs(std::atan2(std::sin(yawError), std::cos(yawError))), 0.05);
  }
}

}
}
