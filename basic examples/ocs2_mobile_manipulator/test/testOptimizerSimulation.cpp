#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include <ocs2_core/control/ControllerBase.h>
#include <ocs2_core/reference/TargetTrajectories.h>
#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mpc/MPC_MRT_Interface.h>
#include <ocs2_mpc/MrtObserver.h>
#include <ocs2_robotic_assets/package_path.h>

#include "ocs2_mobile_manipulator/MobileManipulatorInterface.h"
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"
#include "ocs2_mobile_manipulator/package_path.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementOptimizerInterface.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementPlanner.h"
#include "ocs2_mobile_manipulator/reference/BaseReferenceGenerator.h"
#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"
#include "ocs2_mobile_manipulator/reference/SimulationTarget.h"

namespace ocs2::mobile_manipulator {
namespace {

class TemporaryOptimizerTaskFile {
 public:
  TemporaryOptimizerTaskFile(const std::string& sourcePath,
                             bool predictionHorizonScheduling)
      : path_("/tmp/ocs2_ridgeback_optimizer_simulation_" +
              std::to_string(static_cast<long long>(::getpid())) + "_" +
              (predictionHorizonScheduling ? "aware" : "frozen") + ".info") {
    std::ifstream input(sourcePath);
    if (!input) {
      throw std::runtime_error("Cannot read task file: " + sourcePath);
    }
    std::string contents{std::istreambuf_iterator<char>(input),
                         std::istreambuf_iterator<char>()};
    constexpr const char* fixedMode = "mode fixed_offset";
    const auto position = contents.find(fixedMode);
    if (position != std::string::npos) {
      if (contents.find(fixedMode, position + 1) != std::string::npos) {
        throw std::runtime_error("Expected at most one fixed-offset mode in task file.");
      }
      contents.replace(position, std::char_traits<char>::length(fixedMode), "mode optimizer");
    } else {
      constexpr const char* optimizerMode = "mode optimizer";
      const auto optimizerPosition = contents.find(optimizerMode);
      if (optimizerPosition == std::string::npos ||
          contents.find(optimizerMode, optimizerPosition + 1) != std::string::npos) {
        throw std::runtime_error("Expected exactly one placement mode in task file.");
      }
    }

    constexpr const char* schedulingEnabled = "predictionHorizonScheduling true";
    constexpr const char* schedulingDisabled = "predictionHorizonScheduling false";
    const auto schedulingPosition = contents.find(schedulingEnabled);
    if (schedulingPosition == std::string::npos ||
        contents.find(schedulingEnabled, schedulingPosition + 1) != std::string::npos) {
      throw std::runtime_error(
          "Expected exactly one enabled prediction-horizon scheduling option in task file.");
    }
    if (!predictionHorizonScheduling) {
      contents.replace(schedulingPosition,
                       std::char_traits<char>::length(schedulingEnabled),
                       schedulingDisabled);
    }

    std::ofstream output(path_);
    if (!output) {
      throw std::runtime_error("Cannot create temporary optimizer task file: " + path_);
    }
    output << contents;
  }

  ~TemporaryOptimizerTaskFile() { std::remove(path_.c_str()); }

  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

class ImmediatePlacementOptimizer final : public BasePlacementOptimizerInterface {
 public:
  explicit ImmediatePlacementOptimizer(Eigen::Vector3d basePose, vector_t armGoal = vector_t())
      : basePose_(std::move(basePose)), armGoal_(std::move(armGoal)) {}

  bool request(const MobileManipulatorTarget&, Completion completion,
               std::string&) override {
    ++requestCount_;
    OptimizedBasePlacement result;
    result.success = true;
    result.basePose = basePose_;
    result.manipulability = 0.25;
    result.radialDistance = 0.82;
    result.compositeScore = 0.75;
    if (armGoal_.size()) {
      result.armGoal=armGoal_;
      result.armJointNames={"ur_arm_shoulder_pan_joint","ur_arm_shoulder_lift_joint","ur_arm_elbow_joint",
                           "ur_arm_wrist_1_joint","ur_arm_wrist_2_joint","ur_arm_wrist_3_joint"};
    }
    completion(std::move(result));
    return true;
  }

  size_t requestCount() const { return requestCount_; }

 private:
  Eigen::Vector3d basePose_;
  vector_t armGoal_;
  size_t requestCount_ = 0;
};

/** Mirrors the strict base-input execution limiter installed by Dummy MRT. */
class BaseInputLimitedController final : public ControllerBase {
 public:
  BaseInputLimitedController(std::unique_ptr<ControllerBase> controller,
                             vector_t lowerBound, vector_t upperBound)
      : controller_(std::move(controller)),
        lowerBound_(std::move(lowerBound)),
        upperBound_(std::move(upperBound)) {
    if (!controller_) {
      throw std::invalid_argument("BaseInputLimitedController requires a controller.");
    }
  }

  vector_t computeInput(scalar_t time, const vector_t& state) override {
    vector_t input = controller_->computeInput(time, state);
    const Eigen::Index limitedDimension = std::min(
        input.size(), std::min(lowerBound_.size(), upperBound_.size()));
    input.head(limitedDimension) =
        input.head(limitedDimension)
            .cwiseMax(lowerBound_.head(limitedDimension))
            .cwiseMin(upperBound_.head(limitedDimension));
    return input;
  }

  void concatenate(const ControllerBase* other, int index, int length) override {
    const auto* limitedOther = dynamic_cast<const BaseInputLimitedController*>(other);
    controller_->concatenate(limitedOther ? limitedOther->controller_.get() : other,
                             index, length);
  }
  int size() const override { return controller_->size(); }
  ControllerType getType() const override { return controller_->getType(); }
  void clear() override { controller_->clear(); }
  bool empty() const override { return controller_->empty(); }
  BaseInputLimitedController* clone() const override {
    return new BaseInputLimitedController(
        std::unique_ptr<ControllerBase>(controller_->clone()), lowerBound_, upperBound_);
  }
  void display() const override { controller_->display(); }
  scalar_array_t controllerEventTimes() const override {
    return controller_->controllerEventTimes();
  }
  void flatten(const scalar_array_t& timeArray,
               const std::vector<std::vector<float>*>& flatArray) const override {
    controller_->flatten(timeArray, flatArray);
  }

 private:
  std::unique_ptr<ControllerBase> controller_;
  vector_t lowerBound_;
  vector_t upperBound_;
};

class BaseInputLimitObserver final : public MrtObserver {
 public:
  BaseInputLimitObserver(vector_t lowerBound, vector_t upperBound)
      : lowerBound_(std::move(lowerBound)), upperBound_(std::move(upperBound)) {}

  void modifyActiveSolution(const CommandData&, PrimalSolution& solution) override {
    apply(solution);
  }
  void modifyBufferedSolution(const CommandData&, PrimalSolution& solution) override {
    apply(solution);
  }

 private:
  void apply(PrimalSolution& solution) const {
    for (auto& input : solution.inputTrajectory_) {
      const Eigen::Index limitedDimension = std::min(
          input.size(), std::min(lowerBound_.size(), upperBound_.size()));
      input.head(limitedDimension) =
          input.head(limitedDimension)
              .cwiseMax(lowerBound_.head(limitedDimension))
              .cwiseMin(upperBound_.head(limitedDimension));
    }
    if (solution.controllerPtr_ != nullptr &&
        dynamic_cast<BaseInputLimitedController*>(solution.controllerPtr_.get()) == nullptr) {
      solution.controllerPtr_ = std::make_unique<BaseInputLimitedController>(
          std::move(solution.controllerPtr_), lowerBound_, upperBound_);
    }
  }

  vector_t lowerBound_;
  vector_t upperBound_;
};

Eigen::Isometry3d endEffectorPose(MobileManipulatorInterface& interface,
                                  const vector_t& state) {
  const auto& modelInfo = interface.getManipulatorModelInfo();
  MobileManipulatorPinocchioMapping mapping(modelInfo);
  const vector_t q = mapping.getPinocchioJointPosition(state);
  auto pinocchioInterface = interface.getPinocchioInterface();
  const auto& model = pinocchioInterface.getModel();
  auto& data = pinocchioInterface.getData();
  pinocchio::forwardKinematics(model, data, q);
  pinocchio::updateFramePlacements(model, data);
  const auto frameId = model.getFrameId(modelInfo.eeFrame);
  if (frameId >= model.frames.size()) {
    throw std::runtime_error("End-effector frame is missing from the Pinocchio model.");
  }

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = data.oMf[frameId].translation();
  pose.linear() = data.oMf[frameId].rotation();
  return pose;
}

scalar_t orientationError(const Eigen::Matrix3d& measured,
                          const Eigen::Matrix3d& desired) {
  return Eigen::AngleAxisd(measured.transpose() * desired).angle();
}

scalar_t wrappedYawError(scalar_t lhs, scalar_t rhs) {
  return std::abs(std::atan2(std::sin(lhs - rhs), std::cos(lhs - rhs)));
}

vector_t weightsVector(const PhaseWeights& weights) {
  vector_t result(4);
  result << weights.baseTracking, weights.readyPosture,
      weights.runningEndEffector, weights.finalEndEffector;
  return result;
}

struct HorizonEvidence {
  size_t generation = 0;
  scalar_t currentTime = 0.0;
  scalar_t midTime = 0.0;
  scalar_t finalTime = 0.0;
  Eigen::Vector3d baseNow = Eigen::Vector3d::Zero();
  Eigen::Vector3d baseMid = Eigen::Vector3d::Zero();
  Eigen::Vector3d baseEnd = Eigen::Vector3d::Zero();
  vector_t weightsNow;
  vector_t weightsMid;
  vector_t weightsEnd;
};

struct SimulationSample {
  scalar_t elapsed = 0.0;
  Phase phase = Phase::APPROACH;
  scalar_t basePositionError = 0.0;
  scalar_t baseYawError = 0.0;
  scalar_t eePositionError = 0.0;
  scalar_t eeOrientationError = 0.0;
  scalar_t pathProgress = 0.0;
  vector_t input;
};

struct SimulationMetrics {
  bool predictionHorizonScheduling = false;
  size_t optimizerRequestCount = 0;
  Phase finalPhase = Phase::APPROACH;
  Eigen::Vector3d baseHoldPose = Eigen::Vector3d::Zero();
  std::optional<scalar_t> approachToPrepareTime;
  std::optional<scalar_t> prepareToManipulateTime;
  std::optional<scalar_t> convergenceTime;
  scalar_t finalBasePositionError = 0.0;
  scalar_t finalBaseYawError = 0.0;
  scalar_t finalEePositionError = 0.0;
  scalar_t finalEeOrientationError = 0.0;
  scalar_t peakBasePositionError = 0.0;
  scalar_t peakEePositionError = 0.0;
  scalar_t peakEeOrientationError = 0.0;
  scalar_t peakAbsV = 0.0;
  scalar_t peakAbsOmega = 0.0;
  vector_t peakAbsQdot;
  scalar_t peakQdotNorm = 0.0;
  scalar_t peakInputVariation = 0.0;
  scalar_t transitionPeakQdotNorm = 0.0;
  scalar_t transitionPeakInputVariation = 0.0;
  scalar_t preManipulateQdotRms = 0.0;
  scalar_t preManipulateArmTravel = 0.0;
  scalar_t postManipulateQdotRms = 0.0;
  scalar_t postManipulateQdotPeak = 0.0;
  scalar_t basePositionErrorSpike = 0.0;
  scalar_t eePositionErrorSpike = 0.0;
  scalar_t eeOrientationErrorSpike = 0.0;
  scalar_t prepareBacktrackDistance = 0.0;
  scalar_t preparePathOvershoot = 0.0;
  scalar_t finalWindowQdotRms = 0.0;
  scalar_t finalWindowQdotPeak = 0.0;
  scalar_t finalWindowInputVariationPeak = 0.0;
};

struct SimulationResult {
  SimulationMetrics metrics;
  std::optional<HorizonEvidence> horizonEvidence;
};

bool settled(const SimulationSample& sample) {
  return sample.phase == Phase::MANIPULATE &&
         sample.basePositionError < 0.10 && sample.baseYawError < 0.03 &&
         sample.eePositionError < 0.06 && sample.eeOrientationError < 0.07;
}

scalar_t inputVariation(const SimulationSample& current,
                        const SimulationSample* previous) {
  if (previous == nullptr || current.input.size() != previous->input.size()) {
    return 0.0;
  }
  return (current.input - previous->input).norm();
}

void computeHistoryMetrics(const std::vector<SimulationSample>& samples,
                           scalar_t simulationDuration,
                           SimulationMetrics& metrics) {
  if (samples.empty()) {
    return;
  }
  metrics.peakAbsQdot = vector_t::Zero(std::max<Eigen::Index>(0, samples.front().input.size() - 2));

  scalar_t previousProgress = 0.0;
  bool havePreviousProgress = false;
  scalar_t finalWindowSquaredQdotSum = 0.0;
  size_t finalWindowCount = 0;
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto& sample = samples[i];
    const auto* previous = i == 0 ? nullptr : &samples[i - 1];
    const scalar_t variation = inputVariation(sample, previous);
    const vector_t qdot = sample.input.size() > 2 ? sample.input.tail(sample.input.size() - 2)
                                                   : vector_t{};
    const scalar_t qdotNorm = qdot.norm();

    metrics.peakBasePositionError =
        std::max(metrics.peakBasePositionError, sample.basePositionError);
    metrics.peakEePositionError =
        std::max(metrics.peakEePositionError, sample.eePositionError);
    metrics.peakEeOrientationError =
        std::max(metrics.peakEeOrientationError, sample.eeOrientationError);
    if (sample.input.size() >= 2) {
      metrics.peakAbsV = std::max(metrics.peakAbsV, std::abs(sample.input(0)));
      metrics.peakAbsOmega = std::max(metrics.peakAbsOmega, std::abs(sample.input(1)));
    }
    if (qdot.size() == metrics.peakAbsQdot.size()) {
      metrics.peakAbsQdot = metrics.peakAbsQdot.cwiseMax(qdot.cwiseAbs());
    }
    metrics.peakQdotNorm = std::max(metrics.peakQdotNorm, qdotNorm);
    metrics.peakInputVariation = std::max(metrics.peakInputVariation, variation);

    if (sample.phase == Phase::PREPARE) {
      if (havePreviousProgress && sample.pathProgress < previousProgress) {
        metrics.prepareBacktrackDistance += previousProgress - sample.pathProgress;
      }
      metrics.preparePathOvershoot =
          std::max(metrics.preparePathOvershoot, std::max(0.0, sample.pathProgress - 1.0));
      previousProgress = sample.pathProgress;
      havePreviousProgress = true;
    }

    if (sample.elapsed >= simulationDuration - 3.0) {
      finalWindowSquaredQdotSum += qdotNorm * qdotNorm;
      ++finalWindowCount;
      metrics.finalWindowQdotPeak = std::max(metrics.finalWindowQdotPeak, qdotNorm);
      metrics.finalWindowInputVariationPeak =
          std::max(metrics.finalWindowInputVariationPeak, variation);
    }
  }
  if (finalWindowCount > 0) {
    metrics.finalWindowQdotRms =
        std::sqrt(finalWindowSquaredQdotSum / static_cast<scalar_t>(finalWindowCount));
  }

  // Report the first one-second interval that continuously satisfies the final tolerances.
  for (size_t i = 0; i < samples.size() && !metrics.convergenceTime.has_value(); ++i) {
    if (!settled(samples[i])) {
      continue;
    }
    const scalar_t sustainUntil = samples[i].elapsed + 1.0;
    bool sustained = samples.back().elapsed >= sustainUntil;
    for (size_t j = i; j < samples.size() && samples[j].elapsed <= sustainUntil; ++j) {
      sustained = sustained && settled(samples[j]);
    }
    if (sustained) {
      metrics.convergenceTime = samples[i].elapsed;
    }
  }

  const auto updateTransitionWindow = [&](scalar_t transitionTime,
                                          bool measureErrorSpike) {
    const SimulationSample* baseline = nullptr;
    scalar_t postBasePeak = 0.0;
    scalar_t postEePositionPeak = 0.0;
    scalar_t postEeOrientationPeak = 0.0;
    for (size_t i = 0; i < samples.size(); ++i) {
      const auto& sample = samples[i];
      const auto* previous = i == 0 ? nullptr : &samples[i - 1];
      if (sample.elapsed <= transitionTime) {
        baseline = &sample;
      }
      if (std::abs(sample.elapsed - transitionTime) <= 0.5) {
        const vector_t qdot = sample.input.size() > 2
                                  ? sample.input.tail(sample.input.size() - 2)
                                  : vector_t{};
        metrics.transitionPeakQdotNorm =
            std::max(metrics.transitionPeakQdotNorm, qdot.norm());
        metrics.transitionPeakInputVariation =
            std::max(metrics.transitionPeakInputVariation,
                     inputVariation(sample, previous));
      }
      if (sample.elapsed >= transitionTime && sample.elapsed <= transitionTime + 1.0) {
        postBasePeak = std::max(postBasePeak, sample.basePositionError);
        postEePositionPeak = std::max(postEePositionPeak, sample.eePositionError);
        postEeOrientationPeak =
            std::max(postEeOrientationPeak, sample.eeOrientationError);
      }
    }
    if (measureErrorSpike && baseline != nullptr) {
      metrics.basePositionErrorSpike =
          std::max(metrics.basePositionErrorSpike,
                   std::max(0.0, postBasePeak - baseline->basePositionError));
      metrics.eePositionErrorSpike =
          std::max(metrics.eePositionErrorSpike,
                   std::max(0.0, postEePositionPeak - baseline->eePositionError));
      metrics.eeOrientationErrorSpike =
          std::max(metrics.eeOrientationErrorSpike,
                   std::max(0.0, postEeOrientationPeak - baseline->eeOrientationError));
    }
  };
  if (metrics.approachToPrepareTime.has_value()) {
    updateTransitionWindow(*metrics.approachToPrepareTime, false);
  }
  if (metrics.prepareToManipulateTime.has_value()) {
    updateTransitionWindow(*metrics.prepareToManipulateTime, true);
    const scalar_t transitionTime = *metrics.prepareToManipulateTime;
    scalar_t preSquaredSum = 0.0;
    scalar_t postSquaredSum = 0.0;
    size_t preCount = 0;
    size_t postCount = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
      const auto& sample = samples[i];
      const vector_t qdot = sample.input.size() > 2
                                ? sample.input.tail(sample.input.size() - 2)
                                : vector_t{};
      const scalar_t qdotNorm = qdot.norm();
      if (sample.elapsed > transitionTime - 0.5 && sample.elapsed <= transitionTime) {
        preSquaredSum += qdotNorm * qdotNorm;
        ++preCount;
        const scalar_t dt = i == 0 ? 0.0 : sample.elapsed - samples[i - 1].elapsed;
        metrics.preManipulateArmTravel += qdotNorm * std::max(0.0, dt);
      } else if (sample.elapsed > transitionTime &&
                 sample.elapsed <= transitionTime + 0.5) {
        postSquaredSum += qdotNorm * qdotNorm;
        ++postCount;
        metrics.postManipulateQdotPeak =
            std::max(metrics.postManipulateQdotPeak, qdotNorm);
      }
    }
    if (preCount > 0) {
      metrics.preManipulateQdotRms =
          std::sqrt(preSquaredSum / static_cast<scalar_t>(preCount));
    }
    if (postCount > 0) {
      metrics.postManipulateQdotRms =
          std::sqrt(postSquaredSum / static_cast<scalar_t>(postCount));
    }
  }
}

SimulationResult runOptimizerSimulation(bool predictionHorizonScheduling,
                                        bool recordedInitialGoal = false) {
  const std::string packagePath = getPath();
  TemporaryOptimizerTaskFile taskFile(
      packagePath + "/config/ridgeback_ur5/task.info",
      predictionHorizonScheduling);
  const std::string libraryFolder = packagePath + "/auto_generated/ridgeback_ur5";
  const std::string urdfFile = ocs2::robotic_assets::getPath() +
      "/resources/mobile_manipulator/ridgeback_ur5/urdf/ridgeback_ur5.urdf";

  MobileManipulatorInterface interface(taskFile.path(), libraryFolder, urdfFile);
  const auto& modelInfo = interface.getManipulatorModelInfo();
  auto referenceManager = std::dynamic_pointer_cast<MobileManipulatorReferenceManager>(
      interface.getReferenceManagerPtr());
  if (referenceManager == nullptr) {
    throw std::runtime_error("MobileManipulatorReferenceManager is not configured.");
  }
  if (interface.getRobotTaskConfig().basePlacement.mode != BasePlacementMode::OPTIMIZER) {
    throw std::runtime_error("Optimizer simulation did not load optimizer mode.");
  }
  if (interface.getRobotTaskConfig().phaseManager.predictionHorizonScheduling !=
      predictionHorizonScheduling) {
    throw std::runtime_error("Optimizer simulation did not load the requested scheduling mode.");
  }

  const Eigen::Vector3d nominalBasePose = recordedInitialGoal
      ? Eigen::Vector3d(1.0, 0.0, 0.0) : Eigen::Vector3d(0.46, -0.20, 0.30);
  const Eigen::Vector3d optimizedBasePose = recordedInitialGoal
      ? Eigen::Vector3d(-0.118343, -2.48142e-5, 0.392699)
      : Eigen::Vector3d(0.40, -0.20, 0.30);
  vector_t exactGoalState = interface.getInitialState();
  exactGoalState.head<3>() = nominalBasePose;
  exactGoalState.tail(modelInfo.armDim) = interface.getRobotTaskConfig().readyPosture;
  Eigen::Isometry3d desiredEePose = endEffectorPose(interface, exactGoalState);
  if (recordedInitialGoal) {
    const auto initialTarget = loadSimulationTarget(taskFile.path());
    if (!initialTarget) {
      throw std::runtime_error("Cannot load the recorded startup target.");
    }
    desiredEePose.translation() = initialTarget->position;
    desiredEePose.linear() = initialTarget->orientation.toRotationMatrix();
  }

  MobileManipulatorTarget target;
  target.leftEe = desiredEePose;
  BasePlacementSettings fixedSettings = interface.getRobotTaskConfig().basePlacement;
  fixedSettings.mode = BasePlacementMode::FIXED_OFFSET;
  const BasePlacementResult fixedPlacement = BasePlacementPlanner(fixedSettings).plan(target);
  if (!fixedPlacement.valid || !fixedPlacement.basePose.isApprox(nominalBasePose, 1e-6) ||
      (fixedPlacement.basePose.head<2>() - optimizedBasePose.head<2>()).norm() <= 0.05) {
    throw std::runtime_error(
        "Regression target does not distinguish optimizer placement from fixed offset.");
  }
  auto placementSettings = interface.getRobotTaskConfig().basePlacement;
  placementSettings.optimizerOverride->set(optimizedBasePose);
  const Eigen::Vector2d optimizedApproachPosition =
      BaseReferenceGenerator(placementSettings)
          .generate(target, interface.getInitialState().head<3>())
          .approachPose().head<2>();
  placementSettings.optimizerOverride->clear();

  auto optimizer = std::make_shared<ImmediatePlacementOptimizer>(optimizedBasePose);
  referenceManager->setBasePlacementOptimizer(optimizer);

  vector_t goal(7);
  goal.head<3>() = desiredEePose.translation();
  goal.tail<4>() = Eigen::Quaterniond(desiredEePose.linear()).coeffs();
  referenceManager->setTargetTrajectories(TargetTrajectories(
      {1234.5}, {goal}, {vector_t::Zero(modelInfo.inputDim)}));

  auto mpc = std::make_unique<GaussNewtonDDP_MPC>(
      interface.mpcSettings(), interface.ddpSettings(), interface.getRollout(),
      interface.getOptimalControlProblem(), interface.getInitializer());
  mpc->getSolverPtr()->setReferenceManager(interface.getReferenceManagerPtr());
  MPC_MRT_Interface mpcInterface(*mpc);
  mpcInterface.initRollout(&interface.getRollout());
  vector_t baseInputLower(2);
  vector_t baseInputUpper(2);
  baseInputLower << -0.5, -1.0;
  baseInputUpper << 0.5, 1.0;
  if (interface.getRobotTaskConfig().armMotion.activate)
    mpcInterface.addMrtObserver(std::make_shared<JointInputLimitMrtObserver>(interface.getExecutionInputLimits()));
  else mpcInterface.addMrtObserver(std::make_shared<BaseInputLimitObserver>(baseInputLower, baseInputUpper));

  SystemObservation observation;
  observation.time = 1234.5;
  observation.state = interface.getInitialState();
  observation.input = vector_t::Zero(modelInfo.inputDim);
  mpcInterface.setCurrentObservation(observation);

  constexpr scalar_t mrtStep = 1.0 / 400.0;
  constexpr size_t mpcUpdateRatio = 4;
  constexpr scalar_t simulationDuration = 30.0;
  const scalar_t initialTime = observation.time;
  const scalar_t finalTime = observation.time + simulationDuration;
  std::vector<SimulationSample> samples;
  std::optional<HorizonEvidence> horizonEvidence;
  Phase previousPhase = Phase::APPROACH;
  bool havePreviousPhase = false;
  std::optional<scalar_t> approachToPrepareTime;
  std::optional<scalar_t> prepareToManipulateTime;
  while (observation.time + 0.5 * mrtStep < finalTime) {
    mpcInterface.advanceMpc();
    if (!mpcInterface.updatePolicy()) {
      throw std::runtime_error("MPC did not publish a policy for the current 100 Hz step.");
    }
    const auto snapshot = referenceManager->snapshot();
    if (snapshot != nullptr) {
      if (havePreviousPhase && snapshot->phase != previousPhase) {
        if (previousPhase == Phase::APPROACH && snapshot->phase == Phase::PREPARE) {
          approachToPrepareTime = snapshot->currentTime - initialTime;
        } else if (previousPhase == Phase::PREPARE &&
                   snapshot->phase == Phase::MANIPULATE) {
          prepareToManipulateTime = snapshot->currentTime - initialTime;
        }
      }
      previousPhase = snapshot->phase;
      havePreviousPhase = true;

      const scalar_t midTime =
          snapshot->currentTime + 0.5 * (snapshot->horizonFinalTime - snapshot->currentTime);
      HorizonEvidence candidate;
      candidate.generation = snapshot->generation;
      candidate.currentTime = snapshot->currentTime;
      candidate.midTime = midTime;
      candidate.finalTime = snapshot->horizonFinalTime;
      candidate.baseNow = snapshot->baseReferenceAt(candidate.currentTime);
      candidate.baseMid = snapshot->baseReferenceAt(candidate.midTime);
      candidate.baseEnd = snapshot->baseReferenceAt(candidate.finalTime);
      candidate.weightsNow = weightsVector(snapshot->weightsAt(candidate.currentTime));
      candidate.weightsMid = weightsVector(snapshot->weightsAt(candidate.midTime));
      candidate.weightsEnd = weightsVector(snapshot->weightsAt(candidate.finalTime));
      const bool baseChanges =
          !candidate.baseNow.isApprox(candidate.baseMid, 1e-6) ||
          !candidate.baseMid.isApprox(candidate.baseEnd, 1e-6);
      if (!horizonEvidence.has_value() && snapshot->phase == Phase::PREPARE &&
          (!predictionHorizonScheduling || baseChanges)) {
        horizonEvidence = std::move(candidate);
      }
    }

    for (size_t mrtIndex = 0;
         mrtIndex < mpcUpdateRatio && observation.time + 0.5 * mrtStep < finalTime;
         ++mrtIndex) {
      vector_t optimalState;
      vector_t optimalInput;
      size_t mode = 0;
      mpcInterface.rolloutPolicy(observation.time, observation.state, mrtStep,
                                 optimalState, optimalInput, mode);
      observation.time += mrtStep;
      observation.state = std::move(optimalState);
      observation.input = std::move(optimalInput);
      observation.mode = mode;

      SimulationSample sample;
      sample.elapsed = observation.time - initialTime;
      sample.phase = snapshot != nullptr ? snapshot->phase : Phase::APPROACH;
      const Eigen::Vector3d basePose = observation.state.head<3>();
      sample.basePositionError =
          (basePose.head<2>() - optimizedBasePose.head<2>()).norm();
      sample.baseYawError = wrappedYawError(basePose.z(), optimizedBasePose.z());
      const Eigen::Isometry3d eePose = endEffectorPose(interface, observation.state);
      sample.eePositionError =
          (eePose.translation() - desiredEePose.translation()).norm();
      sample.eeOrientationError = orientationError(eePose.linear(), desiredEePose.linear());
      const Eigen::Vector2d path =
          optimizedBasePose.head<2>() - optimizedApproachPosition;
      sample.pathProgress = path.squaredNorm() > 1e-12
                                ? (basePose.head<2>() - optimizedApproachPosition)
                                      .dot(path) /
                                      path.squaredNorm()
                                : 1.0;
      sample.input = observation.input;
      samples.push_back(std::move(sample));
    }
    mpcInterface.setCurrentObservation(observation);
  }

  const auto snapshot = referenceManager->snapshot();
  if (snapshot == nullptr) {
    throw std::runtime_error("Optimizer simulation did not publish a final snapshot.");
  }
  SimulationResult result;
  result.horizonEvidence = std::move(horizonEvidence);
  auto& metrics = result.metrics;
  metrics.predictionHorizonScheduling = predictionHorizonScheduling;
  metrics.optimizerRequestCount = optimizer->requestCount();
  metrics.finalPhase = snapshot->phase;
  metrics.baseHoldPose = snapshot->baseHoldPose;
  metrics.approachToPrepareTime = approachToPrepareTime;
  metrics.prepareToManipulateTime = prepareToManipulateTime;
  const Eigen::Vector3d finalBasePose = observation.state.head<3>();
  metrics.finalBasePositionError =
      (finalBasePose.head<2>() - optimizedBasePose.head<2>()).norm();
  metrics.finalBaseYawError = wrappedYawError(finalBasePose.z(), optimizedBasePose.z());
  const Eigen::Isometry3d finalEePose = endEffectorPose(interface, observation.state);
  metrics.finalEePositionError =
      (finalEePose.translation() - desiredEePose.translation()).norm();
  metrics.finalEeOrientationError =
      orientationError(finalEePose.linear(), desiredEePose.linear());
  computeHistoryMetrics(samples, simulationDuration, metrics);

  // Convert normalized path regression to metres for direct interpretation.
  metrics.prepareBacktrackDistance *=
      (optimizedBasePose.head<2>() - optimizedApproachPosition).norm();
  metrics.preparePathOvershoot *=
      (optimizedBasePose.head<2>() - optimizedApproachPosition).norm();
  return result;
}

std::string optionalTime(const std::optional<scalar_t>& value) {
  if (!value.has_value()) {
    return "none";
  }
  std::ostringstream stream;
  stream << *value;
  return stream.str();
}

void printResult(const SimulationResult& result) {
  const auto& m = result.metrics;
  std::cout << std::setprecision(6)
            << "[OptimizerSimulationAB] mode="
            << (m.predictionHorizonScheduling ? "aware" : "frozen")
            << " approach_to_prepare=" << optionalTime(m.approachToPrepareTime)
            << " prepare_to_manipulate=" << optionalTime(m.prepareToManipulateTime)
            << " convergence=" << optionalTime(m.convergenceTime)
            << " final_base_position_error=" << m.finalBasePositionError
            << " final_base_yaw_error=" << m.finalBaseYawError
            << " final_ee_position_error=" << m.finalEePositionError
            << " final_ee_orientation_error=" << m.finalEeOrientationError
            << " peak_base_position_error=" << m.peakBasePositionError
            << " peak_ee_position_error=" << m.peakEePositionError
            << " peak_ee_orientation_error=" << m.peakEeOrientationError
            << " peak_abs_v=" << m.peakAbsV
            << " peak_abs_omega=" << m.peakAbsOmega
            << " peak_qdot_norm=" << m.peakQdotNorm
            << " peak_input_variation=" << m.peakInputVariation
            << " transition_peak_qdot_norm=" << m.transitionPeakQdotNorm
            << " transition_peak_input_variation=" << m.transitionPeakInputVariation
            << " pre_manipulate_qdot_rms=" << m.preManipulateQdotRms
            << " pre_manipulate_arm_travel=" << m.preManipulateArmTravel
            << " post_manipulate_qdot_rms=" << m.postManipulateQdotRms
            << " post_manipulate_qdot_peak=" << m.postManipulateQdotPeak
            << " base_error_spike=" << m.basePositionErrorSpike
            << " ee_position_error_spike=" << m.eePositionErrorSpike
            << " ee_orientation_error_spike=" << m.eeOrientationErrorSpike
            << " prepare_backtrack_distance=" << m.prepareBacktrackDistance
            << " prepare_path_overshoot=" << m.preparePathOvershoot
            << " final_qdot_rms=" << m.finalWindowQdotRms
            << " final_qdot_peak=" << m.finalWindowQdotPeak
            << " final_input_variation_peak=" << m.finalWindowInputVariationPeak
            << " peak_abs_qdot=[" << m.peakAbsQdot.transpose() << "]\n";
  if (result.horizonEvidence.has_value()) {
    const auto& e = *result.horizonEvidence;
    std::cout << "[OptimizerSimulationAB] mode="
              << (m.predictionHorizonScheduling ? "aware" : "frozen")
              << " generation=" << e.generation
              << " times=[" << e.currentTime << ' ' << e.midTime << ' '
              << e.finalTime << "] base_ref_now=[" << e.baseNow.transpose()
              << "] base_ref_mid=[" << e.baseMid.transpose()
              << "] base_ref_end=[" << e.baseEnd.transpose()
              << "] weights_now=[" << e.weightsNow.transpose()
              << "] weights_mid=[" << e.weightsMid.transpose()
              << "] weights_end=[" << e.weightsEnd.transpose() << "]\n";
  }
}

void expectClosedLoopValid(const SimulationResult& result,
                           const Eigen::Vector3d& optimizedBasePose) {
  const auto& m = result.metrics;
  EXPECT_EQ(m.optimizerRequestCount, 1U);
  EXPECT_EQ(m.finalPhase, Phase::MANIPULATE);
  EXPECT_TRUE(m.baseHoldPose.isApprox(optimizedBasePose, 1e-12));
  EXPECT_TRUE(m.approachToPrepareTime.has_value());
  EXPECT_TRUE(m.prepareToManipulateTime.has_value());
  EXPECT_TRUE(m.convergenceTime.has_value());
  EXPECT_LT(m.finalBasePositionError, 0.10);
  EXPECT_LT(m.finalBaseYawError, 0.03);
  EXPECT_LT(m.finalEePositionError, 0.06);
  EXPECT_LT(m.finalEeOrientationError, 0.07);
  EXPECT_LE(m.peakAbsV, 0.501);
  EXPECT_LE(m.peakAbsOmega, 1.001);
  if (m.peakAbsQdot.size() > 0) {
    EXPECT_LE(m.peakAbsQdot.maxCoeff(), 3.140001);
  }
}

TEST(OptimizerSimulationRegression, RecordedStartupTargetCompletesPrepareAndTracksEe) {
  const SimulationResult result = runOptimizerSimulation(true, true);
  printResult(result);
  expectClosedLoopValid(result, Eigen::Vector3d(-0.118343, -2.48142e-5, 0.392699));
  ASSERT_TRUE(result.metrics.prepareToManipulateTime.has_value());
  EXPECT_LT(*result.metrics.prepareToManipulateTime, 10.0);
}

TEST(OptimizerSimulationRegression, FrozenAndHorizonAwareEndToEndComparison) {
  const SimulationResult frozen = runOptimizerSimulation(false);
  const SimulationResult aware = runOptimizerSimulation(true);
  printResult(frozen);
  printResult(aware);

  const Eigen::Vector3d optimizedBasePose(0.40, -0.20, 0.30);
  expectClosedLoopValid(frozen, optimizedBasePose);
  expectClosedLoopValid(aware, optimizedBasePose);

  ASSERT_TRUE(frozen.horizonEvidence.has_value());
  const auto& frozenEvidence = *frozen.horizonEvidence;
  EXPECT_TRUE(frozenEvidence.baseNow.isApprox(frozenEvidence.baseMid, 1e-12));
  EXPECT_TRUE(frozenEvidence.baseMid.isApprox(frozenEvidence.baseEnd, 1e-12));
  EXPECT_TRUE(frozenEvidence.weightsNow.isApprox(frozenEvidence.weightsMid, 1e-12));
  EXPECT_TRUE(frozenEvidence.weightsMid.isApprox(frozenEvidence.weightsEnd, 1e-12));

  ASSERT_TRUE(aware.horizonEvidence.has_value());
  const auto& awareEvidence = *aware.horizonEvidence;
  EXPECT_GT((awareEvidence.baseNow - awareEvidence.baseMid).norm() +
                (awareEvidence.baseMid - awareEvidence.baseEnd).norm(),
            1e-3);
  EXPECT_TRUE(awareEvidence.weightsNow.isApprox(awareEvidence.weightsMid, 1e-12));
  EXPECT_TRUE(awareEvidence.weightsMid.isApprox(awareEvidence.weightsEnd, 1e-12));

  ASSERT_TRUE(frozen.metrics.convergenceTime.has_value());
  ASSERT_TRUE(aware.metrics.convergenceTime.has_value());
  // A/B is intentionally a measurement regression rather than a baked-in
  // claim that the aware controller must improve every metric for every user
  // tuning.  The phase weights are configurable, and changing finalEe/base can
  // legitimately trade terminal settling against path overshoot or input
  // variation.  Structural horizon evidence and absolute safety/convergence
  // checks above remain mandatory; the printed metrics are used to assess the
  // tuning under test.
  EXPECT_LT(*aware.metrics.convergenceTime, 30.0);
  EXPECT_LT(*frozen.metrics.convergenceTime, 30.0);
  for (const auto* metrics : {&frozen.metrics, &aware.metrics}) {
    EXPECT_TRUE(std::isfinite(metrics->finalBasePositionError));
    EXPECT_TRUE(std::isfinite(metrics->finalEeOrientationError));
    EXPECT_TRUE(std::isfinite(metrics->preparePathOvershoot));
    EXPECT_TRUE(std::isfinite(metrics->finalWindowQdotRms));
    EXPECT_LT(metrics->preparePathOvershoot, 0.5);
    EXPECT_LT(metrics->finalWindowQdotRms, 1.0);
  }
}

TEST(OptimizerSimulationRegression, RecordedRvizElbowFlipCompletesWithoutMidPathStall) {
  MobileManipulatorInterface interface(getPath() + "/config/ridgeback_ur5/task.info",
      "/tmp/ocs2_rviz_flip_codegen", ocs2::robotic_assets::getPath() +
      "/resources/mobile_manipulator/ridgeback_ur5/urdf/ridgeback_ur5.urdf");
  auto manager = std::dynamic_pointer_cast<MobileManipulatorReferenceManager>(interface.getReferenceManagerPtr());
  const Eigen::Vector3d baseGoal(-1.8227379083633423, 0.4890597462654114, 0.0);
  vector_t ik(6);
  ik << 3.37859, -2.76938, -1.03829, 1.49371, -1.17509, 0.967705;
  manager->setBasePlacementOptimizer(std::make_shared<ImmediatePlacementOptimizer>(baseGoal, ik));
  vector_t target(7);
  target << -1.2227379083633423, 0.4890597462654114, 0.2894724905490875,
      -0.805054247379303, -0.43772539496421814, 0.38339629769325256, -0.11528844386339188;
  manager->setTargetTrajectories(TargetTrajectories({0.0}, {target}, {vector_t::Zero(8)}));
  GaussNewtonDDP_MPC mpc(interface.mpcSettings(), interface.ddpSettings(), interface.getRollout(),
                       interface.getOptimalControlProblem(), interface.getInitializer());
  mpc.getSolverPtr()->setReferenceManager(manager);
  MPC_MRT_Interface mrt(mpc);
  mrt.initRollout(&interface.getRollout());
  mrt.addMrtObserver(std::make_shared<JointInputLimitMrtObserver>(interface.getExecutionInputLimits()));
  SystemObservation obs;
  obs.time = 0.0;
  // Last settled state before target 5 in trajectory_20260905_215719_132.csv.
  obs.state = (vector_t(9) << -0.6019776952762268, 0.4890170375176243, 0.000191345856227,
      2.9409612319150207, -0.8179964160728049, 1.5778431795673475, -0.3363021721139219,
      1.3958469101709325, -2.3157939507830116).finished();
  obs.input = vector_t::Zero(8);
  const auto desiredRotation = Eigen::Quaterniond(target.tail<4>()).normalized().toRotationMatrix();
  double stallDuration = 0.0, peakStall = 0.0, peakSpeed = 0.0, peakRawSpeed = 0.0;
  double peakBaseDrift = 0.0, solverSeconds = 0.0, peakSolverSeconds = 0.0;
  double previousCursor = 0.0, convergedDuration = 0.0, convergenceTime = -1.0;
  const ArmReferenceTrajectory* previousTrajectory = nullptr;
  std::ofstream csv("/tmp/ocs2_rviz_flip_regression.csv");
  csv << std::setprecision(17)
      << "time,phase,ref_time,ratio,paused,tracking_error,ee_position_error,ee_orientation_error,base_error";
  for (int j = 0; j < 6; ++j) csv << ",q" << j << ",ref_q" << j << ",u" << j << ",raw_u" << j;
  csv << '\n';
  constexpr size_t steps = 3000;
  for (size_t k = 0; k < steps; ++k) {
    mrt.setCurrentObservation(obs);
    const auto before = std::chrono::steady_clock::now();
    mrt.advanceMpc();
    const double solveSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
    if (k > 0) {
      solverSeconds += solveSeconds;
      peakSolverSeconds = std::max(peakSolverSeconds, solveSeconds);
    }
    ASSERT_TRUE(mrt.updatePolicy());
    const auto snapshot = manager->snapshot();
    ASSERT_FALSE(snapshot->taskFailed) << snapshot->failureReason;
    if (snapshot->armTrajectory.get() == previousTrajectory) {
      EXPECT_GE(snapshot->armReferenceTime, previousCursor);
    }
    previousTrajectory = snapshot->armTrajectory.get();
    previousCursor = snapshot->armReferenceTime;
    const auto* guard = dynamic_cast<const JointInputLimitedController*>(mrt.getPolicy().controllerPtr_.get());
    ASSERT_NE(guard, nullptr);
    const vector_t raw = guard->rawInput(obs.time, obs.state);
    peakRawSpeed = std::max(peakRawSpeed, raw.tail<6>().cwiseAbs().maxCoeff());
    for (int j = 0; j < 4; ++j) {
      vector_t state, input;
      size_t mode;
      mrt.rolloutPolicy(obs.time, obs.state, 0.0025, state, input, mode);
      obs.time += 0.0025;
      obs.state = std::move(state); obs.input = std::move(input); obs.mode = mode;
      ASSERT_TRUE(obs.state.allFinite());
      const auto& limits = interface.getExecutionInputLimits();
      ASSERT_TRUE((obs.state.tail<6>().array() >= limits.lowerPosition.array() - 1e-5).all());
      ASSERT_TRUE((obs.state.tail<6>().array() <= limits.upperPosition.array() + 1e-5).all());
      peakSpeed = std::max(peakSpeed, obs.input.tail<6>().cwiseAbs().maxCoeff());
    }
    const auto ee = endEffectorPose(interface, obs.state);
    const double positionError = (ee.translation() - target.head<3>()).norm();
    const double rotationError = orientationError(ee.linear(), desiredRotation);
    const double baseError = (obs.state.head<2>() - baseGoal.head<2>()).norm();
    const vector_t reference = snapshot->armReferenceAt(snapshot->currentTime);
    if (snapshot->phase == Phase::MANIPULATE) {
      peakBaseDrift = std::max(peakBaseDrift, baseError);
      const bool unfinished = positionError > 0.01 || rotationError > 0.02;
      stallDuration = unfinished && obs.input.tail<6>().cwiseAbs().maxCoeff() < 0.05
          ? stallDuration + 0.01 : 0.0;
      peakStall = std::max(peakStall, stallDuration);
      convergedDuration = !unfinished ? convergedDuration + 0.01 : 0.0;
      if (convergenceTime < 0.0 && convergedDuration >= 1.0) convergenceTime = obs.time - 1.0;
    }
    csv << obs.time << ',' << toString(snapshot->phase) << ',' << snapshot->armReferenceTime
        << ',' << snapshot->armExecutionRatio << ',' << snapshot->armPaused
        << ',' << (obs.state.tail<6>() - reference).cwiseAbs().maxCoeff()
        << ',' << positionError << ',' << rotationError << ',' << baseError;
    for (int j = 0; j < 6; ++j) csv << ',' << obs.state(3+j) << ',' << reference(j)
        << ',' << obs.input(2+j) << ',' << raw(2+j);
    csv << '\n';
  }
  const auto finalEe = endEffectorPose(interface, obs.state);
  const double positionError = (finalEe.translation() - target.head<3>()).norm();
  const double rotationError = orientationError(finalEe.linear(), desiredRotation);
  std::cout << "[RvizFlipRegression] convergence=" << convergenceTime << " position_error=" << positionError
      << " orientation_error=" << rotationError << " peak_speed=" << peakSpeed << " peak_raw_speed=" << peakRawSpeed
      << " longest_stall=" << peakStall << " base_drift=" << peakBaseDrift
      << " solver_mean_ms=" << 1000*solverSeconds/(steps-1) << " solver_peak_ms=" << 1000*peakSolverSeconds << '\n';
  EXPECT_GT(convergenceTime, 0.0);
  EXPECT_LT(positionError, 0.01);
  EXPECT_LT(rotationError, 0.02);
  EXPECT_LT(peakStall, 0.75);
  EXPECT_LE(peakSpeed, 1.000001);
  EXPECT_LT(peakBaseDrift, 0.05);
}


}  // namespace
}  // namespace ocs2::mobile_manipulator
