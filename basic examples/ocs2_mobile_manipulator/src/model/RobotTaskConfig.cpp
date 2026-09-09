#include "ocs2_mobile_manipulator/model/RobotTaskConfig.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include <boost/property_tree/info_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <Eigen/Eigenvalues>
#include <ocs2_core/misc/LoadData.h>

namespace ocs2::mobile_manipulator {
namespace {

PhaseWeights loadPhaseWeights(const boost::property_tree::ptree& pt, const std::string& prefix,
                              const PhaseWeights& defaults) {
  PhaseWeights weights = defaults;
  loadData::loadPtreeValue(pt, weights.baseTracking, prefix + ".base", false);
  loadData::loadPtreeValue(pt, weights.readyPosture, prefix + ".ready", false);
  loadData::loadPtreeValue(pt, weights.runningEndEffector, prefix + ".ee", false);
  loadData::loadPtreeValue(pt, weights.finalEndEffector, prefix + ".finalEe", false);
  if (weights.baseTracking < 0.0 || weights.readyPosture < 0.0 ||
      weights.runningEndEffector < 0.0 || weights.finalEndEffector < 0.0) {
    throw std::invalid_argument(prefix + " weights must be non-negative.");
  }
  return weights;
}

}  // namespace

std::shared_ptr<const RobotTaskConfig> loadRobotTaskConfig(
    const std::string& taskFile, const ManipulatorModelInfo& modelInfo) {
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(taskFile, pt);

  auto config = std::make_shared<RobotTaskConfig>(modelInfo, RobotLayout(modelInfo));

  const bool runningDualArm = pt.get<bool>("endEffector.dualArmMode", false);
  const bool finalDualArm = pt.get<bool>("finalEndEffector.dualArmMode", runningDualArm);
  if (runningDualArm != finalDualArm) {
    throw std::invalid_argument("endEffector.dualArmMode and finalEndEffector.dualArmMode must match.");
  }
  config->dualArmMode = runningDualArm;

  config->basePlacement.activate = pt.get<bool>("basePlacement.activate", false);
  const std::string placementMode =
      pt.get<std::string>("basePlacement.mode", "fixed_offset");
  if (placementMode == "fixed_offset") {
    config->basePlacement.mode = BasePlacementMode::FIXED_OFFSET;
  } else if (placementMode == "optimizer") {
    config->basePlacement.mode = BasePlacementMode::OPTIMIZER;
  } else {
    throw std::invalid_argument(
        "basePlacement.mode must be 'fixed_offset' or 'optimizer'.");
  }
  config->basePlacement.lineOfSightYaw =
      pt.get<bool>("basePlacement.lineOfSightYaw", false);
  config->basePlacement.allowReverseApproach =
      pt.get<bool>("basePlacement.allowReverseApproach", true);
  config->basePlacement.approachYawTolerance =
      pt.get<scalar_t>("basePlacement.approachYawTolerance", 0.10);
  if (!std::isfinite(config->basePlacement.approachYawTolerance) ||
      config->basePlacement.approachYawTolerance <= 0.0 || config->basePlacement.approachYawTolerance > M_PI) {
    throw std::invalid_argument("basePlacement.approachYawTolerance must be finite and in (0, pi].");
  }
  config->basePlacement.approachYawReleaseBand =
      pt.get<scalar_t>("basePlacement.approachYawReleaseBand",
                      std::min(scalar_t{0.10}, config->basePlacement.approachYawTolerance));
  if (!std::isfinite(config->basePlacement.approachYawReleaseBand) ||
      config->basePlacement.approachYawReleaseBand <= 0.0 ||
      config->basePlacement.approachYawReleaseBand > config->basePlacement.approachYawTolerance) {
    throw std::invalid_argument(
        "basePlacement.approachYawReleaseBand must be finite, positive, and no greater than approachYawTolerance.");
  }
  config->basePlacement.optimizerResultTimeout =
      pt.get<scalar_t>("basePlacement.optimizerResultTimeout", 5.0);
  if (!std::isfinite(config->basePlacement.optimizerResultTimeout) ||
      config->basePlacement.optimizerResultTimeout <= 0.0) {
    throw std::invalid_argument("basePlacement.optimizerResultTimeout must be finite and positive.");
  }
  config->phaseManager.activate = pt.get<bool>("phaseManager.activate", false);
  config->phaseManager.predictionHorizonScheduling = pt.get<bool>(
      "phaseManager.predictionHorizonScheduling", false);
  auto& base = config->baseMotion;
  base.linearAcceleration =
      pt.get<scalar_t>("baseMotion.linearAcceleration", base.linearAcceleration);
  base.angularAcceleration =
      pt.get<scalar_t>("baseMotion.angularAcceleration", base.angularAcceleration);
  if (!std::isfinite(base.linearAcceleration) || base.linearAcceleration <= 0.0 ||
      !std::isfinite(base.angularAcceleration) || base.angularAcceleration <= 0.0) {
    throw std::invalid_argument("baseMotion acceleration limits must be finite and positive.");
  }
  auto& arm = config->armMotion;
  arm.activate = pt.get<bool>("armMotion.activate", false);
  arm.referenceVelocity = pt.get<scalar_t>("armMotion.referenceVelocity", arm.referenceVelocity);
  arm.referenceAcceleration = pt.get<scalar_t>("armMotion.referenceAcceleration", arm.referenceAcceleration);
  arm.positionMargin = pt.get<scalar_t>("armMotion.positionMargin", arm.positionMargin);
  arm.preparePositionTolerance = pt.get<scalar_t>("armMotion.preparePositionTolerance", arm.preparePositionTolerance);
  arm.prepareVelocityTolerance = pt.get<scalar_t>("armMotion.prepareVelocityTolerance", arm.prepareVelocityTolerance);
  arm.executionRatioMin = pt.get<scalar_t>("armMotion.executionRatioMin", arm.executionRatioMin);
  arm.trackingErrorSoft = pt.get<scalar_t>("armMotion.trackingErrorSoft", arm.trackingErrorSoft);
  arm.trackingErrorHard = pt.get<scalar_t>("armMotion.trackingErrorHard", arm.trackingErrorHard);
  arm.referenceLeadMax = pt.get<scalar_t>("armMotion.referenceLeadMax", arm.referenceLeadMax);
  arm.timeout = pt.get<scalar_t>("armMotion.timeout", arm.timeout);
  for (const scalar_t value : {arm.referenceVelocity, arm.referenceAcceleration,
       arm.positionMargin, arm.preparePositionTolerance, arm.prepareVelocityTolerance,
       arm.executionRatioMin, arm.trackingErrorSoft, arm.trackingErrorHard,
       arm.referenceLeadMax, arm.timeout}) {
    if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("Invalid armMotion settings");
  }
  if (arm.executionRatioMin > 1.0 || arm.trackingErrorHard <= arm.trackingErrorSoft) {
    throw std::invalid_argument("Invalid armMotion execution-ratio settings");
  }

  if (!config->phaseManagementActive()) {
    config->readyPosture = vector_t::Zero(modelInfo.armDim);
    config->baseTrackingQ = matrix_t::Zero(3, 3);
    config->readyPostureQ = matrix_t::Zero(modelInfo.armDim, modelInfo.armDim);
    return config;
  }

  if (modelInfo.manipulatorModelType != ManipulatorModelType::WheelBasedMobileManipulator ||
      !config->layout.hasPlanarBase()) {
    throw std::invalid_argument("V1 phase management requires a wheel-based mobile manipulator.");
  }
  if (config->dualArmMode && config->basePlacement.mode != BasePlacementMode::OPTIMIZER) {
    throw std::invalid_argument(
        "Dual-arm phase management requires optimizer base placement; fixed_offset is single-arm only.");
  }

  if (!config->dualArmMode || config->basePlacement.mode == BasePlacementMode::FIXED_OFFSET) {
    Eigen::Vector3d position;
    position.x() = pt.get<scalar_t>("basePlacement.eeOffset.x");
    position.y() = pt.get<scalar_t>("basePlacement.eeOffset.y");
    position.z() = pt.get<scalar_t>("basePlacement.eeOffset.z");
    const scalar_t roll = pt.get<scalar_t>("basePlacement.eeOffset.roll", 0.0);
    const scalar_t pitch = pt.get<scalar_t>("basePlacement.eeOffset.pitch", 0.0);
    const scalar_t yaw = pt.get<scalar_t>("basePlacement.eeOffset.yaw", 0.0);
    if (!position.allFinite() || !std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) {
      throw std::invalid_argument("basePlacement.eeOffset must contain finite values.");
    }
    config->basePlacement.baseToEeNominal = Eigen::Isometry3d::Identity();
    config->basePlacement.baseToEeNominal.translation() = position;
    config->basePlacement.baseToEeNominal.linear() =
        (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
  }
  config->basePlacement.approachDistance =
      pt.get<scalar_t>("basePlacement.approachDistance", config->basePlacement.approachDistance);
  if (!std::isfinite(config->basePlacement.approachDistance) ||
      config->basePlacement.approachDistance <= 0.0) {
    throw std::invalid_argument("basePlacement.approachDistance must be finite and positive.");
  }

  auto& phase = config->phaseManager;
  phase.enterDistance = pt.get<scalar_t>("phaseManager.enterDistance", phase.enterDistance);
  phase.stableCycles = pt.get<size_t>("phaseManager.stableCycles", phase.stableCycles);
  phase.readyStableCycles = pt.get<size_t>("phaseManager.readyStableCycles", phase.readyStableCycles);
  phase.transitionTime = pt.get<scalar_t>("phaseManager.transitionTime", phase.transitionTime);
  phase.prepareTransitionTime =
      pt.get<scalar_t>("phaseManager.prepareTransitionTime", phase.prepareTransitionTime);
  phase.progressLead =
      pt.get<scalar_t>("phaseManager.progressLead", phase.progressLead);
  phase.prepareMinLeadDistance = pt.get<scalar_t>(
      "phaseManager.prepareMinLeadDistance", phase.prepareMinLeadDistance);
  phase.prepareReferenceSpeed = pt.get<scalar_t>(
      "phaseManager.prepareReferenceSpeed", phase.prepareReferenceSpeed);
  phase.progressEpsilon =
      pt.get<scalar_t>("phaseManager.progressEpsilon", phase.progressEpsilon);
  phase.yawTransitionStartDistance = pt.get<scalar_t>(
      "phaseManager.yawTransitionStartDistance", phase.yawTransitionStartDistance);
  phase.yawTransitionTime =
      pt.get<scalar_t>("phaseManager.yawTransitionTime", phase.yawTransitionTime);
  phase.manipulationDistance =
      pt.get<scalar_t>("phaseManager.manipulationDistance", phase.manipulationDistance);
  phase.manipulationYaw =
      pt.get<scalar_t>("phaseManager.manipulationYaw", phase.manipulationYaw);
  if (phase.enterDistance <= 0.0 || phase.stableCycles == 0 ||
      phase.readyStableCycles == 0 || phase.transitionTime < 0.0 ||
      phase.prepareTransitionTime < 0.0 || !std::isfinite(phase.progressLead) ||
      phase.progressLead < 0.0 || phase.progressLead > 1.0 ||
      !std::isfinite(phase.prepareMinLeadDistance) || phase.prepareMinLeadDistance <= 0.0 ||
      !std::isfinite(phase.prepareReferenceSpeed) || phase.prepareReferenceSpeed <= 0.0 ||
      !std::isfinite(phase.progressEpsilon) || phase.progressEpsilon < 0.0 ||
      phase.progressEpsilon > 1.0 ||
      !std::isfinite(phase.yawTransitionStartDistance) ||
      phase.yawTransitionStartDistance <= 0.0 ||
      !std::isfinite(phase.yawTransitionTime) || phase.yawTransitionTime < 0.0 ||
      phase.manipulationDistance <= 0.0 ||
      phase.manipulationYaw <= 0.0) {
    throw std::invalid_argument("Invalid phaseManager thresholds or timing.");
  }

  config->basePlacement.yawAlignmentDistance = pt.get<scalar_t>(
      "basePlacement.yawAlignmentDistance",
      config->basePlacement.yawAlignmentDistance);
  if (!std::isfinite(config->basePlacement.yawAlignmentDistance) ||
      config->basePlacement.yawAlignmentDistance <= phase.manipulationDistance) {
    const scalar_t safeDefault =
        std::max(phase.manipulationDistance + scalar_t{0.05}, scalar_t{0.15});
    std::cerr << "[RobotTaskConfig] WARNING: basePlacement.yawAlignmentDistance="
              << config->basePlacement.yawAlignmentDistance
              << " must be finite and greater than phaseManager.manipulationDistance="
              << phase.manipulationDistance << "; using " << safeDefault << std::endl;
    config->basePlacement.yawAlignmentDistance = safeDefault;
  }

  config->readyPosture = vector_t::Zero(modelInfo.armDim);
  loadData::loadEigenMatrix(taskFile, "readyPosture.q", config->readyPosture);
  config->baseTrackingQ = matrix_t::Zero(3, 3);
  loadData::loadEigenMatrix(taskFile, "baseTrackingCost.Q", config->baseTrackingQ);
  config->readyPostureQ = matrix_t::Zero(modelInfo.armDim, modelInfo.armDim);
  loadData::loadEigenMatrix(taskFile, "readyPostureCost.Q", config->readyPostureQ);
  if (!config->readyPosture.allFinite() || !config->baseTrackingQ.allFinite() ||
      !config->readyPostureQ.allFinite()) {
    throw std::invalid_argument("Ready posture and phase cost matrices must be finite.");
  }
  if (!config->baseTrackingQ.isApprox(config->baseTrackingQ.transpose()) ||
      !config->readyPostureQ.isApprox(config->readyPostureQ.transpose())) {
    throw std::invalid_argument("Phase cost matrices must be symmetric.");
  }
  if (Eigen::SelfAdjointEigenSolver<matrix_t>(config->baseTrackingQ).eigenvalues().minCoeff() < -1e-10 ||
      Eigen::SelfAdjointEigenSolver<matrix_t>(config->readyPostureQ).eigenvalues().minCoeff() < -1e-10) {
    throw std::invalid_argument("Phase cost matrices must be positive semidefinite.");
  }

  config->approachWeights = loadPhaseWeights(
      pt, "phaseWeights.approach", PhaseWeights{1.0, 1.0, 0.0, 0.0});
  config->prepareWeights = loadPhaseWeights(
      pt, "phaseWeights.prepare", PhaseWeights{1.0, 1.0, 0.1, 0.1});
  config->manipulateWeights = loadPhaseWeights(
      pt, "phaseWeights.manipulate", PhaseWeights{0.2, 0.0, 1.0, 1.0});

  return config;
}

}  // namespace ocs2::mobile_manipulator
