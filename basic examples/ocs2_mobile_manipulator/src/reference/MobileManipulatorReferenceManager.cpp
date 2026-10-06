#include "ocs2_mobile_manipulator/reference/MobileManipulatorReferenceManager.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "ocs2_mobile_manipulator/reference/YawReference.h"

namespace ocs2::mobile_manipulator {
namespace {

constexpr scalar_t kOptimizerRetryDelay = 0.1;

PhaseWeights interpolate(const PhaseWeights& from, const PhaseWeights& to, scalar_t progress) {
  const auto blend = [progress](scalar_t lhs, scalar_t rhs) {
    return (1.0 - progress) * lhs + progress * rhs;
  };
  return {blend(from.baseTracking, to.baseTracking),
          blend(from.readyPosture, to.readyPosture),
          blend(from.runningEndEffector, to.runningEndEffector),
          blend(from.finalEndEffector, to.finalEndEffector)};
}

scalar_t wrappedYawError(scalar_t lhs, scalar_t rhs) {
  return std::atan2(std::sin(lhs - rhs), std::cos(lhs - rhs));
}

bool sameTaskTarget(const vector_t& lhs, const vector_t& rhs, bool dualArm,
                    scalar_t tolerance = 1e-9) {
  const Eigen::Index expectedSize = dualArm ? 14 : 7;
  if (lhs.size() != expectedSize || rhs.size() != expectedSize ||
      !lhs.allFinite() || !rhs.allFinite()) {
    return false;
  }
  const size_t armCount = dualArm ? 2U : 1U;
  for (size_t arm = 0; arm < armCount; ++arm) {
    const Eigen::Index offset = 7 * arm;
    if (!lhs.segment<3>(offset).isApprox(rhs.segment<3>(offset), tolerance)) {
      return false;
    }
    Eigen::Quaterniond lhsOrientation(lhs.segment<4>(offset + 3));
    Eigen::Quaterniond rhsOrientation(rhs.segment<4>(offset + 3));
    if (lhsOrientation.norm() <= 1e-9 || rhsOrientation.norm() <= 1e-9) {
      return false;
    }
    lhsOrientation.normalize();
    rhsOrientation.normalize();
    if (std::min((lhsOrientation.coeffs() - rhsOrientation.coeffs()).norm(),
                 (lhsOrientation.coeffs() + rhsOrientation.coeffs()).norm()) > tolerance) {
      return false;
    }
  }
  return true;
}

/**
 * Keep target quaternions on one continuous hemisphere.  Quaternion distance
 * used by the OCS2 end-effector cost is sign-sensitive, while q and -q are the
 * same physical orientation.  Marker feedback can legally switch that sign,
 * especially near a 180 degree rotation.
 */
void canonicalizeTargetQuaternions(TargetTrajectories& trajectories, bool dualArm,
                                   const vector_t* previousTarget) {
  const Eigen::Index expectedSize = dualArm ? 14 : 7;
  const Eigen::Index offsets[] = {3, 10};
  const size_t armCount = dualArm ? 2U : 1U;

  Eigen::Quaterniond previous[2];
  bool havePrevious[2] = {false, false};
  if (previousTarget != nullptr && previousTarget->size() == expectedSize) {
    for (size_t arm = 0; arm < armCount; ++arm) {
      const Eigen::Index offset = offsets[arm];
      Eigen::Quaterniond q(previousTarget->segment<4>(offset));
      if (q.norm() > 1e-9 && q.coeffs().allFinite()) {
        previous[arm] = q.normalized();
        havePrevious[arm] = true;
      }
    }
  }

  for (auto& target : trajectories.stateTrajectory) {
    if (target.size() != expectedSize) {
      // parseTaskTarget() reports the dimensional error with the usual message.
      continue;
    }
    for (size_t arm = 0; arm < armCount; ++arm) {
      const Eigen::Index offset = offsets[arm];
      Eigen::Quaterniond q(target.segment<4>(offset));
      if (q.norm() <= 1e-9 || !q.coeffs().allFinite()) {
        continue;
      }
      q.normalize();
      if (havePrevious[arm]) {
        if (q.coeffs().dot(previous[arm].coeffs()) < 0.0) {
          q.coeffs() *= -1.0;
        }
      } else if (q.w() < 0.0) {
        q.coeffs() *= -1.0;
      }
      target.segment<4>(offset) = q.coeffs();
      previous[arm] = q;
      havePrevious[arm] = true;
    }
  }
}

}  // namespace

MobileManipulatorReferenceManager::MobileManipulatorReferenceManager(
    std::shared_ptr<const RobotTaskConfig> config)
    : config_(std::move(config)),
      baseReferenceGenerator_(config_->basePlacement),
      readyPosturePlanner_(config_->readyPosture),
      phaseManager_(config_->phaseManager),
      snapshotStore_(std::make_shared<ReferenceSnapshotStore>(ReferenceSnapshot{})),
      selectedReadyPosture_(config_->readyPosture) {
  ReferenceSnapshot initial;
  initial.readyPosture = readyPosturePlanner_.plan();
  initial.weights = config_->approachWeights;
  snapshotStore_->publish(std::move(initial));
}

void MobileManipulatorReferenceManager::setTargetTrajectories(
    const TargetTrajectories& targetTrajectories) {
  ReferenceManager::setTargetTrajectories(targetTrajectories);
  if (!targetTrajectories.empty()) {
    std::lock_guard<std::mutex> lock(targetSubmissionMutex_);
    latestTargetSubmission_ = TargetSubmission{
        ++nextTargetSubmissionId_, targetTrajectories.stateTrajectory.back()};
  }
}

void MobileManipulatorReferenceManager::setTargetTrajectories(
    TargetTrajectories&& targetTrajectories) {
  const std::optional<vector_t> terminalTarget = targetTrajectories.empty()
      ? std::nullopt
      : std::optional<vector_t>(targetTrajectories.stateTrajectory.back());
  ReferenceManager::setTargetTrajectories(std::move(targetTrajectories));
  if (terminalTarget.has_value()) {
    std::lock_guard<std::mutex> lock(targetSubmissionMutex_);
    latestTargetSubmission_ = TargetSubmission{
        ++nextTargetSubmissionId_, *terminalTarget};
  }
}

void MobileManipulatorReferenceManager::setBasePlacementOptimizer(
    std::shared_ptr<BasePlacementOptimizerInterface> optimizer) {
  optimizer_ = std::move(optimizer);
}

void MobileManipulatorReferenceManager::requestHold(
    std::string reason, vector_t expectedTarget) {
  if (reason.empty()) {
    reason = "EXTERNAL_HOLD_REQUEST";
  }
  {
    std::lock_guard<std::mutex> lock(holdMutex_);
    holdRequest_ = HoldRequest{std::move(reason), std::move(expectedTarget)};
  }
}

MobileManipulatorTarget MobileManipulatorReferenceManager::parseTaskTarget(
    const vector_t& target, bool dualArm) {
  const Eigen::Index expectedSize = dualArm ? 14 : 7;
  if (target.size() != expectedSize || !target.allFinite()) {
    throw std::invalid_argument("End-effector task target must be a finite 7D/14D pose vector.");
  }

  const auto poseFromSegment = [&target](Eigen::Index offset) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = target.segment<3>(offset);
    Eigen::Quaterniond orientation;
    orientation.coeffs() = target.segment<4>(offset + 3);
    if (orientation.norm() < 1e-9) {
      throw std::invalid_argument("End-effector target quaternion has zero norm.");
    }
    orientation.normalize();
    pose.linear() = orientation.toRotationMatrix();
    return pose;
  };

  MobileManipulatorTarget result;
  result.dualArm = dualArm;
  result.leftEe = poseFromSegment(0);
  if (dualArm) {
    result.rightEe = poseFromSegment(7);
  }
  return result;
}

PhaseWeights MobileManipulatorReferenceManager::weightsFor(Phase phase) const {
  switch (phase) {
    case Phase::APPROACH: return config_->approachWeights;
    case Phase::PREPARE: return config_->prepareWeights;
    case Phase::MANIPULATE: return config_->manipulateWeights;
  }
  return config_->approachWeights;
}

PhaseWeights MobileManipulatorReferenceManager::interpolatedWeights(const PhaseInfo& phaseInfo) const {
  return interpolate(weightsFor(phaseInfo.previousPhase), weightsFor(phaseInfo.phase), phaseInfo.progress);
}

void MobileManipulatorReferenceManager::modifyReferences(
    scalar_t initTime, scalar_t finalTime, const vector_t& initState,
    TargetTrajectories& targetTrajectories, ModeSchedule&) {
  std::optional<HoldRequest> holdRequest;
  {
    std::lock_guard<std::mutex> lock(holdMutex_);
    if (holdRequest_) {
      holdRequest = std::move(holdRequest_);
      holdRequest_.reset();
    }
  }
  if (holdRequest) {
    const bool targetWasReplaced = holdRequest->expectedTarget.size() != 0 &&
        !targetTrajectories.empty() &&
        !sameTaskTarget(targetTrajectories.stateTrajectory.back(),
                        holdRequest->expectedTarget, config_->dualArmMode);
    if (targetWasReplaced) {
      holdRequest.reset();
    }
  }
  if (holdRequest) {
    {
      std::lock_guard<std::mutex> lock(optimizerMutex_);
      ++optimizerRequestId_;
      optimizerResult_.reset();
      optimizerRequestInFlight_ = false;
      optimizerActiveRequestId_ = 0;
    }
    optimizerRequestStartTime_.reset();
    optimizerRetryTime_.reset();
    pendingOptimizerRequest_ = false;
    pendingTargetTrajectories_.reset();
    pendingReadyTarget_.reset();
    config_->basePlacement.optimizerOverride->clear();
    if (!targetTrajectories.empty()) {
      rejectedTarget_ = targetTrajectories.stateTrajectory.back();
    }
    publishFailure(initTime, finalTime, initState, holdRequest->reason);
    return;
  }
  if (targetTrajectories.empty()) {
    return;
  }

  // Normalize the incoming target before comparing it with the active target.
  // This prevents an equivalent quaternion sign change from resetting the
  // phase machine and from reversing the orientation-error gradient.
  canonicalizeTargetQuaternions(
      targetTrajectories, config_->dualArmMode,
      lastTerminalTarget_.has_value() ? &*lastTerminalTarget_ : nullptr);

  const auto sameTarget = [this](const vector_t& lhs, const vector_t& rhs) {
    return sameTaskTarget(lhs, rhs, config_->dualArmMode);
  };

  bool newTargetSubmission = false;
  {
    std::lock_guard<std::mutex> lock(targetSubmissionMutex_);
    if (latestTargetSubmission_.has_value() &&
        latestTargetSubmission_->id != handledTargetSubmissionId_ &&
        sameTarget(latestTargetSubmission_->terminalTarget,
                   targetTrajectories.stateTrajectory.back())) {
      handledTargetSubmissionId_ = latestTargetSubmission_->id;
      newTargetSubmission = true;
    }
  }

  const vector_t measuredArm = config_->layout.getArmState(initState);
  vector_t measuredVelocity = vector_t::Zero(measuredArm.size());
  scalar_t armDt = 0.0;
  if (previousArmTime_ && previousArmState_ && initTime > *previousArmTime_) {
    armDt = initTime - *previousArmTime_;
    measuredVelocity = (measuredArm - *previousArmState_) / armDt;
  }
  previousArmTime_ = initTime;
  previousArmState_ = measuredArm;
  bool retryRejectedTarget = false;
  if (armPlanner_ && rejectedTarget_ && sameTarget(*rejectedTarget_, targetTrajectories.stateTrajectory.back())) {
    if (!newTargetSubmission) {
      publishFailure(initTime, finalTime, initState, failureReason_);
      return;
    }
    retryRejectedTarget = true;
    rejectedTarget_.reset();
    taskFailed_ = false;
    failureReason_.clear();
  }

  bool forceNewReference = retryRejectedTarget;
  bool fallback = false;
  std::string fallbackReason;

  if (config_->basePlacement.mode == BasePlacementMode::OPTIMIZER) {
    const vector_t incomingTerminalTarget = targetTrajectories.stateTrajectory.back();
    const bool matchesApplied = !retryRejectedTarget && lastTerminalTarget_.has_value() &&
                                sameTarget(*lastTerminalTarget_, incomingTerminalTarget);
    const bool matchesPending = pendingTargetTrajectories_.has_value() &&
        sameTarget(pendingTargetTrajectories_->stateTrajectory.back(), incomingTerminalTarget);

    // A target different from both the active and pending targets supersedes any old request.
    // Requests are serialized so a replacement target cannot be rejected merely because
    // the Action server is still finishing the superseded search.
    if ((!pendingTargetTrajectories_.has_value() && !matchesApplied) ||
        (pendingTargetTrajectories_.has_value() && !matchesApplied && !matchesPending)) {
      const bool supersedesPendingRequest = pendingTargetTrajectories_.has_value();
      optimizerArmGoal_.resize(0);
      pendingTargetTrajectories_ = targetTrajectories;
      pendingOptimizerRequest_ = true;
      optimizerRequestStartTime_ = initTime;
      optimizerRetryTime_ = initTime;
      if (supersedesPendingRequest) {
        std::lock_guard<std::mutex> lock(optimizerMutex_);
        ++optimizerRequestId_;
        optimizerResult_.reset();
      }
    }

    bool dispatchOptimizerRequest = false;
    {
      std::lock_guard<std::mutex> lock(optimizerMutex_);
      dispatchOptimizerRequest = pendingOptimizerRequest_ && !optimizerRequestInFlight_ &&
          (!optimizerRetryTime_.has_value() || initTime >= *optimizerRetryTime_);
    }
    if (dispatchOptimizerRequest) {
      MobileManipulatorTarget requestTarget = parseTaskTarget(
          pendingTargetTrajectories_->stateTrajectory.back(), config_->dualArmMode);
      requestTarget.currentBasePose = config_->layout.getBasePose(initState);
      if (armPlanner_) {
        requestTarget.armJointNames = config_->modelInfo.dofNames;
        requestTarget.armSeed = measuredArm;
      }
      size_t requestId;
      {
        std::lock_guard<std::mutex> lock(optimizerMutex_);
        requestId = ++optimizerRequestId_;
        optimizerResult_.reset();
        optimizerRequestInFlight_ = true;
        optimizerActiveRequestId_ = requestId;
      }

      std::string rejectionReason;
      const bool accepted = optimizer_ && optimizer_->request(
          requestTarget,
          [this, requestId](OptimizedBasePlacement result) {
            std::lock_guard<std::mutex> lock(optimizerMutex_);
            if (requestId == optimizerActiveRequestId_) {
              optimizerRequestInFlight_ = false;
              optimizerActiveRequestId_ = 0;
            }
            if (requestId == optimizerRequestId_) {
              optimizerResult_ = std::move(result);
            }
          },
          rejectionReason);

      if (accepted) {
        pendingOptimizerRequest_ = false;
        optimizerRetryTime_.reset();
        std::cerr << "[MobileManipulatorReferenceManager] event=optimizer_request"
                  << " request_id=" << requestId
                  << " ee_target=[" << requestTarget.leftEe.translation().transpose() << ']'
                  << (requestTarget.dualArm ? " dual_arm=true" : " dual_arm=false")
                  << std::endl;
      } else {
        {
          std::lock_guard<std::mutex> lock(optimizerMutex_);
          if (requestId == optimizerActiveRequestId_) {
            optimizerRequestInFlight_ = false;
            optimizerActiveRequestId_ = 0;
          }
        }
        optimizerRequestStartTime_.reset();
        optimizerRetryTime_.reset();
        pendingOptimizerRequest_ = false;
        fallbackReason = optimizer_ ? rejectionReason : "ACTION_CLIENT_NOT_CONFIGURED";
        const vector_t rejectedTerminalTarget = pendingTargetTrajectories_->stateTrajectory.back();
        pendingTargetTrajectories_.reset();
        config_->basePlacement.optimizerOverride->clear();
        if (config_->dualArmMode) {
          rejectedTarget_ = rejectedTerminalTarget;
          publishFailure(initTime, finalTime, initState, fallbackReason);
          return;
        }
        fallback = true;
        forceNewReference = true;
        // A request rejection means the asynchronous service could not be
        // used (for example it is not configured or not ready). Preserve the
        // legacy fixed-offset path in that case. An explicit optimizer result
        // such as NO_VALID_CANDIDATES is handled below and remains a hard
        // failure, so an unreachable target is never chased by a fallback.
      }
    }

    if (pendingTargetTrajectories_.has_value()) {
      std::optional<OptimizedBasePlacement> completed;
      {
        std::lock_guard<std::mutex> lock(optimizerMutex_);
        if (optimizerResult_.has_value()) {
          completed = std::move(optimizerResult_);
          optimizerResult_.reset();
        }
      }

      if (completed.has_value() && !completed->success &&
          completed->errorReason == "GOAL_REJECTED") {
        pendingOptimizerRequest_ = true;
        optimizerRetryTime_ = initTime + kOptimizerRetryDelay;
        std::cerr << "[MobileManipulatorReferenceManager] event=optimizer_retry"
                  << " reason=GOAL_REJECTED"
                  << " retry_time=" << *optimizerRetryTime_ << std::endl;
      } else if (completed.has_value()) {
        optimizerRequestStartTime_.reset();
        optimizerRetryTime_.reset();
        pendingOptimizerRequest_ = false;
        targetTrajectories = *pendingTargetTrajectories_;
        pendingTargetTrajectories_.reset();
        forceNewReference = true;
        if (completed->success && completed->basePose.allFinite()) {
          if (armPlanner_ && completed->armGoal.size()) {
            const auto& names = config_->modelInfo.dofNames;
            const auto mapNamedPosture = [&](const vector_t& values, vector_t& mapped) {
              if (completed->armJointNames.size() != names.size() || values.size() != names.size()) {
                return false;
              }
              mapped.resize(names.size());
              for (size_t i = 0; i < names.size(); ++i) {
                const auto it = std::find(completed->armJointNames.begin(),
                                          completed->armJointNames.end(), names[i]);
                if (it == completed->armJointNames.end() ||
                    std::count(completed->armJointNames.begin(),
                               completed->armJointNames.end(), names[i]) != 1) {
                  return false;
                }
                mapped(i) = values(it - completed->armJointNames.begin());
              }
              return mapped.allFinite();
            };
            if (!mapNamedPosture(completed->armGoal, optimizerArmGoal_)) {
              rejectedTarget_ = targetTrajectories.stateTrajectory.back();
              publishFailure(initTime, finalTime, initState, "INVALID_IK_JOINT_NAMES");
              return;
            }
            if (config_->dualArmMode) {
              if (!mapNamedPosture(completed->preparationPosture, selectedReadyPosture_)) {
                rejectedTarget_ = targetTrajectories.stateTrajectory.back();
                publishFailure(initTime, finalTime, initState,
                               "INVALID_PREPARATION_POSTURE");
                return;
              }
            } else {
              selectedReadyPosture_ = config_->readyPosture;
            }
          } else if (config_->dualArmMode) {
            rejectedTarget_ = targetTrajectories.stateTrajectory.back();
            publishFailure(initTime, finalTime, initState, "MISSING_DUAL_ARM_IK_RESULT");
            return;
          }
          config_->basePlacement.optimizerOverride->set(completed->basePose);
          std::cerr << "[MobileManipulatorReferenceManager] event=optimizer_result"
                    << " success=true base_pose=[" << completed->basePose.transpose() << ']'
                    << " radial_distance=" << completed->radialDistance;
          if (config_->dualArmMode) {
            std::cerr << " quality=" << completed->quality
                      << " estimated_motion_time=" << completed->estimatedMotionTime
                      << " torso_hypothesis=" << completed->torsoHypothesis;
          } else {
            std::cerr << " manipulability=" << completed->manipulability
                      << " composite_score=" << completed->compositeScore;
          }
          std::cerr << " fallback=false" << std::endl;
        } else {
          fallback = true;
          fallbackReason = completed->errorReason.empty() ?
              "INVALID_OPTIMIZER_RESULT" : completed->errorReason;
          config_->basePlacement.optimizerOverride->clear();
          if (armPlanner_) {
            rejectedTarget_ = targetTrajectories.stateTrajectory.back();
            publishFailure(initTime, finalTime, initState, fallbackReason);
            return;
          }
        }
      }

      if (pendingTargetTrajectories_.has_value() &&
          optimizerRequestStartTime_.has_value() &&
          (initTime < *optimizerRequestStartTime_ ||
           initTime - *optimizerRequestStartTime_ >
               config_->basePlacement.optimizerResultTimeout)) {
        {
          std::lock_guard<std::mutex> lock(optimizerMutex_);
          ++optimizerRequestId_;
          optimizerResult_.reset();
          optimizerRequestInFlight_ = false;
          optimizerActiveRequestId_ = 0;
        }
        targetTrajectories = *pendingTargetTrajectories_;
        rejectedTarget_ = targetTrajectories.stateTrajectory.back();
        pendingTargetTrajectories_.reset();
        pendingReadyTarget_.reset();
        optimizerRequestStartTime_.reset();
        optimizerRetryTime_.reset();
        pendingOptimizerRequest_ = false;
        config_->basePlacement.optimizerOverride->clear();
        publishFailure(initTime, finalTime, initState, "OPTIMIZER_RESULT_TIMEOUT");
        return;
      } else if (pendingTargetTrajectories_.has_value() &&
                 lastAppliedTargetTrajectories_.has_value()) {
        // Do not expose the new EE target to OCS2 until its base reference is ready.
        targetTrajectories = *lastAppliedTargetTrajectories_;
        return;
      } else if (pendingTargetTrajectories_.has_value()) {
        // There is no older reference during startup. Do not expose the new task
        // to the controller with a provisional fixed-offset placement: that would
        // start APPROACH and then cause a discontinuous reference/phase reset when
        // the optimizer result arrives. Publish a zero-task hold snapshot at the
        // measured base pose until the asynchronous result is consumed.
        const Eigen::Vector3d currentBasePose = config_->layout.getBasePose(initState);
        const MobileManipulatorTarget pendingTaskTarget = parseTaskTarget(
            pendingTargetTrajectories_->stateTrajectory.back(), config_->dualArmMode);

        // The optimizer result is needed only for the final arm IK/base pose.
        // Start the independent ready motion while that result is pending so
        // APPROACH does not leave the arm idle behind a moving platform.
        const vector_t pendingTerminal = pendingTargetTrajectories_->stateTrajectory.back();
        if (armPlanner_ && (!pendingReadyTarget_.has_value() ||
                            !sameTarget(*pendingReadyTarget_, pendingTerminal))) {
          armTrajectory_ = armPlanner_->plan(initTime, initState, measuredVelocity,
                                             config_->readyPosture, currentBasePose, false);
          armReferenceTime_ = initTime;
          armExecutedTime_ = initTime;
          armReferenceUpdateTime_ = initTime;
          armPauseDuration_ = 0.0;
          pendingReadyTarget_ = pendingTerminal;
        }

        ReferenceSnapshot holdSnapshot = *snapshotStore_->get();
        holdSnapshot.phase = Phase::APPROACH;
        holdSnapshot.phaseProgress = 0.0;
        holdSnapshot.baseReferenceProgress = 0.0;
        holdSnapshot.currentTime = initTime;
        holdSnapshot.horizonFinalTime = finalTime;
        holdSnapshot.phaseEntryTime = initTime;
        holdSnapshot.prepareMotionStartTime.reset();
        holdSnapshot.generation = ++generation_;
        holdSnapshot.baseReference = currentBasePose;
        holdSnapshot.baseHoldPose = currentBasePose;
        holdSnapshot.taskTarget = pendingTaskTarget;

        // Keep the base at its measured pose while the optimizer is pending,
        // but continue the independent ready-posture objective for the arm.
        const PhaseWeights holdWeights{0.0, armPlanner_ ? 6.0 : 0.0, 0.0, 0.0};
        holdSnapshot.weights = holdWeights;

        BaseReferenceSchedule holdBaseSchedule;
        holdBaseSchedule.phase = Phase::APPROACH;
        holdBaseSchedule.frozenReference = currentBasePose;
        holdBaseSchedule.approachPose = currentBasePose;
        holdBaseSchedule.manipulationPose = currentBasePose;
        holdBaseSchedule.prepareStartPose = currentBasePose;
        holdSnapshot.baseReferenceSchedule = std::move(holdBaseSchedule);

        TaskWeightSchedule holdWeightSchedule;
        holdWeightSchedule.phase = Phase::APPROACH;
        holdWeightSchedule.frozenWeights = holdWeights;
        holdSnapshot.taskWeightSchedule = std::move(holdWeightSchedule);
        holdSnapshot.armTrajectory = armTrajectory_;
        holdSnapshot.armReferenceTime = armReferenceTime_;
        holdSnapshot.armExecutedTime = armExecutedTime_;
        holdSnapshot.armReferenceLeadMax = config_->armMotion.referenceLeadMax;
        holdSnapshot.armExecutionRatio = 1.0;
        holdSnapshot.armPaused = false;
        snapshotStore_->publish(std::move(holdSnapshot));
        return;
      }
    }
  } else {
    config_->basePlacement.optimizerOverride->clear();
  }

  const vector_t terminalTarget = targetTrajectories.stateTrajectory.back();
  const bool newTask = forceNewReference || !lastTerminalTarget_.has_value() ||
                       !sameTarget(*lastTerminalTarget_, terminalTarget);
  MobileManipulatorTarget taskTarget = parseTaskTarget(terminalTarget, config_->dualArmMode);

  if (fallback) {
    std::cerr << "[MobileManipulatorReferenceManager] event=optimizer_fallback"
              << " reason=" << fallbackReason
              << " mode=fixed_offset" << std::endl;
  }

  const Eigen::Vector3d currentBasePose = config_->layout.getBasePose(initState);
  taskTarget.currentBasePose = currentBasePose;
  if (newTask || !baseReference_.has_value()) {
    // Freeze the current-pose-aware approach waypoint together with the newly
    // accepted manipulation pose. It must not move on later solver cycles.
    baseReference_ = baseReferenceGenerator_.generate(taskTarget, currentBasePose);

    lastTerminalTarget_ = terminalTarget;
    pendingReadyTarget_.reset();
    lastAppliedTargetTrajectories_ = targetTrajectories;
    lastStatusLogTime_.reset();
    if (armPlanner_) {
      rejectedTarget_.reset(); taskFailed_=false; failureReason_.clear();
      armPauseDuration_=0.0;
      armReferenceTime_=initTime;
      armExecutedTime_=initTime;
      armReferenceUpdateTime_=initTime;
      armGoal_ = config_->dualArmMode
          ? armPlanner_->solveDualArmGoal(baseReference_->manipulationPose(),
                                          taskTarget.leftEe, taskTarget.rightEe,
                                          selectedReadyPosture_, optimizerArmGoal_)
          : armPlanner_->solveGoal(baseReference_->manipulationPose(), taskTarget.leftEe,
                                   config_->readyPosture, optimizerArmGoal_);
      if(armGoal_.size()==0) {
        rejectedTarget_=terminalTarget;
        publishFailure(initTime,finalTime,initState,"NO_CONTINUOUS_ARM_IK");return;
      }
      armTrajectory_=armPlanner_->plan(initTime,initState,measuredVelocity,selectedReadyPosture_,
                                      currentBasePose,false);
      if(!armTrajectory_) {
        rejectedTarget_=terminalTarget;
        publishFailure(initTime,finalTime,initState,"INVALID_PREPARE_ARM_TRAJECTORY");return;
      }
    }
  }

  const Eigen::Vector3d approachPose = baseReference_->approachPose();
  const Eigen::Vector3d manipulationPose = baseReference_->manipulationPose();

  const bool armReady = !armPlanner_ || (armTrajectory_ &&
      armReferenceTime_ >= armTrajectory_->startTime+armTrajectory_->duration &&
      (measuredArm-selectedReadyPosture_).cwiseAbs().maxCoeff() < config_->armMotion.preparePositionTolerance &&
      measuredVelocity.cwiseAbs().maxCoeff() < config_->armMotion.prepareVelocityTolerance);
  const Phase previousPhase=phaseManager_.info().phase;
  const PhaseInfo phaseInfo = phaseManager_.update(
      initTime, initState, config_->layout, approachPose, manipulationPose, newTask, armReady);
  if(armPlanner_ && phaseInfo.phase==Phase::MANIPULATE && previousPhase!=Phase::MANIPULATE) {
    armTrajectory_=armPlanner_->plan(initTime,initState,measuredVelocity,armGoal_,manipulationPose,true);
    armPauseDuration_=0.0;
    armReferenceTime_=initTime;
    armExecutedTime_=initTime;
    armReferenceUpdateTime_=initTime;
    if(!armTrajectory_) {
      rejectedTarget_=terminalTarget;
      publishFailure(initTime,finalTime,initState,"INVALID_MANIPULATE_ARM_TRAJECTORY");return;
    }
    std::cerr << "[MobileManipulatorReferenceManager] event=arm_trajectory duration="
              << armTrajectory_->duration << " goal=[" << armGoal_.transpose() << "]" << std::endl;
  }
  bool armPaused=false;
  scalar_t armExecutionRatio = 1.0;
  if(armPlanner_ && armTrajectory_) {
    const double error=(measuredArm-armTrajectory_->position(armReferenceTime_)).cwiseAbs().maxCoeff();
    // A small base residual is expected while the arm is manipulating.  The
    // old 0.12 m gate froze the arm during normal Ridgeback settling and was
    // observed as a mid-flip stall in RViz.  Only a clearly lost base hold is
    // allowed to pause the arm trajectory.
    const double baseError =
        (currentBasePose.head<2>()-manipulationPose.head<2>()).norm();
    const bool baseUnsettled = phaseInfo.phase==Phase::MANIPULATE && baseError>0.30;
    // Execution-ratio modulation is for the final MANIPULATE motion.  The
    // PREPARE ready trajectory must not be slowed merely because its initial
    // error is large by construction.
    if (phaseInfo.phase==Phase::MANIPULATE && !baseUnsettled &&
        error > config_->armMotion.trackingErrorSoft) {
      const double span = config_->armMotion.trackingErrorHard -
                          config_->armMotion.trackingErrorSoft;
      armExecutionRatio = std::clamp(
          (config_->armMotion.trackingErrorHard - error) / span,
          config_->armMotion.executionRatioMin, scalar_t{1.0});
    }
    // Reaching the ratio floor is a slowdown, not a hold command.
    armPaused = baseUnsettled;
    const scalar_t referenceDt = armReferenceUpdateTime_.has_value()
        ? std::max(scalar_t{0.0}, initTime - *armReferenceUpdateTime_)
        : scalar_t{0.0};
    armReferenceUpdateTime_ = initTime;
    const scalar_t endTime = armTrajectory_->startTime + armTrajectory_->duration;
    if (phaseInfo.phase == Phase::MANIPULATE) {
      const bool measuredAtGoal =
          (measuredArm - armTrajectory_->goal).cwiseAbs().maxCoeff() <
              config_->armMotion.preparePositionTolerance &&
          measuredVelocity.cwiseAbs().maxCoeff() <
              config_->armMotion.prepareVelocityTolerance;
      armExecutedTime_ = measuredAtGoal
          ? endTime
          : armTrajectory_->projectTime(
                measuredArm, armExecutedTime_,
                std::min(endTime,
                         armReferenceTime_ + config_->armMotion.referenceLeadMax));
    }
    if (referenceDt > 0.0) {
      const scalar_t proposed = armReferenceTime_ + (armPaused ? 0.0 : armExecutionRatio * referenceDt);
      const scalar_t limit = phaseInfo.phase == Phase::MANIPULATE
          ? armExecutedTime_ + config_->armMotion.referenceLeadMax : endTime;
      armReferenceTime_ = std::min(endTime,
          std::max(armReferenceTime_, std::min(proposed, limit)));
      if (baseUnsettled) armPauseDuration_ += referenceDt;
      else armPauseDuration_=0.0;
    } else {
      armPauseDuration_=0.0;
    }

    // Preserve the selected path across holds; replanning resets its progress.
    if(armPauseDuration_>config_->armMotion.timeout ||
       initTime-armTrajectory_->startTime>armTrajectory_->duration+config_->armMotion.timeout) {
      const bool trajectorySettled = armReferenceTime_ >= endTime - 1e-9 &&
          (measuredArm-armTrajectory_->goal).cwiseAbs().maxCoeff() <
              config_->armMotion.preparePositionTolerance &&
          measuredVelocity.cwiseAbs().maxCoeff() < config_->armMotion.prepareVelocityTolerance;
      if(!trajectorySettled) {
        rejectedTarget_=terminalTarget;
        publishFailure(initTime,finalTime,initState,"ARM_TRACKING_TIMEOUT");return;
      }
    }
  }

  const Phase previousPublishedPhase = snapshotStore_->get()->phase;
  const scalar_t approachPositionError =
      (currentBasePose.head<2>() - approachPose.head<2>()).norm();
  const scalar_t manipulationPositionError =
      (currentBasePose.head<2>() - manipulationPose.head<2>()).norm();
  const scalar_t manipulationYawError =
      std::abs(wrappedYawError(currentBasePose.z(), manipulationPose.z()));
  const scalar_t readyPostureError =
      (config_->layout.getArmState(initState) - selectedReadyPosture_).norm();
  const bool horizonScheduling =
      config_->phaseManager.predictionHorizonScheduling;
  BaseReferenceSchedule baseSchedule;
  baseSchedule.predictionHorizonScheduling = horizonScheduling;
  baseSchedule.phase = phaseInfo.phase;
  baseSchedule.approachPose = approachPose;
  baseSchedule.manipulationPose = manipulationPose;
  baseSchedule.prepareStartPose = approachPose;
  baseSchedule.referenceProgress = phaseInfo.baseReferenceProgress;
  baseSchedule.yawTransitionStarted = phaseInfo.yawTransitionStarted;
  baseSchedule.yawTransitionStartTime = phaseInfo.yawTransitionStartTime;
  baseSchedule.yawTransitionTime = config_->phaseManager.yawTransitionTime;
  baseSchedule.prepareMotionStartTime = phaseInfo.prepareMotionStartTime;
  baseSchedule.prepareTransitionTime = config_->phaseManager.prepareTransitionTime;
  baseSchedule.lineOfSightYaw = config_->basePlacement.lineOfSightYaw;
  baseSchedule.prepareLosYaw = approachPose.z();
  if (phaseInfo.yawTransitionStartYaw.has_value()) {
    baseSchedule.prepareStartPose.z() = *phaseInfo.yawTransitionStartYaw;
  } else if (phaseInfo.phase == Phase::PREPARE && baseSchedule.lineOfSightYaw) {
    // Refresh the heading from the measured pose on every solver generation.
    // The resulting scalar is then immutable over that prediction horizon.
    const auto prepareYaw = computeYawReference(
        Phase::APPROACH, true, currentBasePose, manipulationPose,
        manipulationPose, approachPose.z(),
        config_->phaseManager.manipulationDistance,
        config_->basePlacement.yawAlignmentDistance,
        config_->basePlacement.allowReverseApproach);
    baseSchedule.prepareLosYaw = prepareYaw.activeYaw;
  }
  baseSchedule.manipulationDistance = config_->phaseManager.manipulationDistance;
  baseSchedule.yawAlignmentDistance = config_->basePlacement.yawAlignmentDistance;

  Eigen::Vector3d activeBaseReference;
  YawReferenceResult yawReference;
  if (phaseInfo.phase == Phase::PREPARE) {
    // Evaluate the immutable state-aware PREPARE schedule once at the current
    // state.  The schedule itself is then reused for all future prediction
    // query times without wall-clock position advancement.
    baseSchedule.predictionHorizonScheduling = true;
    activeBaseReference = baseSchedule.evaluate(initTime);
    baseSchedule.frozenReference = activeBaseReference;
    baseSchedule.predictionHorizonScheduling = horizonScheduling;

    yawReference.losYaw = baseSchedule.prepareLosYaw;
    yawReference.manipulationYaw = manipulationPose.z();
    yawReference.activeYaw = activeBaseReference.z();
    yawReference.blend = 0.0;
    if (phaseInfo.yawTransitionStarted && phaseInfo.yawTransitionStartTime.has_value()) {
      const scalar_t yawProgress = config_->phaseManager.yawTransitionTime <= 0.0
          ? scalar_t{1.0}
          : std::clamp(
                (initTime - *phaseInfo.yawTransitionStartTime) /
                    config_->phaseManager.yawTransitionTime,
                scalar_t{0.0}, scalar_t{1.0});
      yawReference.blend = yawProgress * yawProgress * (3.0 - 2.0 * yawProgress);
    }
  } else {
    activeBaseReference = phaseInfo.phase == Phase::APPROACH ? approachPose : manipulationPose;
    yawReference = computeYawReference(
        phaseInfo.phase, config_->basePlacement.lineOfSightYaw,
        currentBasePose, approachPose, manipulationPose, activeBaseReference.z(),
        config_->phaseManager.manipulationDistance,
        config_->basePlacement.yawAlignmentDistance,
        config_->basePlacement.allowReverseApproach);
    activeBaseReference.z() = yawReference.activeYaw;
    baseSchedule.frozenReference = activeBaseReference;
  }
  scalar_t translationRelease = 1.0;
  if (!config_->basePlacement.allowReverseApproach && phaseInfo.phase != Phase::MANIPULATE) {
    const scalar_t yawError =
        std::abs(wrappedYawError(currentBasePose.z(), activeBaseReference.z()));
    scalar_t releaseProgress = std::clamp(
        (config_->basePlacement.approachYawTolerance - yawError) /
            config_->basePlacement.approachYawReleaseBand,
        scalar_t{0.0}, scalar_t{1.0});
    if (releaseProgress <= 1e-12) {
      releaseProgress = 0.0;
    } else if (releaseProgress >= 1.0 - 1e-12) {
      releaseProgress = 1.0;
    }
    translationRelease = releaseProgress * releaseProgress * (3.0 - 2.0 * releaseProgress);
    activeBaseReference.head<2>() = currentBasePose.head<2>() +
        translationRelease * (activeBaseReference.head<2>() - currentBasePose.head<2>());
  }
  if (translationRelease < 1.0) {
    baseSchedule.frozenReference = activeBaseReference;
    baseSchedule.predictionHorizonScheduling = false;
  }
  const scalar_t yawBlendRaw = yawReference.blend;
  const scalar_t yawBlend = yawBlendRaw;

  TaskWeightSchedule weightSchedule;
  weightSchedule.predictionHorizonScheduling = horizonScheduling;
  weightSchedule.phase = phaseInfo.phase;
  weightSchedule.phaseEntryTime = phaseInfo.phaseEntryTime;
  weightSchedule.frozenWeights = interpolatedWeights(phaseInfo);
  weightSchedule.approachWeights = config_->approachWeights;
  weightSchedule.prepareWeights = config_->prepareWeights;
  weightSchedule.manipulateWeights = config_->manipulateWeights;
  weightSchedule.prepareMotionStartTime = phaseInfo.prepareMotionStartTime;
  weightSchedule.prepareTransitionTime = config_->phaseManager.prepareTransitionTime;
  weightSchedule.priorityTransitionTime = config_->phaseManager.transitionTime;

  const PhaseWeights activeWeights = horizonScheduling
      ? weightSchedule.evaluate(initTime)
      : weightSchedule.frozenWeights;
  const scalar_t activeBasePositionError =
      (currentBasePose.head<2>() - activeBaseReference.head<2>()).norm();
  const scalar_t activeBaseYawError =
      std::abs(wrappedYawError(currentBasePose.z(), activeBaseReference.z()));

  if (newTask) {
    std::cerr << "[MobileManipulatorReferenceManager] event=new_task"
              << " time=" << initTime
              << " phase=" << toString(phaseInfo.phase)
              << " approach_pose=[" << approachPose.transpose() << ']'
              << " manipulation_pose=[" << manipulationPose.transpose() << ']'
              << " active_base_reference=[" << activeBaseReference.transpose() << ']'
              << " ee_target=[" << taskTarget.leftEe.translation().transpose() << ']'
              << std::endl;
  } else if (phaseInfo.phase != previousPublishedPhase) {
    std::cerr << "[MobileManipulatorReferenceManager] event=phase_transition"
              << " time=" << initTime
              << " from=" << toString(previousPublishedPhase)
              << " to=" << toString(phaseInfo.phase)
              << " approach_position_error=" << approachPositionError
              << " manipulation_position_error=" << manipulationPositionError
              << " manipulation_yaw_error=" << manipulationYawError
              << " active_base_reference=[" << activeBaseReference.transpose() << ']'
              << " ready_posture_error=" << readyPostureError
              << std::endl;
  }

  constexpr scalar_t statusLogPeriod = 1.0;
  const bool emitStatusLog =
      !lastStatusLogTime_.has_value() || initTime < *lastStatusLogTime_ ||
      initTime - *lastStatusLogTime_ >= statusLogPeriod;
  if (emitStatusLog) {
    std::cerr << "[MobileManipulatorReferenceManager] event=phase_status"
              << " time=" << initTime
              << " phase=" << toString(phaseInfo.phase)
              << " progress=" << phaseInfo.progress
              << " base_reference_progress=" << phaseInfo.baseReferenceProgress
              << " along_track_progress=" << phaseInfo.alongTrackProgress
              << " yaw_transition_started=" << std::boolalpha
              << phaseInfo.yawTransitionStarted << std::noboolalpha
              << " yaw_transition_start_time="
              << (phaseInfo.yawTransitionStartTime.has_value()
                      ? std::to_string(*phaseInfo.yawTransitionStartTime)
                      : std::string("none"))
              << " base_pose=[" << currentBasePose.transpose() << ']'
              << " approach_pose=[" << approachPose.transpose() << ']'
              << " manipulation_pose=[" << manipulationPose.transpose() << ']'
              << " active_base_reference=[" << activeBaseReference.transpose() << ']'
              << " approach_position_error=" << approachPositionError
              << " manipulation_position_error=" << manipulationPositionError
              << " manipulation_yaw_error=" << manipulationYawError
              << " active_base_position_error=" << activeBasePositionError
              << " active_base_yaw_error=" << activeBaseYawError
              << " translation_release=" << translationRelease
              << " los_yaw=" << yawReference.losYaw
              << " manipulation_yaw=" << yawReference.manipulationYaw
              << " yaw_blend_raw=" << yawBlendRaw
              << " yaw_blend=" << yawBlend
              << " active_yaw_reference=" << activeBaseReference.z()
              << " yaw_alignment_distance="
              << config_->basePlacement.yawAlignmentDistance
              << " ready_posture_error=" << readyPostureError
              << " arm_tracking_error="
              << ((armPlanner_ && armTrajectory_)
                      ? (measuredArm - armTrajectory_->position(armReferenceTime_))
                            .cwiseAbs().maxCoeff()
                      : 0.0)
              << " arm_execution_ratio=" << armExecutionRatio
              << " arm_reference_time=" << armReferenceTime_
              << " arm_executed_time=" << armExecutedTime_
              << " arm_reference_lead=" << (armReferenceTime_ - armExecutedTime_)
              << " arm_clock_lag=" << (initTime - armReferenceTime_)
              << " arm_paused=" << std::boolalpha << armPaused << std::noboolalpha
              << " arm_pause_duration=" << armPauseDuration_
              << std::endl;

    const scalar_t midTime = initTime + 0.5 * (finalTime - initTime);
    const Eigen::Vector3d baseReferenceNow = horizonScheduling
        ? baseSchedule.evaluate(initTime) : activeBaseReference;
    const Eigen::Vector3d baseReferenceMid = horizonScheduling
        ? baseSchedule.evaluate(midTime) : activeBaseReference;
    const Eigen::Vector3d baseReferenceEnd = horizonScheduling
        ? baseSchedule.evaluate(finalTime) : activeBaseReference;
    const PhaseWeights weightsNow = horizonScheduling
        ? weightSchedule.evaluate(initTime) : activeWeights;
    const PhaseWeights weightsMid = horizonScheduling
        ? weightSchedule.evaluate(midTime) : activeWeights;
    const PhaseWeights weightsEnd = horizonScheduling
        ? weightSchedule.evaluate(finalTime) : activeWeights;
    const auto printWeights = [](const PhaseWeights& weights) {
      std::ostringstream stream;
      stream << '[' << weights.baseTracking << ' ' << weights.readyPosture
             << ' ' << weights.runningEndEffector << ' '
             << weights.finalEndEffector << ']';
      return stream.str();
    };
    std::cerr << "[MobileManipulatorReferenceManager] event=prediction_schedule"
              << " generation=" << generation_ + 1
              << " phase=" << toString(phaseInfo.phase)
              << " enabled=" << std::boolalpha << horizonScheduling << std::noboolalpha
              << " current_time=" << initTime
              << " mid_time=" << midTime
              << " final_time=" << finalTime
              << " base_ref_now=[" << baseReferenceNow.transpose() << ']'
              << " base_ref_mid=[" << baseReferenceMid.transpose() << ']'
              << " base_ref_end=[" << baseReferenceEnd.transpose() << ']'
              << " weights_now=" << printWeights(weightsNow)
              << " weights_mid=" << printWeights(weightsMid)
              << " weights_end=" << printWeights(weightsEnd)
              << std::endl;
    lastStatusLogTime_ = initTime;
  }

  ReferenceSnapshot snapshot;
  snapshot.phase = phaseInfo.phase;
  snapshot.phaseProgress = phaseInfo.progress;
  snapshot.baseReferenceProgress = phaseInfo.baseReferenceProgress;
  snapshot.alongTrackProgress = phaseInfo.alongTrackProgress;
  snapshot.yawTransitionStarted = phaseInfo.yawTransitionStarted;
  snapshot.yawTransitionStartTime = phaseInfo.yawTransitionStartTime;
  snapshot.currentTime = initTime;
  snapshot.horizonFinalTime = finalTime;
  snapshot.phaseEntryTime = phaseInfo.phaseEntryTime;
  snapshot.prepareMotionStartTime = phaseInfo.prepareMotionStartTime;
  snapshot.generation = ++generation_;
  snapshot.baseReference = activeBaseReference;
  snapshot.baseHoldPose = manipulationPose;
  snapshot.readyPosture = selectedReadyPosture_;
  snapshot.armTrajectory = armTrajectory_;
  snapshot.armReferenceTime = armReferenceTime_;
  snapshot.armExecutedTime = armExecutedTime_;
  snapshot.armReferenceLeadMax = config_->armMotion.referenceLeadMax;
  snapshot.armExecutionRatio = armExecutionRatio;
  snapshot.armPaused = armPaused;
  snapshot.taskTarget = taskTarget;
  snapshot.weights = activeWeights;
  snapshot.baseReferenceSchedule = std::move(baseSchedule);
  snapshot.taskWeightSchedule = std::move(weightSchedule);
  snapshotStore_->publish(std::move(snapshot));
}

void MobileManipulatorReferenceManager::publishFailure(
    scalar_t time, scalar_t finalTime, const vector_t& state, const std::string& reason) {
  if(!taskFailed_ || failureReason_!=reason)
    std::cerr << "[MobileManipulatorReferenceManager] event=task_rejected reason=" << reason << std::endl;
  taskFailed_=true; failureReason_=reason;
  ReferenceSnapshot hold;
  hold.currentTime=time;hold.horizonFinalTime=finalTime;hold.generation=++generation_;
  hold.baseReference=config_->layout.getBasePose(state);hold.baseHoldPose=hold.baseReference;
  hold.readyPosture=config_->layout.getArmState(state);
  hold.weights={1.0,1.0,0.0,0.0};hold.taskFailed=true;hold.failureReason=reason;
  if(rejectedTarget_) hold.taskTarget=parseTaskTarget(*rejectedTarget_,config_->dualArmMode);
  // Latch the first measured hold state; following it every cycle would allow drift.
  const auto previous=snapshotStore_->get();
  if(previous->taskFailed) {hold.baseReference=previous->baseReference;hold.baseHoldPose=previous->baseHoldPose;hold.readyPosture=previous->readyPosture;}
  snapshotStore_->publish(std::move(hold));
}

}  // namespace ocs2::mobile_manipulator
