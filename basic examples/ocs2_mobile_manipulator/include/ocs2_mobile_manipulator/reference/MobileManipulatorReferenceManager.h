#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include <ocs2_oc/synchronized_module/ReferenceManager.h>

#include "ocs2_mobile_manipulator/reference/BaseReferenceGenerator.h"
#include "ocs2_mobile_manipulator/reference/BasePlacementOptimizerInterface.h"
#include "ocs2_mobile_manipulator/reference/PhaseManager.h"
#include "ocs2_mobile_manipulator/reference/ReadyPosturePlanner.h"

namespace ocs2::mobile_manipulator {

class MobileManipulatorReferenceManager final : public ReferenceManager {
 public:
  explicit MobileManipulatorReferenceManager(std::shared_ptr<const RobotTaskConfig> config);

  void setTargetTrajectories(const TargetTrajectories& targetTrajectories) override;
  void setTargetTrajectories(TargetTrajectories&& targetTrajectories) override;

  const std::shared_ptr<ReferenceSnapshotStore>& snapshotStore() const { return snapshotStore_; }
  std::shared_ptr<const ReferenceSnapshot> snapshot() const { return snapshotStore_->get(); }
  void setBasePlacementOptimizer(std::shared_ptr<BasePlacementOptimizerInterface> optimizer);
  void setArmReferencePlanner(std::shared_ptr<ArmReferencePlanner> planner) { armPlanner_ = std::move(planner); }
  void requestHold(std::string reason, vector_t expectedTarget = vector_t());

 private:
  void modifyReferences(scalar_t initTime, scalar_t finalTime, const vector_t& initState,
                        TargetTrajectories& targetTrajectories, ModeSchedule& modeSchedule) override;

  static MobileManipulatorTarget parseTaskTarget(const vector_t& target, bool dualArm);
  PhaseWeights weightsFor(Phase phase) const;
  PhaseWeights interpolatedWeights(const PhaseInfo& phaseInfo) const;
  std::shared_ptr<const RobotTaskConfig> config_;
  BaseReferenceGenerator baseReferenceGenerator_;
  ReadyPosturePlanner readyPosturePlanner_;
  PhaseManager phaseManager_;
  std::shared_ptr<ReferenceSnapshotStore> snapshotStore_;
  std::optional<vector_t> lastTerminalTarget_;
  std::optional<TargetTrajectories> lastAppliedTargetTrajectories_;
  std::optional<TargetTrajectories> pendingTargetTrajectories_;
  std::optional<scalar_t> lastStatusLogTime_;
  std::optional<BaseReference> baseReference_;
  std::shared_ptr<BasePlacementOptimizerInterface> optimizer_;
  std::mutex optimizerMutex_;
  std::optional<OptimizedBasePlacement> optimizerResult_;
  std::optional<scalar_t> optimizerRequestStartTime_;
  std::optional<scalar_t> optimizerRetryTime_;
  bool optimizerRequestInFlight_ = false;
  bool pendingOptimizerRequest_ = false;
  size_t optimizerActiveRequestId_ = 0;
  size_t optimizerRequestId_ = 0;
  struct TargetSubmission {
    size_t id = 0;
    vector_t terminalTarget;
  };
  std::mutex targetSubmissionMutex_;
  std::optional<TargetSubmission> latestTargetSubmission_;
  size_t nextTargetSubmissionId_ = 0;
  size_t handledTargetSubmissionId_ = 0;
  size_t generation_ = 0;
  std::shared_ptr<ArmReferencePlanner> armPlanner_;
  std::shared_ptr<const ArmReferenceTrajectory> armTrajectory_;
  vector_t armGoal_, optimizerArmGoal_;
  vector_t selectedReadyPosture_;
  std::optional<vector_t> previousArmState_;
  std::optional<scalar_t> previousArmTime_;
  scalar_t armReferenceTime_ = 0.0;
  scalar_t armExecutedTime_ = 0.0;
  std::optional<scalar_t> armReferenceUpdateTime_;
  scalar_t armPauseDuration_ = 0.0;
  bool taskFailed_ = false;
  std::string failureReason_;
  std::optional<vector_t> rejectedTarget_;
  std::optional<vector_t> pendingReadyTarget_;
  struct HoldRequest {
    std::string reason;
    vector_t expectedTarget;
  };
  std::mutex holdMutex_;
  std::optional<HoldRequest> holdRequest_;
  void publishFailure(scalar_t time, scalar_t finalTime, const vector_t& state, const std::string& reason);
};

}  // namespace ocs2::mobile_manipulator
