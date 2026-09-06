#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <ocs2_core/control/ControllerBase.h>
#include <ocs2_mpc/MrtObserver.h>

namespace ocs2::mobile_manipulator {

struct InputLimitDiagnostics {
  std::atomic<size_t> limitedEvaluations{0};
  std::atomic<size_t> rejectedEvaluations{0};
};

/** Velocity bounds plus a continuous position-boundary damper for qdot dynamics. */
struct JointInputLimits {
  vector_t lowerInput, upperInput, lowerPosition, upperPosition;
  Eigen::Index armStateOffset = 3;
  Eigen::Index armInputOffset = 2;
  scalar_t boundaryGain = 10.0;
  std::shared_ptr<InputLimitDiagnostics> diagnostics = std::make_shared<InputLimitDiagnostics>();

  vector_t limit(const vector_t& state, const vector_t& proposed) const {
    if (proposed.size()!=lowerInput.size() || proposed.size()!=upperInput.size() ||
        state.size()<armStateOffset+lowerPosition.size() || !state.allFinite() || !proposed.allFinite()) {
      ++diagnostics->rejectedEvaluations;
      return vector_t::Zero(lowerInput.size());
    }
    vector_t output=proposed.cwiseMax(lowerInput).cwiseMin(upperInput);
    for(Eigen::Index j=0;j<lowerPosition.size();++j) {
      const Eigen::Index k=armInputOffset+j;
      const double q=state(armStateOffset+j);
      const double lo=std::clamp(boundaryGain*(lowerPosition(j)-q),lowerInput(k),upperInput(k));
      const double hi=std::clamp(boundaryGain*(upperPosition(j)-q),lowerInput(k),upperInput(k));
      output(k)=std::clamp(output(k),lo,hi);
    }
    if(!output.isApprox(proposed,1e-10)) ++diagnostics->limitedEvaluations;
    return output;
  }
};

class JointInputLimitedController final : public ControllerBase {
 public:
  JointInputLimitedController(std::unique_ptr<ControllerBase> controller, JointInputLimits limits,
                             scalar_t startTime, scalar_t finalTime)
      :controller_(std::move(controller)),limits_(std::move(limits)),startTime_(startTime),finalTime_(finalTime) {}
  vector_t computeInput(scalar_t time,const vector_t& state) override {
    if(!controller_ || !std::isfinite(time) || time<startTime_-1e-6 || time>finalTime_+1e-6) {
      ++limits_.diagnostics->rejectedEvaluations;
      return vector_t::Zero(limits_.lowerInput.size());
    }
    return limits_.limit(state,controller_->computeInput(time,state));
  }
  vector_t rawInput(scalar_t time,const vector_t& state) const {
    return controller_->computeInput(time,state);
  }
  void concatenate(const ControllerBase* other,int index,int length) override {
    const auto* wrapped=dynamic_cast<const JointInputLimitedController*>(other);
    controller_->concatenate(wrapped?wrapped->controller_.get():other,index,length);
    if(wrapped) finalTime_=std::max(finalTime_,wrapped->finalTime_);
  }
  int size() const override {return controller_->size();}
  ControllerType getType() const override {return controller_->getType();}
  void clear() override {controller_->clear();}
  bool empty() const override {return controller_->empty();}
  JointInputLimitedController* clone() const override {
    return new JointInputLimitedController(std::unique_ptr<ControllerBase>(controller_->clone()),limits_,startTime_,finalTime_);
  }
  void display() const override {controller_->display();}
  scalar_array_t controllerEventTimes() const override {return controller_->controllerEventTimes();}
  void flatten(const scalar_array_t& times,const std::vector<std::vector<float>*>& data) const override {
    controller_->flatten(times,data);
  }
 private:
  std::unique_ptr<ControllerBase> controller_;
  JointInputLimits limits_;
  scalar_t startTime_,finalTime_;
};

class JointInputLimitMrtObserver final : public MrtObserver {
 public:
  explicit JointInputLimitMrtObserver(JointInputLimits limits):limits_(std::move(limits)) {}
  void modifyActiveSolution(const CommandData&,PrimalSolution& solution) override {apply(solution);}
  void modifyBufferedSolution(const CommandData&,PrimalSolution& solution) override {apply(solution);}
 private:
  void apply(PrimalSolution& solution) const {
    for(size_t i=0;i<solution.inputTrajectory_.size() && i<solution.stateTrajectory_.size();++i)
      solution.inputTrajectory_[i]=limits_.limit(solution.stateTrajectory_[i],solution.inputTrajectory_[i]);
    if(solution.controllerPtr_ && !solution.timeTrajectory_.empty() &&
       dynamic_cast<JointInputLimitedController*>(solution.controllerPtr_.get())==nullptr)
      solution.controllerPtr_=std::make_unique<JointInputLimitedController>(std::move(solution.controllerPtr_),
          limits_,solution.timeTrajectory_.front(),solution.timeTrajectory_.back());
  }
  JointInputLimits limits_;
};
}  // namespace ocs2::mobile_manipulator
