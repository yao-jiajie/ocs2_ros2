#include "ocs2_mobile_manipulator/reference/ArmReferencePlanner.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <boost/math/tools/minima.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include "ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h"

namespace ocs2::mobile_manipulator {
namespace {
double progress(double t, double start, double duration) {
  return duration > 0.0 ? std::clamp((t - start) / duration, 0.0, 1.0) : 1.0;
}
double blend(double s) { return s*s*s*(10.0+s*(-15.0+6.0*s)); }
vector_t poseError(const Eigen::Isometry3d& actual, const Eigen::Isometry3d& goal) {
  vector_t error(6);
  error.head<3>() = goal.translation() - actual.translation();
  const Eigen::AngleAxisd rotation(goal.linear() * actual.linear().transpose());
  error.tail<3>() = rotation.angle() * rotation.axis();
  return error;
}
}

vector_t ArmReferenceTrajectory::position(scalar_t time) const {
  const double s = progress(time,startTime,duration);
  const double h = s-6*s*s*s+8*s*s*s*s-3*s*s*s*s*s;
  return start + blend(s)*(goal-start) + duration*h*initialVelocity;
}
vector_t ArmReferenceTrajectory::velocity(scalar_t time) const {
  if (duration <= 0.0 || time < startTime || time >= startTime+duration) return vector_t::Zero(start.size());
  const double s=progress(time,startTime,duration);
  return (30*s*s-60*s*s*s+30*s*s*s*s)/duration*(goal-start)
      +(1-18*s*s+32*s*s*s-15*s*s*s*s)*initialVelocity;
}
vector_t ArmReferenceTrajectory::acceleration(scalar_t time) const {
  if (duration <= 0.0 || time < startTime || time >= startTime+duration) return vector_t::Zero(start.size());
  const double s=progress(time,startTime,duration);
  return (60*s-180*s*s+120*s*s*s)/(duration*duration)*(goal-start)
      +(-36*s+96*s*s-60*s*s*s)/duration*initialVelocity;
}
scalar_t ArmReferenceTrajectory::projectTime(
    const vector_t& measured, scalar_t lowerTime, scalar_t upperTime) const {
  const double lower = std::clamp(lowerTime, startTime, startTime + duration);
  const double upper = std::clamp(upperTime, lower, startTime + duration);
  if (upper <= lower || !measured.allFinite() || measured.size() != start.size()) return lower;
  const auto distance = [&](double time) { return (position(time) - measured).squaredNorm(); };
  // Search only the reachable local interval. Initial velocity can bend the
  // quintic, so bracket the nearest sample before refining its minimum.
  const int count = std::max(1, static_cast<int>(std::ceil((upper - lower) / 0.02)));
  const double step = (upper - lower) / count;
  double bestTime = lower, bestDistance = distance(lower);
  for (int i = 1; i <= count; ++i) {
    const double time = lower + i * step;
    const double error = distance(time);
    if (error < bestDistance) { bestTime = time; bestDistance = error; }
  }
  const auto refined = boost::math::tools::brent_find_minima(distance,
      std::max(lower, bestTime - step), std::min(upper, bestTime + step), 24);
  return refined.second < bestDistance ? refined.first : bestTime;
}
Eigen::Isometry3d ArmReferenceTrajectory::endEffector(scalar_t time) const {
  return endEffector(time, 0);
}
Eigen::Isometry3d ArmReferenceTrajectory::endEffector(scalar_t time, size_t index) const {
  if (endEffectorReferences.empty()) throw std::logic_error("Joint-only trajectory has no EE reference");
  return endEffectorReferences.evaluate(time, index);
}

ArmReferencePlanner::ArmReferencePlanner(PinocchioInterface pinocchio,
    std::shared_ptr<const RobotTaskConfig> config):pinocchio_(std::move(pinocchio)),config_(std::move(config)) {
  lower_=pinocchio_.getModel().lowerPositionLimit.tail(config_->modelInfo.armDim);
  upper_=pinocchio_.getModel().upperPositionLimit.tail(config_->modelInfo.armDim);
  lower_.array()+=config_->armMotion.positionMargin;
  upper_.array()-=config_->armMotion.positionMargin;
}
Eigen::Isometry3d ArmReferencePlanner::forwardKinematics(const vector_t& state) const {
  return endEffectorPoses(state).front();
}
std::vector<Eigen::Isometry3d> ArmReferencePlanner::endEffectorPoses(const vector_t& state) const {
  if (state.size() != config_->modelInfo.stateDim || !state.allFinite()) {
    throw std::invalid_argument("FK requires a finite full robot state.");
  }
  auto pin=pinocchio_;
  MobileManipulatorPinocchioMapping mapping(config_->modelInfo);
  pinocchio::forwardKinematics(pin.getModel(),pin.getData(),mapping.getPinocchioJointPosition(state));
  pinocchio::updateFramePlacements(pin.getModel(),pin.getData());
  std::vector<Eigen::Isometry3d> poses;
  const size_t count = config_->dualArmMode ? 2 : 1;
  poses.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const auto& name = i == 0 ? config_->modelInfo.eeFrame : config_->modelInfo.eeFrame1;
    const auto id = pin.getModel().getFrameId(name);
    if (id >= pin.getModel().frames.size()) throw std::invalid_argument("Unknown end-effector frame: " + name);
    const auto& frame = pin.getData().oMf[id];
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = frame.translation();
    pose.linear() = frame.rotation();
    poses.push_back(pose);
  }
  return poses;
}
vector_t ArmReferencePlanner::nearestEquivalent(const vector_t& candidate, const vector_t& seed) const {
  if(candidate.size()!=lower_.size() || seed.size()!=lower_.size() || !candidate.allFinite()) return {};
  vector_t result=candidate;
  for(Eigen::Index i=0;i<result.size();++i) {
    const double k0=std::ceil((lower_(i)-candidate(i))/(2*M_PI));
    const double k1=std::floor((upper_(i)-candidate(i))/(2*M_PI));
    if(k0>k1) return {};
    result(i)+=2*M_PI*std::clamp(std::round((seed(i)-candidate(i))/(2*M_PI)),k0,k1);
  }
  return result;
}
vector_t ArmReferencePlanner::solveGoal(const Eigen::Vector3d& base,
    const Eigen::Isometry3d& target, const vector_t& seed, const vector_t& optimizerGoal) const {
  if (config_->dualArmMode) throw std::logic_error("Single-target IK cannot solve a dual-arm task.");
  vector_t state=vector_t::Zero(config_->modelInfo.stateDim);state.head<3>()=base;
  // A supplied IK is validated and its equivalent representation is selected once.
  if(optimizerGoal.size()) {
    vector_t goal=nearestEquivalent(optimizerGoal,seed);
    if(goal.size()==0) return {};
    state.tail(goal.size())=goal;
    if(poseError(forwardKinematics(state),target).norm()<1e-3) return goal;
    return {};
  }
  // Fixed-offset mode and ROS-independent fixtures have no upstream IK. Use
  // bounded deterministic seeds; never forward an unconverged result to MPC.
  auto pin=pinocchio_;
  MobileManipulatorPinocchioMapping mapping(config_->modelInfo);
  const auto frame=pin.getModel().getFrameId(config_->modelInfo.eeFrame);
  vector_t best;double bestDistance=1e100;
  for(int attempt=0;attempt<12;++attempt) {
    vector_t q=attempt==0?seed:config_->readyPosture;
    if(attempt>1) for(int i=0;i<q.size();++i) q(i)+=2.0*std::sin(double((attempt+1)*(i+3)));
    q=q.cwiseMax(lower_).cwiseMin(upper_);
    for(int iteration=0;iteration<180;++iteration) {
      state.tail(q.size())=q;
      const vector_t error=poseError(forwardKinematics(state),target);
      if(error.norm()<1e-5) {
        q=nearestEquivalent(q,seed);
        const double distance=(q-seed).squaredNorm();
        if(distance<bestDistance){bestDistance=distance;best=q;}
        break;
      }
      const vector_t position=mapping.getPinocchioJointPosition(state);
      pinocchio::computeJointJacobians(pin.getModel(),pin.getData(),position);
      pinocchio::updateFramePlacements(pin.getModel(),pin.getData());
      matrix_t full=matrix_t::Zero(6,pin.getModel().nv);
      pinocchio::getFrameJacobian(pin.getModel(),pin.getData(),frame,pinocchio::LOCAL_WORLD_ALIGNED,full);
      const matrix_t J=full.rightCols(q.size());
      vector_t step=J.transpose()*(J*J.transpose()+1e-4*matrix_t::Identity(6,6)).ldlt().solve(error);
      step*=std::min(1.0,0.2/std::max(1e-12,step.cwiseAbs().maxCoeff()));
      bool accepted=false;
      for(double alpha=1.0;alpha>=0.03125;alpha*=0.5) {
        vector_t trial=(q+alpha*step).cwiseMax(lower_).cwiseMin(upper_);
        state.tail(q.size())=trial;
        if(poseError(forwardKinematics(state),target).squaredNorm()<error.squaredNorm()) {q=trial;accepted=true;break;}
      }
      if(!accepted) break;
    }
  }
  return best;
}
vector_t ArmReferencePlanner::solveDualArmGoal(
    const Eigen::Vector3d& base, const Eigen::Isometry3d& leftTarget,
    const Eigen::Isometry3d& rightTarget, const vector_t& seed,
    const vector_t& optimizerGoal) const {
  if (!config_->dualArmMode) {
    throw std::logic_error("Dual-target IK requires a dual-arm task.");
  }
  if (!base.allFinite() || seed.size() != lower_.size() || !seed.allFinite() ||
      optimizerGoal.size() != lower_.size() || !optimizerGoal.allFinite()) {
    return {};
  }

  vector_t anchor = nearestEquivalent(optimizerGoal, seed);
  if (anchor.size() == 0) {
    return {};
  }
  vector_t q = anchor.cwiseMax(lower_).cwiseMin(upper_);
  vector_t state = vector_t::Zero(config_->modelInfo.stateDim);
  state.head<3>() = base;
  auto pin = pinocchio_;
  MobileManipulatorPinocchioMapping mapping(config_->modelInfo);
  const auto leftFrame = pin.getModel().getFrameId(config_->modelInfo.eeFrame);
  const auto rightFrame = pin.getModel().getFrameId(config_->modelInfo.eeFrame1);
  if (leftFrame >= pin.getModel().frames.size() || rightFrame >= pin.getModel().frames.size()) {
    return {};
  }

  constexpr scalar_t damping = 1e-5;
  constexpr scalar_t anchorWeight = 1e-4;
  const auto objective = [&](const vector_t& candidate, vector_t* errorOutput) {
    state.tail(candidate.size()) = candidate;
    const auto poses = endEffectorPoses(state);
    vector_t error(12);
    error.head<6>() = poseError(poses[0], leftTarget);
    error.tail<6>() = poseError(poses[1], rightTarget);
    if (errorOutput) {
      *errorOutput = error;
    }
    return error.squaredNorm() + anchorWeight * (candidate - anchor).squaredNorm();
  };

  for (int iteration = 0; iteration < 160; ++iteration) {
    vector_t error;
    const scalar_t currentObjective = objective(q, &error);
    if (error.head<6>().norm() < 1e-5 && error.tail<6>().norm() < 1e-5) {
      return nearestEquivalent(q, seed);
    }

    state.tail(q.size()) = q;
    const vector_t position = mapping.getPinocchioJointPosition(state);
    pinocchio::computeJointJacobians(pin.getModel(), pin.getData(), position);
    pinocchio::updateFramePlacements(pin.getModel(), pin.getData());
    matrix_t jacobian = matrix_t::Zero(12, q.size());
    matrix_t full = matrix_t::Zero(6, pin.getModel().nv);
    pinocchio::getFrameJacobian(pin.getModel(), pin.getData(), leftFrame,
                                pinocchio::LOCAL_WORLD_ALIGNED, full);
    jacobian.topRows<6>() = full.rightCols(q.size());
    full.setZero();
    pinocchio::getFrameJacobian(pin.getModel(), pin.getData(), rightFrame,
                                pinocchio::LOCAL_WORLD_ALIGNED, full);
    jacobian.bottomRows<6>() = full.rightCols(q.size());

    matrix_t normal = jacobian.transpose() * jacobian;
    normal.diagonal().array() += damping + anchorWeight;
    vector_t step = normal.ldlt().solve(
        jacobian.transpose() * error + anchorWeight * (anchor - q));
    if (!step.allFinite()) {
      return {};
    }
    step *= std::min(scalar_t{1.0}, scalar_t{0.2} /
        std::max(scalar_t{1e-12}, step.cwiseAbs().maxCoeff()));

    bool accepted = false;
    for (scalar_t alpha = 1.0; alpha >= 0.03125; alpha *= 0.5) {
      const vector_t trial = (q + alpha * step).cwiseMax(lower_).cwiseMin(upper_);
      if (objective(trial, nullptr) < currentObjective) {
        q = trial;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      break;
    }
  }

  vector_t error;
  objective(q, &error);
  if (error.head<6>().norm() < 1e-3 && error.tail<6>().norm() < 1e-3) {
    return nearestEquivalent(q, seed);
  }
  return {};
}
std::shared_ptr<const ArmReferenceTrajectory> ArmReferencePlanner::plan(
    scalar_t time,const vector_t& state,const vector_t& velocity,const vector_t& goal,
    const Eigen::Vector3d& baseGoal,bool includeEndEffector) const {
  auto trajectory=std::make_shared<ArmReferenceTrajectory>();
  trajectory->startTime=time;trajectory->start=config_->layout.getArmState(state);
  trajectory->initialVelocity=velocity;trajectory->goal=goal;
  if(goal.size()!=lower_.size() || velocity.size()!=goal.size() || !goal.allFinite() || !velocity.allFinite()) return nullptr;
  const auto& settings=config_->armMotion;
  trajectory->duration=std::max(0.5,1.875*(goal-trajectory->start).cwiseAbs().maxCoeff()/settings.referenceVelocity);
  bool valid=false;
  for(int attempt=0;attempt<20 && !valid;++attempt) {
    valid=true;
    for(int i=0;i<=400;++i) {
      const double t=time+trajectory->duration*i/400.0;
      const vector_t q=trajectory->position(t);
      const double allowedSpeed=std::max(settings.referenceVelocity,velocity.cwiseAbs().maxCoeff()+1e-6);
      if((q.array()<lower_.array()).any() || (q.array()>upper_.array()).any() ||
         trajectory->velocity(t).cwiseAbs().maxCoeff()>allowedSpeed+1e-6 ||
         trajectory->acceleration(t).cwiseAbs().maxCoeff()>settings.referenceAcceleration) {valid=false;break;}
    }
    if(!valid) trajectory->duration*=1.2;
  }
  if(!valid || trajectory->duration>settings.timeout) return nullptr;
  if(includeEndEffector) {
    const int count=std::max(2,int(std::ceil(trajectory->duration/0.02)));
    scalar_array_t sampleTimes;
    std::vector<EndEffectorPoseSamples> samples(config_->dualArmMode ? 2 : 1);
    samples.front().frame = config_->modelInfo.eeFrame;
    if (config_->dualArmMode) samples[1].frame = config_->modelInfo.eeFrame1;
    const Eigen::Vector3d initialBase=config_->layout.getBasePose(state);
    Eigen::Vector3d delta=baseGoal-initialBase;
    delta.z()=std::atan2(std::sin(delta.z()),std::cos(delta.z()));
    for(int i=0;i<=count;++i) {
      const double t=time+trajectory->duration*i/count;
      vector_t reference=state;
      reference.head<3>()=initialBase+blend(double(i)/count)*delta;
      reference.tail(goal.size())=trajectory->position(t);
      sampleTimes.push_back(t);
      const auto poses = endEffectorPoses(reference);
      for (size_t j = 0; j < poses.size(); ++j) samples[j].poses.push_back(poses[j]);
    }
    trajectory->endEffectorReferences = EndEffectorReference(std::move(sampleTimes), std::move(samples));
  }
  return trajectory;
}
}  // namespace ocs2::mobile_manipulator
