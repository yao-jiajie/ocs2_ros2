#include "ocs2_mobile_manipulator/reference/DualArmPlacementPlanner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <limits>
#include <set>
#include <stdexcept>
#include <boost/property_tree/info_parser.hpp>
#include <Eigen/SVD>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

namespace ocs2::mobile_manipulator {
namespace {
double wrap(double value) { return std::atan2(std::sin(value), std::cos(value)); }
Eigen::Isometry3d baseTransform(const Eigen::Vector3d& base) {
  auto transform = Eigen::Isometry3d::Identity();
  transform.translation() << base.x(), base.y(), 0.0;
  transform.linear() = Eigen::AngleAxisd(base.z(), Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return transform;
}
Eigen::Isometry3d pose(const pinocchio::SE3& frame) {
  auto result = Eigen::Isometry3d::Identity();
  result.translation() = frame.translation(); result.linear() = frame.rotation();
  return result;
}
vector_t error(const Eigen::Isometry3d& actual, const Eigen::Isometry3d& desired) {
  vector_t e(6);
  e.head<3>() = desired.translation() - actual.translation();
  const Eigen::AngleAxisd aa(desired.linear() * actual.linear().transpose());
  e.tail<3>() = aa.angle() * aa.axis();
  return e;
}
bool inSector(const Eigen::Isometry3d& frame, const std::array<Eigen::Isometry3d, 2>& targets,
              const DualArmPlacementSettings& settings) {
  for (const auto& target : targets) {
    const Eigen::Vector3d local = frame.inverse() * target.translation();
    if (local.x() < settings.frontMinX || std::abs(std::atan2(local.y(), local.x())) > settings.frontHalfAngle) return false;
  }
  return true;
}
std::vector<size_t> resolve(const std::vector<std::string>& names, const ManipulatorModelInfo& info) {
  std::vector<size_t> indices;
  for (const auto& name : names) {
    const auto it = std::find(info.dofNames.begin(), info.dofNames.end(), name);
    if (it == info.dofNames.end()) throw std::invalid_argument("Unknown joint: " + name);
    indices.push_back(it - info.dofNames.begin());
  }
  return indices;
}
double moveTime(const Eigen::Vector3d& from, const Eigen::Vector3d& to, const DualArmPlacementSettings& settings) {
  const double distance = (to.head<2>() - from.head<2>()).norm();
  if (distance < 1e-9) return std::abs(wrap(to.z() - from.z())) / settings.yawSpeed;
  const double direction = std::atan2(to.y() - from.y(), to.x() - from.x());
  const auto travel = [&](double heading, double speed) {
    return distance / speed + (std::abs(wrap(heading - from.z())) + std::abs(wrap(to.z() - heading))) / settings.yawSpeed;
  };
  double time = travel(direction, settings.forwardSpeed);
  if (settings.reverseSpeed > 0.0) time = std::min(time, travel(wrap(direction + M_PI), settings.reverseSpeed));
  return time;
}
}  // namespace

DualArmPlacementSettings loadDualArmPlacementSettings(const std::string& path, const ManipulatorModelInfo& info) {
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(path, pt);
  DualArmPlacementSettings s;
  const auto names = [&](const std::string& key) {
    std::vector<std::string> values;
    for (const auto& entry : pt.get_child(key)) values.push_back(entry.second.get_value<std::string>());
    return values;
  };
  s.torsoFrame = pt.get<std::string>("torsoFrame");
  s.sharedJoints = names("sharedJoints"); s.headJoints = names("headJoints");
  s.armJoints = {names("leftArmJoints"), names("rightArmJoints")};
  s.preparationPosture = vector_t::Zero(info.armDim);
  std::set<std::string> postureNames;
  for (const auto& entry : pt.get_child("preparationPosture")) {
    if (!postureNames.insert(entry.first).second) throw std::invalid_argument("Duplicate preparation joint: " + entry.first);
    s.preparationPosture(resolve({entry.first}, info).front()) = entry.second.get_value<double>();
  }
  if (postureNames.size() != info.armDim) throw std::invalid_argument("Preparation posture must name every joint.");
  for (const auto& h : pt.get_child("torsoHypotheses")) {
    TorsoHypothesis hypothesis{h.first, vector_t::Zero(s.sharedJoints.size())};
    if (h.second.size() != s.sharedJoints.size()) throw std::invalid_argument("Incomplete torso hypothesis: " + h.first);
    std::set<std::string> seen;
    for (const auto& value : h.second) {
      const auto it = std::find(s.sharedJoints.begin(), s.sharedJoints.end(), value.first);
      if (it == s.sharedJoints.end() || !seen.insert(value.first).second) throw std::invalid_argument("Invalid torso joint: " + value.first);
      hypothesis.position(it - s.sharedJoints.begin()) = value.second.get_value<double>();
    }
    s.torsoHypotheses.push_back(std::move(hypothesis));
  }
#define LOAD(name) s.name = pt.get<decltype(s.name)>(#name, s.name)
  LOAD(radiusMin); LOAD(radiusMax); LOAD(radiusStep); LOAD(nominalRadius); LOAD(angularSamples);
  LOAD(currentSideHalfAngle);
  LOAD(adaptiveRadius); LOAD(initialRings); LOAD(minFeasibleCandidates); LOAD(maxCandidates); LOAD(timeout);
  LOAD(frontMinX); LOAD(frontHalfAngle); LOAD(maxArmReach); LOAD(positionTolerance); LOAD(orientationTolerance);
  LOAD(orientationLengthScale); LOAD(ikIterations); LOAD(ikSeeds); LOAD(qualityLoss);
  LOAD(forwardSpeed); LOAD(reverseSpeed); LOAD(yawSpeed);
#undef LOAD
  s.yawOffsets.clear();
  for (const auto& entry : pt.get_child("yawOffsets")) s.yawOffsets.push_back(entry.second.get_value<double>());
  return s;
}

DualArmPlacementPlanner::DualArmPlacementPlanner(PinocchioInterface pinocchio,
    std::shared_ptr<const RobotTaskConfig> config, DualArmPlacementSettings settings)
    : pinocchio_(std::move(pinocchio)), config_(std::move(config)), settings_(std::move(settings)),
      referencePlanner_(pinocchio_, config_) {
  const auto& info = config_->modelInfo;
  const auto& model = pinocchio_.getModel();
  if (!config_->dualArmMode || info.armDim != 21 || info.stateDim != 24 || info.inputDim != 23 ||
      info.manipulatorModelType != ManipulatorModelType::WheelBasedMobileManipulator || model.nq != 24 || model.nv != 24)
    throw std::invalid_argument("GRWV placement requires the wheel-based 21-joint dual-arm model.");
  shared_ = resolve(settings_.sharedJoints, info); head_ = resolve(settings_.headJoints, info);
  arms_ = {resolve(settings_.armJoints[0], info), resolve(settings_.armJoints[1], info)};
  std::set<size_t> used;
  for (const auto& group : {shared_, head_, arms_[0], arms_[1]})
    for (auto index : group) if (!used.insert(index).second) throw std::invalid_argument("Joint groups overlap.");
  if (shared_.size() != 5 || head_.size() != 2 || arms_[0].size() != 7 || arms_[1].size() != 7 || used.size() != 21)
    throw std::invalid_argument("Expected 5 shared, 2 head and two disjoint 7-joint arms.");
  torso_ = model.getFrameId(settings_.torsoFrame);
  tools_ = {model.getFrameId(info.eeFrame), model.getFrameId(info.eeFrame1)};
  for (size_t id : {torso_, tools_[0], tools_[1]})
    if (id >= model.frames.size()) throw std::invalid_argument("Missing torso/tool frame.");
  for (size_t hand = 0; hand < 2; ++hand) {
    std::set<size_t> actual;
    auto joint = model.frames[tools_[hand]].parentJoint;
    const auto torsoJoint = model.frames[torso_].parentJoint;
    while (joint != 0 && joint != torsoJoint) {
      if (model.joints[joint].nq() != 1 || model.joints[joint].nv() != 1)
        throw std::invalid_argument("Arm chains must have scalar bounded revolute joints.");
      actual.insert(model.joints[joint].idx_q() - 3);
      shoulders_[hand] = joint;
      joint = model.parents[joint];
    }
    if (joint != torsoJoint || actual != std::set<size_t>(arms_[hand].begin(), arms_[hand].end()))
      throw std::invalid_argument("Configured arm group does not match its torso-to-tool chain.");
  }
  std::set<size_t> actualShared;
  for (auto joint = model.frames[torso_].parentJoint; joint != 0; joint = model.parents[joint]) {
    if (model.joints[joint].idx_q() < 3) break;
    if (model.joints[joint].nq() != 1 || model.joints[joint].nv() != 1)
      throw std::invalid_argument("Shared torso joints must have scalar positions and velocities.");
    actualShared.insert(model.joints[joint].idx_q() - 3);
  }
  if (actualShared != std::set<size_t>(shared_.begin(), shared_.end()))
    throw std::invalid_argument("Shared joint group must match the base-to-torso chain.");
  const auto& s = settings_;
  for (double value : {s.radiusMin, s.radiusMax, s.radiusStep, s.nominalRadius, s.timeout, s.frontMinX,
       s.frontHalfAngle, s.maxArmReach, s.positionTolerance, s.orientationTolerance, s.orientationLengthScale,
       s.forwardSpeed, s.yawSpeed, s.currentSideHalfAngle})
    if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("Placement settings must be finite and positive.");
  if (s.radiusMin > s.radiusMax || s.nominalRadius < s.radiusMin || s.nominalRadius > s.radiusMax ||
      (s.radiusMax - s.radiusMin) / s.radiusStep > 1000 || s.angularSamples == 0 || s.angularSamples > 360 ||
      s.maxCandidates == 0 || s.maxCandidates > 100000 || s.initialRings == 0 || s.minFeasibleCandidates == 0 ||
      s.ikIterations == 0 || s.ikIterations > 1000 || s.ikSeeds == 0 || s.ikSeeds > 16 ||
      s.yawOffsets.empty() || s.yawOffsets.size() > 31 || s.frontHalfAngle >= M_PI / 2 ||
      s.currentSideHalfAngle > M_PI ||
      !std::isfinite(s.qualityLoss) || s.qualityLoss < 0.0 || s.qualityLoss > 1.0 ||
      !std::isfinite(s.reverseSpeed) || s.reverseSpeed < 0.0 || s.torsoHypotheses.empty() || s.torsoHypotheses.size() > 32)
    throw std::invalid_argument("Invalid bounded placement search settings.");
  std::set<double> yawOffsets;
  for (double yaw : s.yawOffsets)
    if (!std::isfinite(yaw) || std::abs(yaw) >= M_PI / 2 || !yawOffsets.insert(yaw).second)
      throw std::invalid_argument("Yaw offsets must be unique and within the front hemisphere.");
  const auto validPosture = [&](const vector_t& q) {
    return q.size() == 21 && q.allFinite() && (q.array() >= referencePlanner_.lowerBound().array()).all() &&
           (q.array() <= referencePlanner_.upperBound().array()).all();
  };
  if (!validPosture(s.preparationPosture)) throw std::invalid_argument("Preparation posture violates joint margins.");
  std::set<std::string> hypothesisNames;
  for (const auto& h : s.torsoHypotheses) {
    if (h.name.empty() || !hypothesisNames.insert(h.name).second || h.position.size() != 5 || !h.position.allFinite())
      throw std::invalid_argument("Invalid torso hypothesis.");
    vector_t q = s.preparationPosture;
    for (size_t j = 0; j < shared_.size(); ++j) q(shared_[j]) = h.position(j);
    if (!validPosture(q)) throw std::invalid_argument("Torso hypothesis violates joint margins: " + h.name);
  }
}

vector_t DualArmPlacementPlanner::validateRequest(const DualArmPlacementRequest& request) const {
  if (!request.currentBase.allFinite()) throw std::invalid_argument("Current base must be finite.");
  for (const auto& target : request.targets) {
    if (!target.matrix().allFinite() || !(target.linear().transpose() * target.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
        std::abs(target.linear().determinant() - 1.0) > 1e-6 ||
        !target.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-9))
      throw std::invalid_argument("Targets must be finite SE(3) poses.");
  }
  if (request.jointNames.size() != 21 || request.jointPositions.size() != 21 || !request.jointPositions.allFinite() ||
      std::set<std::string>(request.jointNames.begin(), request.jointNames.end()).size() != 21)
    throw std::invalid_argument("Current state must contain each of the 21 joints exactly once.");
  const auto indices = resolve(request.jointNames, config_->modelInfo);
  vector_t q(21);
  for (size_t j = 0; j < indices.size(); ++j) q(indices[j]) = request.jointPositions(j);
  const auto& model = pinocchio_.getModel();
  if ((q.array() < model.lowerPositionLimit.tail(21).array() - 1e-9).any() ||
      (q.array() > model.upperPositionLimit.tail(21).array() + 1e-9).any())
    throw std::invalid_argument("Observed joints violate URDF position limits.");
  return q;
}

bool DualArmPlacementPlanner::targetsInFront(const Eigen::Vector3d& base, const vector_t& joints,
    const std::array<Eigen::Isometry3d, 2>& targets) const {
  if (joints.size() != 21 || !joints.allFinite() || !base.allFinite()) return false;
  for (const auto& target : targets) if (!target.matrix().allFinite()) return false;
  if (!inSector(baseTransform(base), targets, settings_)) return false;
  auto pin = pinocchio_;
  vector_t q(24); q << base, joints;
  pinocchio::forwardKinematics(pin.getModel(), pin.getData(), q);
  pinocchio::updateFramePlacements(pin.getModel(), pin.getData());
  return inSector(pose(pin.getData().oMf[torso_]), targets, settings_);
}

DualArmPlacementResult DualArmPlacementPlanner::search(const DualArmPlacementRequest& request,
    Cancel canceled, Feedback feedback) const {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
  DualArmPlacementResult result;
  vector_t current;
  try { current = validateRequest(request); }
  catch (const std::invalid_argument& e) {
    result.status = DualPlacementStatus::INVALID_REQUEST; result.reason = e.what(); result.searchStop = "invalid_request";
    result.elapsedSeconds = elapsed(); return result;
  }
  const auto& s = settings_;
  const auto& lower = referencePlanner_.lowerBound(); const auto& upper = referencePlanner_.upperBound();
  auto pin = pinocchio_;
  const auto& model = pin.getModel(); auto& data = pin.getData();
  bool wasCanceled = false;
  const auto stop = [&] {
    if (canceled && canceled()) { wasCanceled = true; return true; }
    return elapsed() >= s.timeout;
  };
  auto fk = [&](const vector_t& state) {
    pinocchio::forwardKinematics(model, data, state);
    pinocchio::updateFramePlacements(model, data);
  };
  auto jacobian = [&](const vector_t& state, size_t hand) -> matrix_t {
    pinocchio::computeJointJacobians(model, data, state);
    pinocchio::updateFramePlacements(model, data);
    matrix_t full = matrix_t::Zero(6, model.nv);
    pinocchio::getFrameJacobian(model, data, tools_[hand], pinocchio::LOCAL_WORLD_ALIGNED, full);
    matrix_t J(6, 7);
    for (size_t j = 0; j < 7; ++j) J.col(j) = full.col(3 + arms_[hand][j]);
    J.bottomRows(3) *= s.orientationLengthScale;
    return J;
  };
  // Each chain gets deterministic seeds, with current-state distance and margin
  // deciding among converged branches. The other arm and shared joints stay fixed.
  const auto solveArm = [&](vector_t& state, const vector_t& preparation, size_t hand) {
    ++result.ikCalls;
    vector_t best; double bestCost = std::numeric_limits<double>::infinity();
    for (size_t seed = 0; seed < s.ikSeeds && !stop(); ++seed) {
      vector_t trial = state;
      for (size_t j = 0; j < 7; ++j) {
        const auto index = arms_[hand][j];
        const double value = seed == 0 ? current(index) : preparation(index) +
            (seed == 1 ? 0.0 : 0.5 * std::sin(double((seed + 1) * (j + 2))));
        trial(3 + index) = std::clamp(value, lower(index), upper(index));
      }
      for (size_t iteration = 0; iteration < s.ikIterations && !stop(); ++iteration) {
        fk(trial);
        vector_t e = error(pose(data.oMf[tools_[hand]]), request.targets[hand]);
        if (e.head(3).norm() <= s.positionTolerance && e.tail(3).norm() <= s.orientationTolerance) {
          double cost = 0.0;
          for (const auto index : arms_[hand]) {
            // Choose an equivalent revolute representation only inside actual limits.
            const double raw = trial(3 + index);
            const double kMin = std::ceil((lower(index) - raw) / (2 * M_PI));
            const double kMax = std::floor((upper(index) - raw) / (2 * M_PI));
            trial(3 + index) += 2 * M_PI * std::clamp(std::round((current(index) - raw) / (2 * M_PI)), kMin, kMax);
            const double margin = std::min(trial(3 + index) - lower(index), upper(index) - trial(3 + index));
            cost += std::pow(trial(3 + index) - current(index), 2) + 0.001 / (margin + 0.02);
          }
          if (cost < bestCost) { bestCost = cost; best = trial; }
          break;
        }
        const matrix_t J = jacobian(trial, hand);
        e.tail(3) *= s.orientationLengthScale;
        vector_t step = J.transpose() * (J * J.transpose() + 4e-4 * matrix_t::Identity(6, 6)).ldlt().solve(e);
        if (!step.allFinite()) break;
        step *= std::min(1.0, 0.15 / std::max(1e-12, step.cwiseAbs().maxCoeff()));
        bool accepted = false;
        for (double alpha = 1.0; alpha >= 0.03125; alpha *= 0.5) {
          vector_t candidate = trial;
          for (size_t j = 0; j < 7; ++j) {
            const auto index = arms_[hand][j];
            candidate(3 + index) = std::clamp(trial(3 + index) + alpha * step(j), lower(index), upper(index));
          }
          fk(candidate);
          vector_t nextError = error(pose(data.oMf[tools_[hand]]), request.targets[hand]);
          nextError.tail(3) *= s.orientationLengthScale;
          if (nextError.squaredNorm() < e.squaredNorm()) { trial = candidate; accepted = true; break; }
        }
        if (!accepted) break;
      }
    }
    if (best.size() == 0) return false;
    state = best; return true;
  };

  std::vector<double> radii;
  for (size_t i = 0; s.radiusMin + i * s.radiusStep < s.radiusMax - 1e-9; ++i) radii.push_back(s.radiusMin + i * s.radiusStep);
  radii.push_back(s.radiusMax);
  std::vector<size_t> order(radii.size()); std::iota(order.begin(), order.end(), 0);
  if (s.adaptiveRadius) std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return std::abs(radii[a] - s.nominalRadius) < std::abs(radii[b] - s.nominalRadius);
  });
  struct Candidate { DualArmPlacementResult value; size_t ring; };
  std::vector<Candidate> feasible;
  std::set<size_t> visited;
  const Eigen::Vector3d center = 0.5 * (request.targets[0].translation() + request.targets[1].translation());
  const double startAngle = (request.currentBase.head<2>() - center.head<2>()).norm() > 1e-9
      ? std::atan2(request.currentBase.y() - center.y(), request.currentBase.x() - center.x())
      : wrap(request.currentBase.z() + M_PI);
  result.searchStop = "configured_search_exhausted";
  bool finished = false;
  for (const auto ring : order) {
    if (stop() || result.candidatesEvaluated >= s.maxCandidates) break;
    result.evaluatedRadii.push_back(radii[ring]);
    for (size_t angleIndex = 0; angleIndex < s.angularSamples && !finished; ++angleIndex) {
      const double angle = startAngle + 2 * M_PI * angleIndex / s.angularSamples;
      for (const auto yawOffset : s.yawOffsets) {
        if (finished) break;
        const Eigen::Vector3d base(center.x() + radii[ring] * std::cos(angle), center.y() + radii[ring] * std::sin(angle),
                                   wrap(angle + M_PI + yawOffset));
        for (const auto& hypothesis : s.torsoHypotheses) {
          if (stop() || result.candidatesEvaluated >= s.maxCandidates) { finished = true; break; }
          ++result.candidatesEvaluated;
          if (std::abs(wrap(angle - startAngle)) > s.currentSideHalfAngle + 1e-12) continue;
          vector_t preparation = s.preparationPosture;
          for (size_t j = 0; j < shared_.size(); ++j) preparation(shared_[j]) = hypothesis.position(j);
          for (const auto index : head_) preparation(index) = current(index);
          if ((preparation.array() < lower.array()).any() || (preparation.array() > upper.array()).any() ||
              !targetsInFront(base, preparation, request.targets)) continue;
          vector_t state(24); state << base, preparation;
          fk(state);
          bool outOfReach = false;
          for (size_t hand = 0; hand < 2; ++hand)
            outOfReach |= (data.oMi[shoulders_[hand]].translation() - request.targets[hand].translation()).norm() > s.maxArmReach;
          if (outOfReach || !solveArm(state, preparation, 0) || !solveArm(state, preparation, 1) || stop()) continue;
          fk(state);
          Candidate candidate;
          auto& value = candidate.value;
          bool valid = true;
          for (size_t hand = 0; hand < 2; ++hand) {
            const auto e = error(pose(data.oMf[tools_[hand]]), request.targets[hand]);
            value.positionError[hand] = e.head(3).norm(); value.orientationError[hand] = e.tail(3).norm();
            valid &= value.positionError[hand] <= s.positionTolerance && value.orientationError[hand] <= s.orientationTolerance;
          }
          if (!valid || !targetsInFront(base, state.tail(21), request.targets)) continue;
          vector_t preparationState(24); preparationState << base, preparation;
          const auto path = referencePlanner_.plan(0.0, preparationState, vector_t::Zero(21), state.tail(21), base, true);
          if (!path || stop()) continue;
          // Reference planning checks actual quintic bounds/velocity/acceleration.
          // Front filtering concerns final operation geometry; no collision check.
          value.basePose = base; value.jointGoal = state.tail(21); value.preparationPosture = preparation;
          value.jointNames = config_->modelInfo.dofNames; value.torsoHypothesis = hypothesis.name;
          value.referenceDuration = path->duration;
          value.minJointMargin = std::min((value.jointGoal - lower).minCoeff(), (upper - value.jointGoal).minCoeff());
          double sigma = std::numeric_limits<double>::infinity();
          for (size_t hand = 0; hand < 2; ++hand) sigma = std::min(sigma, Eigen::JacobiSVD<matrix_t>(jacobian(state, hand)).singularValues().minCoeff());
          const double motion = (value.jointGoal - current).squaredNorm() / 21.0;
          value.quality = sigma * std::min(1.0, value.minJointMargin / 0.15) / (1.0 + motion);
          value.motionTime = moveTime(request.currentBase, base, s);
          candidate.ring = ring; feasible.push_back(std::move(candidate));
        }
      }
    }
    result.feasibleCandidates = feasible.size();
    if (feedback) feedback(result.candidatesEvaluated, result.feasibleCandidates, radii[ring]);
    if (finished || stop()) break;
    visited.insert(ring);
    if (s.adaptiveRadius && visited.size() >= s.initialRings && feasible.size() >= s.minFeasibleCandidates) {
      const auto best = std::max_element(feasible.begin(), feasible.end(), [](const auto& a, const auto& b) { return a.value.quality < b.value.quality; });
      const bool frontier = (best->ring > 0 && !visited.count(best->ring - 1)) ||
                            (best->ring + 1 < radii.size() && !visited.count(best->ring + 1));
      if (!frontier && visited.size() < radii.size()) { result.searchStop = "adaptive_quality_satisfied"; break; }
    }
  }
  result.searchComplete = visited.size() == radii.size();
  if (wasCanceled) { result.status = DualPlacementStatus::CANCELED; result.searchStop = "canceled"; }
  else if (!result.searchComplete && elapsed() >= s.timeout) result.searchStop = "time_budget";
  else if (!result.searchComplete && result.candidatesEvaluated >= s.maxCandidates) result.searchStop = "candidate_budget";
  if (!wasCanceled && !feasible.empty()) {
    const auto bestQuality = std::max_element(feasible.begin(), feasible.end(), [](const auto& a, const auto& b) { return a.value.quality < b.value.quality; })->value.quality;
    const Candidate* winner = nullptr;
    for (const auto& candidate : feasible) {
      if (candidate.value.quality + 1e-12 < (1.0 - s.qualityLoss) * bestQuality) continue;
      if (!winner || candidate.value.motionTime < winner->value.motionTime - 1e-9 ||
          (std::abs(candidate.value.motionTime - winner->value.motionTime) <= 1e-9 && candidate.value.quality > winner->value.quality)) winner = &candidate;
    }
    auto metrics = result;
    result = winner->value;
    result.candidatesEvaluated = metrics.candidatesEvaluated; result.ikCalls = metrics.ikCalls;
    result.evaluatedRadii = std::move(metrics.evaluatedRadii); result.searchComplete = metrics.searchComplete;
    result.searchStop = metrics.searchStop; result.status = DualPlacementStatus::SUCCESS;
    result.reason = "Feasible kinematic placement within the evaluated candidate set.";
  } else if (wasCanceled) result.reason = "Placement search canceled; no executable result returned.";
  else {
    result.status = result.searchComplete ? DualPlacementStatus::NO_SOLUTION_IN_SEARCH : DualPlacementStatus::BUDGET_EXHAUSTED;
    result.reason = "No verified dual-arm solution in the evaluated radii and fixed torso hypotheses; global reachability is unknown.";
    if (s.currentSideHalfAngle < M_PI) {
      result.reason += " Search is restricted to the current-side sector; no opposite-side fallback or target pose changes are allowed.";
    }
  }
  result.feasibleCandidates = feasible.size(); result.elapsedSeconds = elapsed();
  return result;
}

}  // namespace ocs2::mobile_manipulator
