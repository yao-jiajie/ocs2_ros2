#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>
#include <boost/property_tree/info_parser.hpp>

#include "ocs2_mobile_manipulator/package_path.h"
#include "ocs2_mobile_manipulator/reference/SimulationTarget.h"

namespace ocs2::mobile_manipulator {
namespace {

class TemporaryPlacementModeTask {
 public:
  explicit TemporaryPlacementModeTask(const std::string& mode)
      : path_("/tmp/ocs2_simulation_target_" +
              std::to_string(static_cast<long long>(::getpid())) + "_" + mode + ".info") {
    const std::string sourcePath = getPath() + "/config/ridgeback_ur5/task.info";
    std::ifstream input(sourcePath);
    if (!input) {
      throw std::runtime_error("Cannot read " + sourcePath);
    }
    std::string contents{std::istreambuf_iterator<char>(input),
                         std::istreambuf_iterator<char>()};
    const std::string optimizerMode = "mode optimizer";
    const std::string fixedMode = "mode fixed_offset";
    const auto optimizerPosition = contents.find(optimizerMode);
    const auto fixedPosition = contents.find(fixedMode);
    if (optimizerPosition != std::string::npos) {
      contents.replace(optimizerPosition, optimizerMode.size(), "mode " + mode);
    } else if (fixedPosition != std::string::npos) {
      contents.replace(fixedPosition, fixedMode.size(), "mode " + mode);
    } else {
      throw std::runtime_error("No basePlacement.mode entry in " + sourcePath);
    }
    std::ofstream output(path_);
    if (!output) {
      throw std::runtime_error("Cannot write " + path_);
    }
    output << contents;
  }

  ~TemporaryPlacementModeTask() { std::remove(path_.c_str()); }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

class TemporaryDualArmTask {
 public:
  explicit TemporaryDualArmTask(const std::function<void(boost::property_tree::ptree&)>& edit)
      : path_("/tmp/ocs2_dual_simulation_target_" + std::to_string(::getpid()) + ".info") {
    boost::property_tree::ptree settings;
    boost::property_tree::read_info(getPath() + "/config/grwv1_0_0/task.info", settings);
    edit(settings);
    boost::property_tree::write_info(path_, settings);
  }

  ~TemporaryDualArmTask() { std::remove(path_.c_str()); }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

void printTarget(const SimulationTarget& target) {
  std::cerr << "mode=" << target.placementMode
            << " frame_id=" << target.frameId
            << " target_position=[" << target.position.transpose() << ']'
            << " target_quaternion=[" << target.orientation.x() << ' '
            << target.orientation.y() << ' ' << target.orientation.z() << ' '
            << target.orientation.w() << "]\n";
}

TEST(SimulationTarget, PlacementModeDoesNotChangeInitialEeGoal) {
  const TemporaryPlacementModeTask fixedTask("fixed_offset");
  const TemporaryPlacementModeTask optimizerTask("optimizer");
  const auto fixed = loadSimulationTarget(fixedTask.path());
  const auto optimizer = loadSimulationTarget(optimizerTask.path());
  ASSERT_TRUE(fixed.has_value());
  ASSERT_TRUE(optimizer.has_value());
  printTarget(*fixed);
  printTarget(*optimizer);

  EXPECT_EQ(fixed->placementMode, "fixed_offset");
  EXPECT_EQ(optimizer->placementMode, "optimizer");
  EXPECT_EQ(fixed->frameId, optimizer->frameId);
  EXPECT_EQ(fixed->frameId, "world");
  EXPECT_LT((fixed->position - optimizer->position).norm(), 1e-12);
  EXPECT_LT((fixed->orientation.coeffs() - optimizer->orientation.coeffs()).norm(), 1e-12);
  EXPECT_NEAR(std::abs(fixed->orientation.dot(optimizer->orientation)), 1.0, 1e-12);
}

TEST(SimulationTarget, MarkerPoseAndSubmittedTargetVectorUseIdenticalPose) {
  const TemporaryPlacementModeTask optimizerTask("optimizer");
  const auto markerTarget = loadSimulationTarget(optimizerTask.path());
  ASSERT_TRUE(markerTarget.has_value());

  Eigen::Matrix<double, 7, 1> submittedTarget;
  submittedTarget.head<3>() = markerTarget->position;
  submittedTarget.tail<4>() = markerTarget->orientation.coeffs();
  const Eigen::Quaterniond submittedOrientation(submittedTarget.tail<4>());

  EXPECT_LT((submittedTarget.head<3>() - markerTarget->position).norm(), 1e-12);
  EXPECT_NEAR(std::abs(submittedOrientation.dot(markerTarget->orientation)), 1.0, 1e-12);
  EXPECT_NEAR(markerTarget->orientation.norm(), 1.0, 1e-12);
  EXPECT_GE(markerTarget->orientation.w(), 0.0);
}

TEST(SimulationTarget, DualMarkerAndDummyLoadIdenticalWorldTargets) {
  const auto path = getPath() + "/config/grwv1_0_0/task.info";
  const auto marker = loadDualArmSimulationTargets(path);
  const auto dummy = loadDualArmSimulationTargets(path);
  ASSERT_TRUE(marker);
  ASSERT_TRUE(dummy);
  for (size_t hand = 0; hand < 2; ++hand) {
    EXPECT_EQ(marker->at(hand).frameId, "world");
    EXPECT_TRUE(marker->at(hand).position.isApprox(dummy->at(hand).position, 1e-12));
    EXPECT_TRUE(marker->at(hand).orientation.coeffs().isApprox(dummy->at(hand).orientation.coeffs(), 1e-12));
    EXPECT_NEAR(marker->at(hand).orientation.norm(), 1.0, 1e-12);
    EXPECT_GE(marker->at(hand).orientation.w(), 0.0);
  }
  EXPECT_GT((marker->at(0).position - marker->at(1).position).norm(), 0.9);
  EXPECT_FALSE(loadSimulationTarget(path));
}

TEST(SimulationTarget, DualTargetsDoNotChangeLegacyRobotInitialization) {
  EXPECT_FALSE(loadDualArmSimulationTargets(getPath() + "/config/ridgeback_ur5/task.info"));
  EXPECT_FALSE(loadDualArmSimulationTargets(getPath() + "/config/pr2/task.info"));
}

TEST(SimulationTarget, InvalidDualConfigurationFailsInsteadOfUsingLegacyTargets) {
  const std::vector<std::function<void(boost::property_tree::ptree&)>> edits{
      [](auto& settings) { settings.get_child("simulation").erase("dualArmTargets"); },
      [](auto& settings) { settings.get_child("simulation.dualArmTargets").erase("right"); },
      [](auto& settings) { settings.put("simulation.dualArmTargets.frameId", "base_link"); },
      [](auto& settings) { settings.put("simulation.dualArmTargets.left.orientation.w", 0.0); },
      [](auto& settings) { settings.put("simulation.dualArmTargets.right.position.x", "nan"); }};
  for (const auto& edit : edits) {
    const TemporaryDualArmTask task(edit);
    EXPECT_THROW(loadDualArmSimulationTargets(task.path()), std::invalid_argument);
  }
}

TEST(SimulationTarget, DualQuaternionSignIsCanonicalized) {
  const auto original = loadDualArmSimulationTargets(getPath() + "/config/grwv1_0_0/task.info");
  ASSERT_TRUE(original);
  const TemporaryDualArmTask task([](auto& settings) {
    for (auto& coefficient : settings.get_child("simulation.dualArmTargets.left.orientation")) {
      coefficient.second.put_value(-coefficient.second.template get_value<double>());
    }
  });
  const auto modified = loadDualArmSimulationTargets(task.path());
  ASSERT_TRUE(modified);
  EXPECT_TRUE(original->at(0).orientation.coeffs().isApprox(modified->at(0).orientation.coeffs(), 1e-12));
}

}  // namespace
}  // namespace ocs2::mobile_manipulator
