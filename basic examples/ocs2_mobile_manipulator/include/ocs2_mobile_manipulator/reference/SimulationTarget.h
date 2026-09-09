#pragma once

#include <array>
#include <optional>
#include <string>

#include <Eigen/Geometry>

namespace ocs2::mobile_manipulator {

/**
 * Deterministic end-effector target shared by the Dummy MRT and RViz marker.
 *
 * The pose is expressed in frameId. placementMode is diagnostic only: it must
 * never affect position or orientation.
 */
struct SimulationTarget {
  std::string placementMode;
  std::string frameId = "world";
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
};

/**
 * Loads T_WE_goal = T_WB(simulation.initialBasePose) * T_BE(basePlacement.eeOffset).
 * Returns no target when staged phase management is inactive or input values
 * are invalid. basePlacement.mode is intentionally not part of the pose logic.
 */
std::optional<SimulationTarget> loadSimulationTarget(const std::string& taskFile);

std::optional<std::array<SimulationTarget, 2>> loadDualArmSimulationTargets(const std::string& taskFile);

}  // namespace ocs2::mobile_manipulator
