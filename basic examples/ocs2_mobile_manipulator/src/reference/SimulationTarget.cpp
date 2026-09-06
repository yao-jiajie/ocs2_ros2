#include "ocs2_mobile_manipulator/reference/SimulationTarget.h"

#include <cmath>

#include <boost/property_tree/info_parser.hpp>
#include <boost/property_tree/ptree.hpp>

namespace ocs2::mobile_manipulator {

std::optional<SimulationTarget> loadSimulationTarget(const std::string& taskFile) {
  try {
    boost::property_tree::ptree pt;
    boost::property_tree::read_info(taskFile, pt);

    const bool phaseActive = pt.get<bool>("basePlacement.activate", false) &&
                             pt.get<bool>("phaseManager.activate", false);
    if (!phaseActive) {
      return std::nullopt;
    }

    const Eigen::Vector3d offset(
        pt.get<double>("basePlacement.eeOffset.x"),
        pt.get<double>("basePlacement.eeOffset.y"),
        pt.get<double>("basePlacement.eeOffset.z"));
    const double roll = pt.get<double>("basePlacement.eeOffset.roll", 0.0);
    const double pitch = pt.get<double>("basePlacement.eeOffset.pitch", 0.0);
    const double yaw = pt.get<double>("basePlacement.eeOffset.yaw", 0.0);
    const double baseX = pt.get<double>("simulation.initialBasePose.x", 1.0);
    const double baseY = pt.get<double>("simulation.initialBasePose.y", 0.0);
    const double baseYaw = pt.get<double>("simulation.initialBasePose.yaw", 0.0);
    if (!offset.allFinite() || !std::isfinite(roll) || !std::isfinite(pitch) ||
        !std::isfinite(yaw) || !std::isfinite(baseX) || !std::isfinite(baseY) ||
        !std::isfinite(baseYaw)) {
      return std::nullopt;
    }

    Eigen::Isometry3d worldToBase = Eigen::Isometry3d::Identity();
    worldToBase.translation() = Eigen::Vector3d(baseX, baseY, 0.0);
    worldToBase.linear() = Eigen::AngleAxisd(
        baseYaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();

    Eigen::Isometry3d baseToEe = Eigen::Isometry3d::Identity();
    baseToEe.translation() = offset;
    baseToEe.linear() =
        (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();

    const Eigen::Isometry3d worldToEe = worldToBase * baseToEe;
    SimulationTarget target;
    target.placementMode = pt.get<std::string>("basePlacement.mode", "fixed_offset");
    target.position = worldToEe.translation();
    target.orientation = Eigen::Quaterniond(worldToEe.linear()).normalized();
    // Match ReferenceManager's first-target canonicalization so the marker,
    // Dummy MRT target and optimizer Action request use identical coefficients.
    if (target.orientation.w() < 0.0) {
      target.orientation.coeffs() *= -1.0;
    }
    return target;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

}  // namespace ocs2::mobile_manipulator
