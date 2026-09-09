#pragma once

#include <cmath>

#include <Eigen/Core>
#include <ocs2_core/Types.h>

namespace ocs2::mobile_manipulator {

inline Eigen::Vector3d integratePlanarBasePose(const Eigen::Vector3d& pose,
                                             const Eigen::Vector2d& input, scalar_t period) {
  const scalar_t halfTurn = 0.5 * period * input(1);
  const scalar_t arcScale = std::abs(halfTurn) < 1e-6
      ? 1.0 - halfTurn * halfTurn / 6.0
      : std::sin(halfTurn) / halfTurn;
  const scalar_t distance = period * input(0) * arcScale;
  return {pose.x() + distance * std::cos(pose.z() + halfTurn),
          pose.y() + distance * std::sin(pose.z() + halfTurn),
          pose.z() + period * input(1)};
}  // namespace ocs2::mobile_manipulator

}
