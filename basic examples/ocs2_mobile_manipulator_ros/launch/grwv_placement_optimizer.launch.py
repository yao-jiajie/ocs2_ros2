"""Standalone dual-arm placement Action for planning-only diagnostics."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    assets = get_package_share_directory('ocs2_robotic_assets')
    config = os.path.join(get_package_share_directory('ocs2_mobile_manipulator'), 'config', 'grwv1_0_0')
    defaults = {
        'task_file': os.path.join(config, 'task.info'),
        'placement_file': os.path.join(config, 'placement.info'),
        'urdf_file': os.path.join(assets, 'resources', 'mobile_manipulator', 'grwv1_0_0', 'urdf', 'grwv1_0_0.urdf'),
        'world_frame': 'world',
        'action_name': '/grwv/optimize_dual_placement',
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()],
        Node(package='ocs2_mobile_manipulator_ros', executable='grwv_placement_optimizer',
             output='screen', parameters=[{name: LaunchConfiguration(name) for name in defaults}]),
    ])
