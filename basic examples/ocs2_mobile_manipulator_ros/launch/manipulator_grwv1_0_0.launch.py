import os

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    ld = launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument(
            name='rviz',
            default_value='true'
        ),
        launch.actions.DeclareLaunchArgument(
            name='debug',
            default_value='false'
        ),
        launch.actions.DeclareLaunchArgument(
            name='urdfFile',
            default_value=get_package_share_directory(
                'ocs2_robotic_assets') + '/resources/mobile_manipulator/grwv1_0_0/urdf/grwv1_0_0.urdf'
        ),
        launch.actions.DeclareLaunchArgument(
            name='taskFile',
            default_value=get_package_share_directory(
                'ocs2_mobile_manipulator') + '/config/grwv1_0_0/task.info'
        ),
        launch.actions.DeclareLaunchArgument(
            name='libFolder',
            default_value=get_package_share_directory(
                'ocs2_mobile_manipulator') + '/auto_generated/grwv1_0_0'
        ),
        launch.actions.DeclareLaunchArgument(
            name='placementFile',
            default_value=get_package_share_directory(
                'ocs2_mobile_manipulator') + '/config/grwv1_0_0/placement.info'
        ),
        launch.actions.DeclareLaunchArgument(
            name='enableBasePlacementOptimizer',
            default_value='true'
        ),
        launch_ros.actions.Node(
            package='ocs2_mobile_manipulator_ros',
            executable='grwv_placement_optimizer',
            name='grwv_placement_optimizer',
            condition=IfCondition(LaunchConfiguration('enableBasePlacementOptimizer')),
            output='screen',
            parameters=[{
                'task_file': LaunchConfiguration('taskFile'),
                'placement_file': LaunchConfiguration('placementFile'),
                'urdf_file': LaunchConfiguration('urdfFile'),
                'world_frame': 'world',
                'action_name': '/grwv/optimize_dual_placement',
            }]
        ),
        launch.actions.TimerAction(
            period=1.0,
            actions=[launch.actions.IncludeLaunchDescription(
                launch.launch_description_sources.PythonLaunchDescriptionSource(
                    os.path.join(get_package_share_directory(
                        'ocs2_mobile_manipulator_ros'), 'launch/include/mobile_manipulator.launch.py')
                ),
                launch_arguments={
                    'rviz': launch.substitutions.LaunchConfiguration('rviz'),
                    'debug': launch.substitutions.LaunchConfiguration('debug'),
                    'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile'),
                    'taskFile': launch.substitutions.LaunchConfiguration('taskFile'),
                    'libFolder': launch.substitutions.LaunchConfiguration('libFolder'),
                    'enableBasePlacementOptimizer': LaunchConfiguration('enableBasePlacementOptimizer')
                }.items()
            )]
        )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
