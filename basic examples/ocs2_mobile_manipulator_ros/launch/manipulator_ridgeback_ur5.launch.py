import os
import sys

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory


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
            name='dummyInTerminal',
            default_value='false'
        ),
        launch.actions.DeclareLaunchArgument(
            name='enableDataLogging',
            default_value='true'
        ),
        launch.actions.DeclareLaunchArgument(
            name='logDirectory',
            default_value=os.path.expanduser('~/.ros/ocs2_mobile_manipulator')
        ),
        launch.actions.DeclareLaunchArgument(
            name='verboseLoopOutput',
            default_value='false'
        ),
        launch.actions.DeclareLaunchArgument(
            name='enableBasePlacementOptimizer',
            default_value='true',
            description='Enable asynchronous base placement optimization when explicitly requested'
        ),
        launch.actions.DeclareLaunchArgument(
            name='current_aware_selection_enabled',
            default_value='true',
            description='Use current-pose-aware candidate selection inside the optimizer'
        ),
        launch.actions.DeclareLaunchArgument(
            name='front_back_symmetry_enabled',
            default_value='true',
            description='Evaluate each sampled XY base position at both operation yaws separated by pi'
        ),
        launch.actions.DeclareLaunchArgument(
            name='operation_quality_loss_max',
            default_value='0.10',
            description='Maximum relative composite-score loss for the optimizer comfort set'
        ),
        launch.actions.DeclareLaunchArgument(
            name='manipulability_ratio_min',
            default_value='0.70',
            description='Minimum manipulability ratio relative to the feasible-set maximum'
        ),
        launch.actions.DeclareLaunchArgument(
            name='motion_time_tie_tolerance',
            default_value='0.10',
            description='Motion-time tie tolerance in seconds for optimizer selection'
        ),
        launch.actions.DeclareLaunchArgument(
            name='adaptive_radius_enabled', default_value='true',
            description='Search nearby radius layers first and expand only when needed'
        ),
        launch.actions.DeclareLaunchArgument(
            name='adaptive_initial_ring_count', default_value='3'
        ),
        launch.actions.DeclareLaunchArgument(
            name='adaptive_expansion_ring_count', default_value='1'
        ),
        launch.actions.DeclareLaunchArgument(
            name='adaptive_min_feasible_candidates', default_value='8'
        ),
        launch.actions.DeclareLaunchArgument(
            name='urdfFile',
            default_value=get_package_share_directory(
                'ocs2_robotic_assets') + '/resources/mobile_manipulator/ridgeback_ur5/urdf/ridgeback_ur5.urdf'
        ),
        launch.actions.DeclareLaunchArgument(
            name='taskFile',
            default_value=get_package_share_directory(
                'ocs2_mobile_manipulator') + '/config/ridgeback_ur5/task.info'
        ),
        launch.actions.DeclareLaunchArgument(
            name='libFolder',
            default_value=get_package_share_directory(
                'ocs2_mobile_manipulator') + '/auto_generated/ridgeback_ur5'
        ),
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'ridgeback_ur5_moveit_config'), 'launch/optimizer.launch.py')
            ),
            condition=launch.conditions.IfCondition(
                launch.substitutions.LaunchConfiguration('enableBasePlacementOptimizer')),
            launch_arguments={
                # The OCS2 dummy visualization publishes the live world->base_link TF.
                # The identity transform belongs only to the standalone optimizer test.
                'publish_test_base_tf': 'false',
                'task_file': launch.substitutions.LaunchConfiguration('taskFile'),
                'current_aware_selection_enabled': launch.substitutions.LaunchConfiguration(
                    'current_aware_selection_enabled'),
                'front_back_symmetry_enabled': launch.substitutions.LaunchConfiguration(
                    'front_back_symmetry_enabled'),
                'operation_quality_loss_max': launch.substitutions.LaunchConfiguration(
                    'operation_quality_loss_max'),
                'manipulability_ratio_min': launch.substitutions.LaunchConfiguration(
                    'manipulability_ratio_min'),
                'motion_time_tie_tolerance': launch.substitutions.LaunchConfiguration(
                    'motion_time_tie_tolerance'),
                'adaptive_radius_enabled': launch.substitutions.LaunchConfiguration(
                    'adaptive_radius_enabled'),
                'adaptive_initial_ring_count': launch.substitutions.LaunchConfiguration(
                    'adaptive_initial_ring_count'),
                'adaptive_expansion_ring_count': launch.substitutions.LaunchConfiguration(
                    'adaptive_expansion_ring_count'),
                'adaptive_min_feasible_candidates': launch.substitutions.LaunchConfiguration(
                    'adaptive_min_feasible_candidates')
            }.items()
        ),
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'ocs2_mobile_manipulator_ros'), 'launch/include/mobile_manipulator.launch.py')
            ),
            launch_arguments={
                'rviz': launch.substitutions.LaunchConfiguration('rviz'),
                'debug': launch.substitutions.LaunchConfiguration('debug'),
                'dummyInTerminal': launch.substitutions.LaunchConfiguration('dummyInTerminal'),
                'enableDataLogging': launch.substitutions.LaunchConfiguration('enableDataLogging'),
                'logDirectory': launch.substitutions.LaunchConfiguration('logDirectory'),
                'verboseLoopOutput': launch.substitutions.LaunchConfiguration('verboseLoopOutput'),
                'enableBasePlacementOptimizer': launch.substitutions.LaunchConfiguration('enableBasePlacementOptimizer'),
                'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile'),
                'taskFile': launch.substitutions.LaunchConfiguration('taskFile'),
                'libFolder': launch.substitutions.LaunchConfiguration('libFolder')
            }.items()
        )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
