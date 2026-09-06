import os
import re
from launch.substitutions import LaunchConfiguration
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition, UnlessCondition
from ament_index_python.packages import get_package_share_directory


def is_wsl():
    try:
        with open('/proc/version', 'r') as f:
            version_info = f.read().lower()
            return 'microsoft' in version_info or 'wsl' in version_info
    except FileNotFoundError:
        return False


def generate_launch_description():
    prefix = "gnome-terminal --"
    if is_wsl():
        prefix = "xterm -e"
        print("Current system is WSL, use xterm as terminal")
    else:
        print("Current system is not WSL, use gnome-terminal as terminal")

    return LaunchDescription([
        DeclareLaunchArgument(
            name='rviz',
            default_value='true'
        ),
        DeclareLaunchArgument(
            name='urdfFile',
            default_value=''
        ),
        DeclareLaunchArgument(
            name='taskFile',
            default_value=''
        ),
        DeclareLaunchArgument(
            name='libFolder',
            default_value=''
        ),
        DeclareLaunchArgument(
            name='debug',
            default_value='false'
        ),
        DeclareLaunchArgument(
            name='dummyInTerminal',
            default_value='false',
            description='Launch the dummy MRT node in a separate terminal'
        ),
        DeclareLaunchArgument(
            name='enableDataLogging',
            default_value='false',
            description='Write MRT state, input, target, and planned terminal state to CSV'
        ),
        DeclareLaunchArgument(
            name='logDirectory',
            default_value=os.path.expanduser('~/.ros/ocs2_mobile_manipulator'),
            description='Directory for timestamped runtime CSV files'
        ),
        DeclareLaunchArgument(
            name='verboseLoopOutput',
            default_value='false',
            description='Print every MRT simulation step to the console'
        ),
        DeclareLaunchArgument(
            name='enableBasePlacementOptimizer',
            default_value='true',
            description='Enable optimizer process/client for task files using mode=optimizer'
        ),
        DeclareLaunchArgument(
            name='enableJoystick',
            default_value='false',
            description='Whether to enable joystick control'
        ),
        DeclareLaunchArgument(
            name='enableAutoPosition',
            default_value='false',
            description='Whether to enable automatic marker position updates'
        ),
        DeclareLaunchArgument(
            name='taskActionTimeout',
            default_value='120.0',
            description='Task-level ExecuteMobileManipulation timeout in seconds'
        ),
        DeclareLaunchArgument(
            name='taskEePositionTolerance',
            default_value='0.05',
            description='Task-level end-effector position completion tolerance in meters'
        ),
        DeclareLaunchArgument(
            name='taskEeOrientationTolerance',
            default_value='0.10',
            description='Task-level end-effector orientation completion tolerance in radians'
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'ocs2_mobile_manipulator_ros'), 'launch/include/visualize.launch.py')
            ),
            launch_arguments={
                'urdfFile': LaunchConfiguration('urdfFile'),
                'rviz': LaunchConfiguration('rviz')
            }.items()
        ),
        Node(
            package='ocs2_mobile_manipulator_ros',
            executable='mobile_manipulator_mpc_node',
            name='mobile_manipulator_mpc',
            prefix=prefix,
            condition=IfCondition(LaunchConfiguration("debug")),
            output='both',
            parameters=[
                {
                    'taskFile': LaunchConfiguration('taskFile')
                },
                {
                    'urdfFile': LaunchConfiguration('urdfFile')
                },
                {
                    'libFolder': LaunchConfiguration('libFolder')
                },
                {
                    'enableBasePlacementOptimizer': LaunchConfiguration('enableBasePlacementOptimizer')
                },
                {
                    'taskActionTimeout': LaunchConfiguration('taskActionTimeout')
                },
                {
                    'taskEePositionTolerance': LaunchConfiguration('taskEePositionTolerance')
                },
                {
                    'taskEeOrientationTolerance': LaunchConfiguration('taskEeOrientationTolerance')
                }
            ]
        ),
        Node(
            package='ocs2_mobile_manipulator_ros',
            executable='mobile_manipulator_mpc_node',
            name='mobile_manipulator_mpc',
            condition=UnlessCondition(LaunchConfiguration("debug")),
            output='both',
            parameters=[
                {
                    'taskFile': LaunchConfiguration('taskFile')
                },
                {
                    'urdfFile': LaunchConfiguration('urdfFile')
                },
                {
                    'libFolder': LaunchConfiguration('libFolder')
                },
                {
                    'enableBasePlacementOptimizer': LaunchConfiguration('enableBasePlacementOptimizer')
                },
                {
                    'taskActionTimeout': LaunchConfiguration('taskActionTimeout')
                },
                {
                    'taskEePositionTolerance': LaunchConfiguration('taskEePositionTolerance')
                },
                {
                    'taskEeOrientationTolerance': LaunchConfiguration('taskEeOrientationTolerance')
                }
            ]
        ),
        Node(
            package='ocs2_mobile_manipulator_ros',
            executable='mobile_manipulator_dummy_mrt_node',
            name='mobile_manipulator_dummy_mrt_node',
            prefix=prefix,
            condition=IfCondition(LaunchConfiguration('dummyInTerminal')),
            output='both',
            parameters=[
                {
                    'taskFile': LaunchConfiguration('taskFile')
                },
                {
                    'urdfFile': LaunchConfiguration('urdfFile')
                },
                {
                    'libFolder': LaunchConfiguration('libFolder')
                },
                {
                    'enableDataLogging': LaunchConfiguration('enableDataLogging')
                },
                {
                    'logDirectory': LaunchConfiguration('logDirectory')
                },
                {
                    'verboseLoopOutput': LaunchConfiguration('verboseLoopOutput')
                }
            ]
        ),
        Node(
            package='ocs2_mobile_manipulator_ros',
            executable='mobile_manipulator_dummy_mrt_node',
            name='mobile_manipulator_dummy_mrt_node',
            condition=UnlessCondition(LaunchConfiguration('dummyInTerminal')),
            output='both',
            parameters=[
                {'taskFile': LaunchConfiguration('taskFile')},
                {'urdfFile': LaunchConfiguration('urdfFile')},
                {'libFolder': LaunchConfiguration('libFolder')},
                {'enableDataLogging': LaunchConfiguration('enableDataLogging')},
                {'logDirectory': LaunchConfiguration('logDirectory')},
                {'verboseLoopOutput': LaunchConfiguration('verboseLoopOutput')}
            ]
        ),
        Node(
            package='ocs2_mobile_manipulator_ros',
            executable='mobile_manipulator_target',
            name='mobile_manipulator_target',
            condition=IfCondition(LaunchConfiguration("rviz")),
            parameters=[
                {
                    'taskFile': LaunchConfiguration('taskFile')
                },
                {
                    'enableJoystick': LaunchConfiguration('enableJoystick')
                },
                {
                    'enableAutoPosition': LaunchConfiguration('enableAutoPosition')
                },
            ],
            output='both',
        )
    ])
