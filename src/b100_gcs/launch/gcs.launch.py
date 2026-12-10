"""
Dashboard Ground Control Station (jalankan di laptop GCS).

Pemakaian:
  ros2 launch b100_gcs gcs.launch.py
  ros2 launch b100_gcs gcs.launch.py config_file:=/path/gcs.yaml

Dashboard tidak memakai DDS: data dan video diterima lewat UDP dari b100_gcs_gateway,
sehingga ROS_DOMAIN_ID / discovery di link UGV-GCS tidak berpengaruh.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackagePrefix


def generate_launch_description():
    default_cfg = os.path.join(get_package_share_directory('b100_gcs'), 'config', 'gcs.yaml')
    exe = PathJoinSubstitution([FindPackagePrefix('b100_gcs'), 'lib', 'b100_gcs',
                                'gcs_dashboard'])
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=default_cfg),
        ExecuteProcess(cmd=[exe, '--config', LaunchConfiguration('config_file')],
                       output='screen'),
    ])
