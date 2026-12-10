"""
Obstacle detection koridor depan UGV: /lidar/points (non-ground) -> status + jarak.

Pemakaian:
  ros2 launch obstacle_detection obstacle_ahead.launch.py
  ros2 launch obstacle_detection obstacle_ahead.launch.py use_sim_time:=true  # rosbag
  ros2 launch obstacle_detection obstacle_ahead.launch.py \
      params_file:=/path/ke/obstacle_ahead.yaml

Argumen:
  params_file   parameter node (default config/obstacle_ahead.yaml)
  use_sim_time  true saat memutar rosbag dengan --clock

Topic:
  sub /lidar/points                       sensor_msgs/PointCloud2 non-ground
  pub /perception/obstacle_ahead/status   std_msgs/UInt8 0 CLEAR, 1 OBSTACLE, 2 NO_DATA
  pub /perception/obstacle_ahead/range    sensor_msgs/Range (+Inf bersih, NaN NO_DATA)
  pub /perception/obstacle_ahead/markers  visualization_msgs/MarkerArray (RViz)

Prasyarat:
  - lidar_pipeline.launch.py (b100_bringup) berjalan: menerbitkan /lidar/points.
  - TF base_link -> lidar_link. Launch ini TIDAK menerbitkan TF agar tidak ada dua
    sumber ekstrinsik; sumbernya lidar_pipeline.launch.py (publish_lidar_tf),
    spatial_estimation.launch.py, atau URDF.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('obstacle_detection'), 'config',
                       'obstacle_ahead.yaml')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=cfg),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='obstacle_detection', executable='obstacle_ahead',
            name='obstacle_ahead',
            parameters=[LaunchConfiguration('params_file'), {'use_sim_time': use_sim_time}],
            output='screen'),
    ])
