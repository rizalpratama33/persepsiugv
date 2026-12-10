"""
LiDAR preprocessing: point cloud XYZI -> point cloud 3D non-ground.

Pemakaian:
  ros2 launch lidar_preprocessing lidar_preprocessing.launch.py
  ros2 launch lidar_preprocessing lidar_preprocessing.launch.py use_sim_time:=true  # rosbag
  ros2 launch lidar_preprocessing lidar_preprocessing.launch.py \
      params_file:=/path/ke/lidar_preprocessing.yaml

Argumen:
  params_file   parameter node (default config/lidar_preprocessing.yaml)
  use_sim_time  true saat memutar rosbag dengan --clock

Topic:
  sub /lidar/points_raw      sensor_msgs/PointCloud2 XYZI (lidar_acquisition)
  pub /lidar/points          sensor_msgs/PointCloud2 non-ground XYZI (RELIABLE)
                             -> b100_spatial_estimation (lidar_topic), Obstacle Detection
  pub /lidar/debug/roi       (publish_debug_clouds: true) lolos tahap ROI
  pub /lidar/debug/ground    (publish_debug_clouds: true) titik ground

Prasyarat:
  - pypatchworkpp terpasang untuk /usr/bin/python3 (node berhenti dengan petunjuk bila
    tidak ada).
  - TF base_link -> lidar_link (base_frame). Launch ini TIDAK menerbitkan TF agar tidak
    ada dua sumber ekstrinsik; sumbernya b100_spatial_estimation (publish_static_tf) atau
    URDF. Uji mandiri tanpa sumber itu, mis. dengan ekstrinsik identitas:
      ros2 run tf2_ros static_transform_publisher --frame-id base_link \
          --child-frame-id lidar_link
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('lidar_preprocessing'), 'config',
                       'lidar_preprocessing.yaml')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=cfg),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='lidar_preprocessing', executable='lidar_preprocessing',
            name='lidar_preprocessing',
            parameters=[LaunchConfiguration('params_file'), {'use_sim_time': use_sim_time}],
            output='screen'),
    ])
