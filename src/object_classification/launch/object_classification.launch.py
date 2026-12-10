"""
Tahap deteksi + klasifikasi: image_proc + quality -> detections.

Pemakaian:
  ros2 launch object_classification object_classification.launch.py
  ros2 launch object_classification object_classification.launch.py namespace:=cam2

Topic (namespace default cam1):
  sub /cam1/image_proc        sensor_msgs/Image (dari camera_preprocessing)
  sub /cam1/quality           b100_interfaces/FrameQuality
  pub /cam1/detections        b100_interfaces/DetectionArray
  pub /cam1/image_detections  sensor_msgs/Image bgr8 (anotasi)
  pub /cam1/image_detections/compressed  JPEG (untuk ditonton)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('object_classification'), 'config',
                       'object_classification.yaml')
    ns = LaunchConfiguration('namespace')
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='cam1'),
        DeclareLaunchArgument('params_file', default_value=cfg),
        Node(
            package='object_classification', executable='object_classification',
            name='object_classification', namespace=ns,
            parameters=[LaunchConfiguration('params_file'), {'camera_id': ns}],
            output='screen'),
    ])
