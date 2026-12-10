"""
Tahap preprocessing kamera: image_raw -> image_proc + quality.

Pemakaian:
  ros2 launch camera_preprocessing camera_preprocessing.launch.py
  ros2 launch camera_preprocessing camera_preprocessing.launch.py namespace:=cam2

Topic (namespace default cam1):
  sub /cam1/image_raw   sensor_msgs/Image (dari b100_camera / usb_cam)
  pub /cam1/image_proc  sensor_msgs/Image bgr8 (stamp & frame_id sama dengan image_raw)
  pub /cam1/quality     b100_interfaces/FrameQuality
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('camera_preprocessing'), 'config',
                       'camera_preprocessing.yaml')
    ns = LaunchConfiguration('namespace')
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='cam1'),
        DeclareLaunchArgument('params_file', default_value=cfg),
        Node(
            package='camera_preprocessing', executable='camera_preprocessing',
            name='camera_preprocessing', namespace=ns,
            parameters=[LaunchConfiguration('params_file'), {'camera_id': ns}],
            output='screen'),
    ])
