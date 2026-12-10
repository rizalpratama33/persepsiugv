"""
Rantai LiDAR lengkap, dari launch milik tiap paket.

Velodyne VLP-32C -> lidar_acquisition -> lidar_preprocessing -> obstacle_ahead
(+ TF statis base_link -> lidar_link dari sensor_extrinsics.yaml).

Pemakaian:
  ros2 launch b100_bringup lidar_pipeline.launch.py
  ros2 launch b100_bringup lidar_pipeline.launch.py driver:=vlp32c_packets use_sim_time:=true
  ros2 launch b100_bringup lidar_pipeline.launch.py driver:=none use_sim_time:=true
  ros2 launch b100_bringup lidar_pipeline.launch.py publish_lidar_tf:=false
  ros2 launch b100_bringup lidar_pipeline.launch.py obstacle:=false

Argumen:
  driver                vlp32c (sensor) | vlp32c_packets (rosbag paket) | none
                        (lihat lidar_acquisition.launch.py)
  acquisition_params    parameter lidar_acquisition
  preprocessing_params  parameter lidar_preprocessing
  preprocessing         false = hanya akuisisi
  obstacle              false = tanpa obstacle detection koridor depan (obstacle_ahead)
  obstacle_params       parameter obstacle_ahead (default obstacle_detection/config/
                        obstacle_ahead.yaml: lebar 2.0 m, batas 12.0 m)
  publish_lidar_tf      true = terbitkan base_link -> lidar_link dari extrinsics_file.
                        false bila TF sudah diterbitkan URDF / rosbag (/tf_static).
                        Boleh true bersamaan dengan spatial_estimation.launch.py
                        (publish_static_tf:=true): nilainya dari file yang sama, sehingga
                        dua penerbit memberi transformasi identik.
  extrinsics_file       default b100_spatial_estimation/config/sensor_extrinsics.yaml
  lidar_frame           child frame LiDAR di extrinsics_file (default lidar_link)
  use_sim_time          true saat memutar rosbag dengan --clock

Topic:
  /lidar/velodyne_packets  velodyne_msgs/VelodyneScan  (driver)
  /lidar/driver/points     PointCloud2 velodyne        (velodyne_transform_node)
  /lidar/points_raw        PointCloud2 XYZI            (lidar_acquisition)
  /lidar/points            PointCloud2 XYZI non-ground (lidar_preprocessing)
                           -> b100_spatial_estimation (lidar_topic), obstacle_ahead
  /perception/obstacle_ahead/status   std_msgs/UInt8 0 CLEAR, 1 OBSTACLE, 2 NO_DATA
  /perception/obstacle_ahead/range    sensor_msgs/Range (+Inf bersih, NaN NO_DATA)
                                      -> b100_gcs_gateway (log data GCS)
  /perception/obstacle_ahead/markers  MarkerArray (RViz)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.actions import OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def _share(pkg, *parts):
    return os.path.join(get_package_share_directory(pkg), *parts)


def _lidar_tf_actions(context):
    """static_transform_publisher untuk transformasi ber-child lidar_frame."""
    if LaunchConfiguration('publish_lidar_tf').perform(context).lower() != 'true':
        return [LogInfo(msg='publish_lidar_tf:=false -> TF LiDAR harus datang dari sumber '
                            'lain (URDF, spatial_estimation.launch.py, atau rosbag).')]
    path = LaunchConfiguration('extrinsics_file').perform(context)
    child = LaunchConfiguration('lidar_frame').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    with open(path, 'r') as f:
        transforms = [tf for tf in (yaml.safe_load(f) or {}).get('transforms', [])
                      if str(tf.get('child')) == child]
    if not transforms:
        raise RuntimeError(f'tidak ada transformasi ber-child "{child}" di {path}')
    actions = []
    for tf in transforms:
        x, y, z = (float(v) for v in tf['xyz'])
        roll, pitch, yaw = (float(v) for v in tf['rpy'])
        parent = str(tf['parent'])
        if tf.get('placeholder', False):
            actions.append(LogInfo(msg=f'PERINGATAN: ekstrinsik {parent} -> {child} masih '
                                       f'placeholder (belum hasil ukur): {path}'))
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            name=f'lidar_pipeline_static_tf_{child}',
            arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                       '--roll', str(roll), '--pitch', str(pitch), '--yaw', str(yaw),
                       '--frame-id', parent, '--child-frame-id', child],
            parameters=[{'use_sim_time': use_sim_time}],
            output='log'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('driver', default_value='vlp32c',
                              description='vlp32c | vlp32c_packets | none'),
        DeclareLaunchArgument('acquisition_params',
                              default_value=_share('lidar_acquisition', 'config',
                                                   'lidar_acquisition.yaml')),
        DeclareLaunchArgument('preprocessing_params',
                              default_value=_share('lidar_preprocessing', 'config',
                                                   'lidar_preprocessing.yaml')),
        DeclareLaunchArgument('preprocessing', default_value='true',
                              description='false = hanya akuisisi'),
        DeclareLaunchArgument('obstacle', default_value='true',
                              description='false = tanpa obstacle_ahead'),
        DeclareLaunchArgument('obstacle_params',
                              default_value=_share('obstacle_detection', 'config',
                                                   'obstacle_ahead.yaml')),
        DeclareLaunchArgument('publish_lidar_tf', default_value='true'),
        DeclareLaunchArgument('extrinsics_file',
                              default_value=_share('b100_spatial_estimation', 'config',
                                                   'sensor_extrinsics.yaml')),
        DeclareLaunchArgument('lidar_frame', default_value='lidar_link'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_lidar_tf_actions),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(_share('lidar_acquisition', 'launch',
                                                 'lidar_acquisition.launch.py')),
            launch_arguments={'driver': LaunchConfiguration('driver'),
                              'params_file': LaunchConfiguration('acquisition_params'),
                              'use_sim_time': LaunchConfiguration('use_sim_time')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(_share('lidar_preprocessing', 'launch',
                                                 'lidar_preprocessing.launch.py')),
            launch_arguments={'params_file': LaunchConfiguration('preprocessing_params'),
                              'use_sim_time': LaunchConfiguration('use_sim_time')}.items(),
            condition=IfCondition(LaunchConfiguration('preprocessing'))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(_share('obstacle_detection', 'launch',
                                                 'obstacle_ahead.launch.py')),
            launch_arguments={'params_file': LaunchConfiguration('obstacle_params'),
                              'use_sim_time': LaunchConfiguration('use_sim_time')}.items(),
            condition=IfCondition(LaunchConfiguration('obstacle'))),
    ])
