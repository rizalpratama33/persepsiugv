"""
Gateway UGV -> GCS (jalankan di komputer onboard UGV / Jetson AGX Orin).

Pemakaian:
  ros2 launch b100_gcs_gateway gcs_gateway.launch.py gcs_host:=192.168.1.50
  ros2 launch b100_gcs_gateway gcs_gateway.launch.py video:=false
  ros2 launch b100_gcs_gateway gcs_gateway.launch.py local_grid:=false   # peta dari modul lain

Argumen:
  config_file          config/gcs_link.yaml (IP, port, topic, QoS, laju, kamera)
  gcs_host             '' = network.gcs_host dari config_file; selain itu override
  video                false = tanpa node video
  perception           false = tanpa gcs_perception_bridge
  status               false = tanpa gcs_status_bridge
  local_grid           false = tanpa node baseline peta lokal
  local_grid_params    config/local_grid.yaml
  use_sim_time         true saat memutar rosbag dengan --clock

Node:
  gcs_video_<camera_id>   satu per kamera enabled: true di blok cameras
  gcs_perception_bridge   objek + peta (5 Hz)
  gcs_status_bridge       mode, baterai, sensor (1 Hz)
  local_grid              /lidar/points -> /perception/local_map (BASELINE)

Prasyarat: pipeline persepsi berjalan (b100_bringup cam1_pipeline / lidar_pipeline,
b100_spatial_estimation). Gateway tidak menjalankannya.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def _share(*parts):
    return os.path.join(get_package_share_directory('b100_gcs_gateway'), *parts)


def _true(context, name):
    return LaunchConfiguration(name).perform(context).strip().lower() == 'true'


def _setup(context):
    config_file = LaunchConfiguration('config_file').perform(context)
    gcs_host = LaunchConfiguration('gcs_host').perform(context).strip()
    sim = {'use_sim_time': _true(context, 'use_sim_time')}
    common = {'config_file': config_file, 'gcs_host': gcs_host, **sim}
    actions = []
    if _true(context, 'video'):
        with open(config_file, 'r') as f:
            cameras = (yaml.safe_load(f) or {}).get('cameras', []) or []
        enabled = [c['camera_id'] for c in cameras if c.get('enabled', True)]
        if not enabled:
            actions.append(LogInfo(msg='Tidak ada kamera enabled di config_file; video mati.'))
        for cam in enabled:
            actions.append(Node(
                package='b100_gcs_gateway', executable='gcs_video',
                name=f'gcs_video_{cam}', parameters=[{**common, 'camera_id': cam}],
                output='screen'))
    if _true(context, 'perception'):
        actions.append(Node(package='b100_gcs_gateway', executable='gcs_perception_bridge',
                            name='gcs_perception_bridge', parameters=[common],
                            output='screen'))
    if _true(context, 'status'):
        actions.append(Node(package='b100_gcs_gateway', executable='gcs_status_bridge',
                            name='gcs_status_bridge', parameters=[common], output='screen'))
    with open(config_file, 'r') as f:
        per = (yaml.safe_load(f) or {}).get('perception', {}) or {}
    map_topic = str(per.get('map_topic', '/perception/local_map')).strip()
    if _true(context, 'local_grid') and not map_topic:
        actions.append(LogInfo(msg='perception.map_topic kosong: occupancy grid tidak dikirim '
                                   'ke GCS, local_grid tidak dijalankan.'))
    elif _true(context, 'local_grid'):
        actions.append(Node(package='b100_gcs_gateway', executable='local_grid',
                            name='local_grid',
                            parameters=[LaunchConfiguration('local_grid_params'), sim],
                            output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=_share('config', 'gcs_link.yaml')),
        DeclareLaunchArgument('gcs_host', default_value='',
                              description="'' = network.gcs_host dari config_file"),
        DeclareLaunchArgument('video', default_value='true'),
        DeclareLaunchArgument('perception', default_value='true'),
        DeclareLaunchArgument('status', default_value='true'),
        DeclareLaunchArgument('local_grid', default_value='true'),
        DeclareLaunchArgument('local_grid_params',
                              default_value=_share('config', 'local_grid.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_setup),
    ])
