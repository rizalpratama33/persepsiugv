"""
Akuisisi LiDAR Velodyne VLP-32C: driver velodyne + node lidar_acquisition.

Pemakaian:
  ros2 launch lidar_acquisition lidar_acquisition.launch.py                 # sensor
  ros2 launch lidar_acquisition lidar_acquisition.launch.py \
      driver:=vlp32c_packets use_sim_time:=true          # rosbag /lidar/velodyne_packets
  ros2 launch lidar_acquisition lidar_acquisition.launch.py \
      driver:=none use_sim_time:=true                    # rosbag / driver lain (PointCloud2)

Argumen:
  driver             vlp32c          velodyne_driver_node (UDP sensor) +
                                     velodyne_transform_node
                     vlp32c_packets  velodyne_transform_node saja (paket dari rosbag)
                     none            tanpa driver; PointCloud2 dibaca dari input_topic
                                     di params_file
  params_file        parameter lidar_acquisition (config/lidar_acquisition.yaml)
  driver_params      parameter velodyne_driver_node (config/vlp32c_driver.yaml)
  pointcloud_params  parameter velodyne_transform_node (config/vlp32c_pointcloud.yaml)
  calibration_file   kalibrasi laser; kosong = VeloView-VLP-32C.yaml dari velodyne_pointcloud
  use_sim_time       true saat memutar rosbag dengan --clock

Topic:
  /lidar/velodyne_packets  velodyne_msgs/VelodyneScan   driver -> transform (rekam ini
                                                        untuk rosbag yang ringkas)
  /lidar/driver/points     sensor_msgs/PointCloud2      x,y,z,intensity 0..255,ring,time
  /lidar/points_raw        sensor_msgs/PointCloud2      x,y,z,intensity FLOAT32 (RELIABLE)

Dengan driver vlp32c / vlp32c_packets, launch ini menyambungkan keluaran driver ke
lidar_acquisition (input_topic di-override menjadi /lidar/driver/points).

Prasyarat: sudo apt install ros-jazzy-velodyne
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKETS_TOPIC = '/lidar/velodyne_packets'
DRIVER_POINTS_TOPIC = '/lidar/driver/points'
DRIVERS = ('vlp32c', 'vlp32c_packets', 'none')


def _launch_setup(context):
    driver = LaunchConfiguration('driver').perform(context).strip()
    if driver not in DRIVERS:
        raise RuntimeError(f'driver harus salah satu dari {DRIVERS}, didapat "{driver}"')
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    sim = {'use_sim_time': use_sim_time}
    actions = []
    acq_overrides = dict(sim)

    if driver == 'none':
        actions.append(LogInfo(msg='driver:=none -> lidar_acquisition membaca input_topic '
                                   'dari params_file (rosbag / driver lain).'))
    else:
        try:
            velodyne_share = get_package_share_directory('velodyne_pointcloud')
        except Exception as err:  # noqa: BLE001
            raise RuntimeError('paket velodyne belum terpasang: sudo apt install '
                               'ros-jazzy-velodyne') from err
        calibration = (LaunchConfiguration('calibration_file').perform(context).strip()
                       or os.path.join(velodyne_share, 'params', 'VeloView-VLP-32C.yaml'))
        if not os.path.isfile(calibration):
            raise RuntimeError(f'file kalibrasi Velodyne tidak ditemukan: {calibration}')
        if driver == 'vlp32c':
            actions.append(Node(
                package='velodyne_driver', executable='velodyne_driver_node',
                name='velodyne_driver_node',
                parameters=[LaunchConfiguration('driver_params'), sim],
                remappings=[('velodyne_packets', PACKETS_TOPIC)],
                output='screen'))
        actions.append(Node(
            package='velodyne_pointcloud', executable='velodyne_transform_node',
            name='velodyne_transform_node',
            parameters=[LaunchConfiguration('pointcloud_params'),
                        {'calibration': calibration, **sim}],
            remappings=[('velodyne_packets', PACKETS_TOPIC),
                        ('velodyne_points', DRIVER_POINTS_TOPIC)],
            output='screen'))
        acq_overrides['input_topic'] = DRIVER_POINTS_TOPIC
        actions.append(LogInfo(msg=f'driver:={driver} | kalibrasi: {calibration}'))

    actions.append(Node(
        package='lidar_acquisition', executable='lidar_acquisition',
        name='lidar_acquisition',
        parameters=[LaunchConfiguration('params_file'), acq_overrides],
        output='screen'))
    return actions


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('lidar_acquisition'), 'config')
    return LaunchDescription([
        DeclareLaunchArgument('driver', default_value='vlp32c',
                              description='vlp32c | vlp32c_packets | none'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(cfg, 'lidar_acquisition.yaml')),
        DeclareLaunchArgument('driver_params',
                              default_value=os.path.join(cfg, 'vlp32c_driver.yaml')),
        DeclareLaunchArgument('pointcloud_params',
                              default_value=os.path.join(cfg, 'vlp32c_pointcloud.yaml')),
        DeclareLaunchArgument('calibration_file', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_launch_setup),
    ])
