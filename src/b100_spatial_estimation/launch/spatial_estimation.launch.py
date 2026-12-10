"""
Object Spatial Estimation: TF statis sensor + node object_spatial_estimation.

Pemakaian:
  ros2 launch b100_spatial_estimation spatial_estimation.launch.py
  ros2 launch b100_spatial_estimation spatial_estimation.launch.py publish_static_tf:=false
  ros2 launch b100_spatial_estimation spatial_estimation.launch.py use_sim_time:=true  # rosbag

Argumen:
  params_file        parameter node (default config/spatial_estimation.yaml)
  extrinsics_file    ekstrinsik sensor (default config/sensor_extrinsics.yaml)
  publish_static_tf  true = terbitkan ekstrinsik ke /tf_static dari extrinsics_file;
                     false bila URDF/driver sudah menerbitkannya
  use_sim_time       true saat memutar rosbag dengan --clock

Topic keluaran:
  /perception/spatial_objects           b100_interfaces/SpatialObjectArray (base_link)
  /perception/spatial_objects/markers   visualization_msgs/MarkerArray (objek VALID)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def _static_tf_actions(context):
    """Baca extrinsics_file dan buat satu static_transform_publisher per transformasi."""
    if LaunchConfiguration('publish_static_tf').perform(context).lower() != 'true':
        return [LogInfo(msg='publish_static_tf:=false -> ekstrinsik tidak diterbitkan '
                            'dari launch ini (harus ada sumber /tf_static lain).')]
    path = LaunchConfiguration('extrinsics_file').perform(context)
    with open(path, 'r') as f:
        transforms = (yaml.safe_load(f) or {}).get('transforms', [])

    actions = []
    for tf in transforms:
        x, y, z = (float(v) for v in tf['xyz'])
        roll, pitch, yaw = (float(v) for v in tf['rpy'])
        parent, child = str(tf['parent']), str(tf['child'])
        if tf.get('placeholder', False):
            actions.append(LogInfo(
                msg=f'PERINGATAN: ekstrinsik {parent} -> {child} masih placeholder '
                    f'(belum hasil ukur): {path}'))
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            name=f'static_tf_{child}',
            arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                       '--roll', str(roll), '--pitch', str(pitch), '--yaw', str(yaw),
                       '--frame-id', parent, '--child-frame-id', child],
            output='log'))
    return actions


def generate_launch_description():
    cfg_dir = os.path.join(get_package_share_directory('b100_spatial_estimation'), 'config')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)

    return LaunchDescription([
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(cfg_dir, 'spatial_estimation.yaml')),
        DeclareLaunchArgument('extrinsics_file',
                              default_value=os.path.join(cfg_dir, 'sensor_extrinsics.yaml')),
        DeclareLaunchArgument('publish_static_tf', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_static_tf_actions),
        Node(
            package='b100_spatial_estimation', executable='object_spatial_estimation',
            name='object_spatial_estimation',
            parameters=[LaunchConfiguration('params_file'), {'use_sim_time': use_sim_time}],
            output='screen'),
    ])
