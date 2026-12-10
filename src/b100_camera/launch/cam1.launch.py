"""
Jalankan usb_cam untuk kamera /cam1 dengan output rgb8.

Pemakaian:
  ros2 launch b100_camera cam1.launch.py
  ros2 launch b100_camera cam1.launch.py namespace:=cam2 \
      params_file:=/path/ke/cam2_usb_cam.yaml
  ros2 launch b100_camera cam1.launch.py calibration:=dummy

Argumen calibration (intrinsik kamera di /<namespace>/camera_info):
  ""      (default) camera_info_url dari params_file; kosong di sana berarti
          ~/.ros/camera_info/<camera_name>.yaml (hasil camera_calibration).
  dummy   config/cam1_calibration_DUMMY_640x480.yaml: pinhole NOMINAL (asumsi HFOV
          70 deg), BUKAN hasil kalibrasi; hanya agar rantai spatial bisa berjalan.
  URL     file:///... atau package://... ke file kalibrasi lain.

Topic hasil: /<namespace>/image_raw (rgb8), /<namespace>/camera_info.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

DUMMY_CALIBRATION_URL = 'package://b100_camera/config/cam1_calibration_DUMMY_640x480.yaml'


def _camera_node(context):
    calibration = LaunchConfiguration('calibration').perform(context).strip()
    parameters = [LaunchConfiguration('params_file')]
    actions = []
    if calibration == 'dummy':
        parameters.append({'camera_info_url': DUMMY_CALIBRATION_URL})
        actions.append(LogInfo(
            msg='PERINGATAN: kalibrasi kamera DUMMY (pinhole nominal HFOV 70 deg, '
                'BUKAN hasil kalibrasi): ' + DUMMY_CALIBRATION_URL + '. Posisi/jarak '
                'dari spatial estimation tidak boleh dipakai sebagai hasil.'))
    elif calibration:
        if not calibration.startswith(('file://', 'package://')):
            raise RuntimeError(f"calibration:='{calibration}' tidak dikenal: pakai '', "
                               "'dummy', file:///... atau package://...")
        parameters.append({'camera_info_url': calibration})
        actions.append(LogInfo(msg=f'Kalibrasi kamera dari {calibration}'))
    actions.append(Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam',
        namespace=LaunchConfiguration('namespace'),
        parameters=parameters,
        output='screen',
    ))
    return actions


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('b100_camera'),
        'config',
        'cam1_usb_cam.yaml',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'namespace',
            default_value='cam1',
            description='Namespace kamera; topic menjadi /<namespace>/image_raw',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='File parameter usb_cam',
        ),
        DeclareLaunchArgument(
            'calibration',
            default_value='',
            description="'' = camera_info_url dari params_file; 'dummy' = kalibrasi "
                        'DUMMY nominal (bukan hasil kalibrasi); atau URL file:// / '
                        'package://',
        ),
        OpaqueFunction(function=_camera_node),
    ])
