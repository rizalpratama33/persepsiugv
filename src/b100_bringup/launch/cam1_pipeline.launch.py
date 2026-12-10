"""
Rantai lengkap satu kamera, dari launch milik tiap paket.

b100_camera (usb_cam) -> camera_preprocessing -> object_classification
(deteksi person + klasifikasi soldier/civilian).

Pemakaian:
  ros2 launch b100_bringup cam1_pipeline.launch.py
  ros2 launch b100_bringup cam1_pipeline.launch.py classification:=false
  ros2 launch b100_bringup cam1_pipeline.launch.py camera:=false   # kamera sudah jalan
  ros2 launch b100_bringup cam1_pipeline.launch.py calibration:=dummy

Argumen:
  namespace              namespace kamera (default cam1)
  camera                 false = jangan jalankan usb_cam
  calibration            '' (default) = camera_info_url dari camera_params;
                         dummy = kalibrasi DUMMY nominal (BUKAN hasil kalibrasi);
                         atau URL file:// / package:// (lihat b100_camera cam1.launch.py)
  preprocessing          false = jangan jalankan camera_preprocessing
  classification         false = tanpa object_classification
  camera_params          file parameter usb_cam
  preprocessing_params   file parameter camera_preprocessing
  classification_params  file parameter object_classification

Topic (namespace default cam1):
  /cam1/image_raw         rgb8  (b100_camera: usb_cam)
  /cam1/camera_info             (b100_camera: usb_cam)
  /cam1/image_proc        bgr8  (camera_preprocessing)
  /cam1/quality           FrameQuality (camera_preprocessing)
  /cam1/detections        DetectionArray soldier / civilian / uncertain (object_classification)
  /cam1/image_detections  bgr8  (gambar beranotasi)
  /cam1/image_detections/compressed  JPEG (untuk ditonton)

Menonton hasil klasifikasi dengan lancar (pakai JPEG; viewer memakai BEST_EFFORT
sehingga gambar mentah ~900 KB banyak hilang dan tampil patah-patah):
  ros2 run image_view image_view --ros-args -r image:=/cam1/image_detections \
      -p image_transport:=compressed
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _share(pkg, *parts):
    return os.path.join(get_package_share_directory(pkg), *parts)


def _include(pkg, launch_file, condition_arg, params_arg, extra_args=()):
    launch_arguments = {'namespace': LaunchConfiguration('namespace'),
                        'params_file': LaunchConfiguration(params_arg)}
    for name in extra_args:
        launch_arguments[name] = LaunchConfiguration(name)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(_share(pkg, 'launch', launch_file)),
        launch_arguments=launch_arguments.items(),
        condition=IfCondition(LaunchConfiguration(condition_arg)))


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='cam1'),
        DeclareLaunchArgument('camera', default_value='true',
                              description='false = jangan jalankan usb_cam'),
        DeclareLaunchArgument('preprocessing', default_value='true',
                              description='false = jangan jalankan camera_preprocessing'),
        DeclareLaunchArgument('classification', default_value='true',
                              description='false = tanpa object_classification'),
        DeclareLaunchArgument('camera_params',
                              default_value=_share('b100_camera', 'config',
                                                   'cam1_usb_cam.yaml')),
        DeclareLaunchArgument('preprocessing_params',
                              default_value=_share('camera_preprocessing', 'config',
                                                   'camera_preprocessing.yaml')),
        DeclareLaunchArgument('classification_params',
                              default_value=_share('object_classification', 'config',
                                                   'object_classification.yaml')),
        DeclareLaunchArgument('calibration', default_value='',
                              description="'' = dari camera_params; 'dummy' = kalibrasi "
                                          'DUMMY (bukan hasil kalibrasi); atau URL'),
        _include('b100_camera', 'cam1.launch.py', 'camera', 'camera_params',
                 extra_args=('calibration',)),
        _include('camera_preprocessing', 'camera_preprocessing.launch.py',
                 'preprocessing', 'preprocessing_params'),
        _include('object_classification', 'object_classification.launch.py',
                 'classification', 'classification_params'),
    ])
