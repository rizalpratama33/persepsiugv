from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'b100_camera'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='beliau',
    maintainer_email='beliau@todo.todo',
    description='Akuisisi kamera: launch + konfigurasi usb_cam',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
)
