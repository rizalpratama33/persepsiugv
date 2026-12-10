from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'lidar_preprocessing'

setup(
    name=package_name,
    version='0.0.1',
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
    maintainer_email='beliau@example.com',
    description='LiDAR preprocessing: ROI, Patchwork++ ground segmentation, ROR',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'lidar_preprocessing = lidar_preprocessing.lidar_preprocessing_node:main',
        ],
    },
)
