from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'b100_gcs'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='beliau',
    maintainer_email='beliau@example.com',
    description='B100 Ground Control Station dashboard (PySide6): video, local map, '
                'objects, UGV status',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'gcs_dashboard = b100_gcs.app:main',
        ],
    },
)
