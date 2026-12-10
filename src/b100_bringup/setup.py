from glob import glob
import os

from setuptools import setup

package_name = 'b100_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='beliau',
    maintainer_email='beliau@todo.todo',
    description='Launch gabungan sistem persepsi B100',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
)
