from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'debug_chase_object'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shaoyu Zeng',
    maintainer_email='szeng87@gatech.edu',
    description='Object chasing package with detection, ranging, and control nodes',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'detect_object = debug_chase_object.detect_object:main',
            'get_object_range = debug_chase_object.get_object_range:main',
            'chase_object = debug_chase_object.chase_object:main',
        ],
    },
)
