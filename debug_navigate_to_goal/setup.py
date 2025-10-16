from setuptools import find_packages, setup

package_name = 'debug_navigate_to_goal'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='shaoyu',
    maintainer_email='zshaoyu@connect.hku.hk',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'get_object_range = debug_navigate_to_goal.get_object_range:main',
            'go_to_goal = debug_navigate_to_goal.go_to_goal:main',
        ],
    },
)
