from setuptools import setup

name = 'week06_ee_control'
setup(
    name=name, version='0.1.0', packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/config', ['config/joints.yaml']),
    ],
    install_requires=['setuptools', 'numpy', 'PyYAML'],
    entry_points={'console_scripts': [
        f'{node} = {name}.{node}:main'
        for node in ('arm_driver', 'fk_solver', 'ik_solver', 'ee_pose_listener')
    ]},
)
