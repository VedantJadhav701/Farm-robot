from glob import glob

from setuptools import setup

package_name = "orchard_sim"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="orchard-robot",
    maintainer_email="maintainer@example.com",
    description="MuJoCo orchard simulation bridge for ROS 2",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": [
        "sim_bridge_node = orchard_sim.sim_bridge_node:main",
        "drive_check = orchard_sim.drive_check:main",
        "step3_check = orchard_sim.step3_check:main",
        "field_check = orchard_sim.field_check:main",
    ]},
)
