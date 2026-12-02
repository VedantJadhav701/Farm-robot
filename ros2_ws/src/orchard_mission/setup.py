from setuptools import setup

package_name = "orchard_mission"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="orchard-robot",
    maintainer_email="maintainer@example.com",
    description="Field mission node: serpentine rows, stop/verify/pour/retract per tree, headland turns.",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["mission_node = orchard_mission.mission_node:main"]},
)
