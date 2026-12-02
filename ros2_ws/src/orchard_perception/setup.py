from setuptools import setup

package_name = "orchard_perception"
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
    description="System 1 (YOLO) perception node: 3-D trunk-base and fruit evidence per tree.",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["perception_node = orchard_perception.perception_node:main"]},
)
