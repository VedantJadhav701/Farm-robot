from setuptools import setup

package_name = "orchard_arm"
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
    description="Pour arm node: IK to the 12.5 cm root ring, encoder-based nozzle error (G2 input).",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["arm_node = orchard_arm.arm_node:main"]},
)
