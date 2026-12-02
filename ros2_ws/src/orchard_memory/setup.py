from setuptools import setup

package_name = "orchard_memory"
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
    description="Crop memory node: persistent crop IDs, dose history, revisit prevention.",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["memory_node = orchard_memory.memory_node:main"]},
)
