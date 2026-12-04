from glob import glob
from setuptools import setup, find_packages

package_name = "rm_phase5_map"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Mohd Kaamil Mohd Anis Shaikh",
    maintainer_email="student@example.com",
    description="Phase 5: mapping three tags with camera bearings, one range and odometry",
    license="MIT",
    entry_points={"console_scripts": ["phase5 = rm_phase5_map.phase5:main"]},
)
