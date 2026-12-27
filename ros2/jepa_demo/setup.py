from setuptools import setup

setup(
    name="jepa_demo",
    version="0.1.0",
    packages=["jepa_demo"],
    package_data={"jepa_demo": ["data/*.npz"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jepa_demo"]),
        ("share/jepa_demo", ["package.xml"]),
        ("share/jepa_demo/launch", ["launch/task.launch.py"]),
        ("share/jepa_demo/config", ["config/ant.yaml", "config/cube.yaml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="jepa.cpp contributors",
    maintainer_email="73101853+aselimc@users.noreply.github.com",
    description="H-JEPA solving simulated tasks through the planner node of jepa_ros",
    license="MIT",
    entry_points={"console_scripts": ["task_node = jepa_demo.task_node:main"]},
)
