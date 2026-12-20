from setuptools import setup

setup(
    name="tiv-reactive-planner",
    version="0.5.0",
    packages=["commonroad_rp"],
    python_requires=">=3.8,<3.9",
    install_requires=[
        "numpy==1.22.1",
        "matplotlib==3.4.3",
        "methodtools==0.4.5",
        "commonroad-io==2021.4",
        "commonroad-drivability-checker==2021.4",
    ],
)
