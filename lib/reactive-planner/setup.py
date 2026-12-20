from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    name="tiv-reactive-planner",
    version="0.6.0",
    packages=["commonroad_rp"],
    ext_modules=[Pybind11Extension("commonroad_rp._kinematics", ["kinematics.cpp"],
                                   cxx_std=17, extra_compile_args=["-ffp-contract=off"])],
    python_requires=">=3.8,<3.9",
    install_requires=[
        "numpy==1.22.1",
        "matplotlib==3.4.3",
        "methodtools==0.4.5",
        "commonroad-io==2021.4",
        "commonroad-drivability-checker==2021.4",
    ],
)
