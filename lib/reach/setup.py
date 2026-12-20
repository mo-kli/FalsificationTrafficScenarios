import os
from setuptools import Extension, setup

include = os.environ.get("PYBIND11_INCLUDE")
if not include:
    import pybind11
    include = pybind11.get_include()

setup(name="tiv-reach", version="0.2.0", ext_modules=[
    Extension("tiv_reach", ["bindings.cc", "polyhedron2vrep.cc", "reach_u.cc"],
              include_dirs=[include], language="c++",
              extra_compile_args=["-std=c++17", "-O2", "-g0"])
])
