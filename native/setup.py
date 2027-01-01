from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[Pybind11Extension("_steinerpy_native", ["kernels.cpp"], cxx_std=17)])
