# Please don't change the order of following packages!
import os
import sys
from os import path

from setuptools import setup, find_namespace_packages  # This should be place at top!

ROOT_DIR = os.path.dirname(__file__)


def get_version():
    context = {}
    with open('./metadrive/version.py', 'r') as file:
        exec(file.read(), context)
    return context['VERSION']


VERSION = get_version()


def is_mac():
    return sys.platform == "darwin"


def is_win():
    return sys.platform == "win32"


this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()
# Only ship the metadrive package, so that folders lying next to it in the working directory never get into the wheel.
packages = find_namespace_packages(include=("metadrive", "metadrive.*"))
print("We will install the following packages: ", packages)

assert sys.version_info.major == 3 and sys.version_info.minor >= 6, \
    "python version >= 3.6 is required"
    
install_requires = [
    "requests",
    "matplotlib",
    "pygame",
    "yapf",
    "tqdm",
    "progressbar",
    "pillow",
    "lxml",
    "psutil",
    "shapely",
    "filelock",
    "Pygments",
    "mediapy"
]

test_requirement = [
    "pandas",
    "pytest",
    "scipy"
]

cuda_requirement = [
    "cuda-python==12.1.0",
    "PyOpenGL==3.1.6",
    "PyOpenGL-accelerate==3.1.6",
    "pyrr==0.10.3",
    "glfw",
]

gym_requirement = [
    "gym>=0.19.0, <=0.26.0"
]

ros_requirement = [
    "zmq"
]

setup(
    name="metadrive-simulator",
    version=VERSION,
    description="An open-ended driving simulator with infinite scenes",
    url="https://github.com/metadriverse/metadrive",
    author="MetaDrive Team",
    author_email="quanyili0057@gmail.com, pzh@cs.ucla.edu",
    packages=packages,
    install_requires=install_requires,
    extras_require={
        "cuda": cuda_requirement,
        "gym": gym_requirement,
        "ros": ros_requirement,
        ":python_version == '3.6'": ["panda3d==1.10.11", "panda3d-gltf==0.10, <1.0", "gymnasium>=0.26", "numpy", "opencv-python==4.5.5.64"],
        ":python_version == '3.7'": ["panda3d>=1.10.11", "panda3d-gltf>=0.10, <1.0", "gymnasium>=0.26", "numpy", "opencv-python"],
        ":python_version >= '3.8'": ["panda3d>=1.10.14", "panda3d-gltf>=0.13, <1.0", "gymnasium>=0.28", "numpy>=1.21.6", "opencv-python"],
    },
    include_package_data=True,
    python_requires=">=3.6",
    license="Apache 2.0",
    long_description=long_description,
    long_description_content_type='text/markdown',
)

"""
How to publish to PyPI and GitHub Release?

The release is built and published by the GitHub workflow .github/workflows/release.yml. Do not build wheels by hand.

1. Create a branch called releases/x.y.z from main and change VERSION in metadrive/version.py to x.y.z.
   Open a pull request to main. Its tests fail until step 3 finishes, because the assets of x.y.z do not exist yet.

2. Run the workflow "release" on that branch with "publish" checked.
   It builds the wheel and assets.zip in a clean checkout, checks them, and creates a draft GitHub release.

3. Approve the "pypi" environment in the workflow run. The workflow uploads to PyPI and then publishes the GitHub release.

4. Re-run the tests of the pull request and merge it.

The assets are not stored in git. The workflow takes assets.zip from the latest GitHub release and only rewrites
assets/version.txt. To change the assets, upload a new assets.zip to a release first.
"""
