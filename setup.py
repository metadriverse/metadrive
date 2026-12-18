import os
import sys
from os import path

from setuptools import setup, find_namespace_packages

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

The release is built and published by the GitHub workflow .github/workflows/release.yml. Do not build and upload by
hand: the workflow also checks the content of the wheel, and it produces the assets.zip that the new version downloads.

1. Create a branch called releases/x.y.z from main and change VERSION in metadrive/version.py to x.y.z.
   Open a pull request to main. Its tests fail until step 3 finishes, because the assets of x.y.z do not exist yet.

2. Run the workflow "release" on that branch with "publish" checked.
   The workflow does not check the branch name. It publishes the VERSION of the branch it runs on.
   It stops if PyPI already has this version, or if a published GitHub release called MetaDrive-x.y.z exists.
   It builds the wheel and the source distribution from the checkout and prepares assets.zip as described below.
   It checks the file list of the wheel, installs the wheel on Python 3.10 and 3.12, and drives a short time with it.
   Then it creates a draft GitHub release with the tag MetaDrive-x.y.z and attaches the three files.

3. The job "publish_pypi" uses the GitHub environment "pypi". If that environment has required reviewers, approve it
   in the workflow run. The workflow uploads the wheel and the source distribution to PyPI and then publishes the
   GitHub release as the latest release.
   Two settings outside this repository are needed. The environment "pypi" needs required reviewers; without them
   the upload starts without an approval. The PyPI project needs a trusted publisher for this workflow; without it
   PyPI rejects the upload.

4. Re-run the tests of the pull request and merge it.
   The tag MetaDrive-x.y.z points to the head commit of the branch at the time of step 2. A squash merge puts a new
   commit on main, so the tagged commit is not part of the history of main.

The assets are not stored in git. The workflow downloads assets.zip from the GitHub release that is marked as latest.
It checks that the zip holds exactly one top folder called assets, writes x.y.z into assets/version.txt, and zips the
folder again. Nothing else in the assets changes, and the workflow has no input for a different assets.zip.
MetaDrive x.y.z downloads the assets.zip that is attached to the release MetaDrive-x.y.z (metadrive/pull_asset.py).
So replacing assets.zip on a published release also changes what that published version downloads.
"""
