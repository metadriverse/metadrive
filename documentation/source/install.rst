.. _install:

######################
Installing MetaDrive
######################

This page shows how to install MetaDrive and how to check that it works.
Most readers need only Requirements, Install MetaDrive and Check the installation.


Requirements
############

* **Python 3.10 to 3.12.** Our automated tests run on 3.10 and 3.12. Other versions are not tested.
* **Linux, Windows or macOS.**
* **git**, if you install from GitHub.
* **About 1 GB of free disk space.**
* **A GPU and a display are not needed** for the simulation, the default observation and the 2D top-down view.
  The observation is the data that your program receives about the car.

The 3D window needs a display and a GPU.
Camera sensors need a GPU. Without a GPU they can still run on a virtual display, but slowly.
A virtual display is a program that imitates a screen.
See `Servers and other machines without a display`_.


Install MetaDrive
#################

We recommend a virtual environment, such as one made by ``conda`` or ``venv``.
A virtual environment is a private set of Python packages, so MetaDrive does not disturb your other projects.
Create one and activate it::

    python3 -m venv metadrive-venv
    source metadrive-venv/bin/activate

On Windows, the second command is ``metadrive-venv\Scripts\activate``.

Then run these three commands::

    git clone https://github.com/metadriverse/metadrive.git
    cd metadrive
    pip install -e .

The first command creates a folder named ``metadrive``. This documentation calls it the *cloned folder*.

.. note:: You can also install the latest release from PyPI with ``pip install metadrive-simulator``.
  Release 0.5.0 was published in December 2026.

  * Choose the release if you want a version that does not change, and you do not plan to change MetaDrive's code.
    To install exactly this version, run ``pip install metadrive-simulator==0.5.0``.
  * Choose the three commands above if you want the newest code. This documentation describes that code.
    Some fixes on GitHub may not be in the release yet.

  With the release there is no cloned folder. You can run the commands on this page from any folder.
  A few steps below say "inside the cloned folder". With the release, use these commands for them instead:
  ``pip install "metadrive-simulator[gym]"``, ``pip install "metadrive-simulator[cuda]"``
  and ``python -m metadrive.examples.verify_image_observation --cuda``.

  With the release, MetaDrive keeps the assets in the folder ``metadrive/assets`` inside the installed package.
  The line ``Location:`` in the output of ``pip show metadrive-simulator`` shows where that package is.


Check the installation
######################

Stay in the cloned folder and run::

    python -m metadrive.examples.profile_metadrive

The first run downloads the assets: about 130 MB of 3D models, textures and sample maps.
The script then drives a car for 10,000 simulation steps. It opens no window.
Every 100 steps it prints a line like this::

    Finish 100/10000 simulation steps. Time elapse: 0.2588. Average FPS: 808.1542, Average number of vehicles: 4.0000

The last line reports the total time and the average FPS. Here FPS means simulation steps per second.
It counts only the time spent in ``env.step``. The time that ``env.reset`` needs to load a new scenario is left out.
At 808 FPS, 100 steps take about 0.12 seconds. ``Time elapse`` in the line above shows 0.26 seconds, because it also includes the resets.
A training run also pays for the resets, so it is slower than this number.
A value of several hundred or more is normal.
If you see these lines, MetaDrive is installed correctly. If you do not, see :ref:`troubleshooting`.

.. warning:: Mind the folder you work in. Suppose you ran ``git clone`` in ``~/code``.
  The cloned folder is then ``~/code/metadrive``.

  * Run commands and save your own scripts in ``~/code/metadrive``, or in a folder that has nothing to do with MetaDrive.
  * Do not run commands or save scripts in ``~/code``. There, Python mistakes the cloned folder for the package and fails with
    ``ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)``.


The assets
##########

The assets are the 3D models, textures and sample maps that MetaDrive needs.
They are not part of the source code.
MetaDrive downloads them from the `GitHub release page <https://github.com/metadriverse/metadrive/releases>`_
the first time you run any MetaDrive program.
The download is about 130 MB. It unpacks to about 170 MB in the folder ``metadrive/assets`` inside the cloned folder.
With the release from PyPI, the folder is ``metadrive/assets`` inside the installed package.

You can also download the assets yourself::

    python -m metadrive.pull_asset

If the assets are already there, this command prints ``Fail to update assets. Assets already exists`` and changes nothing.
That is normal.

If the assets are damaged or out of date, download them again::

    python -m metadrive.pull_asset --update

If your machine cannot reach GitHub, see :ref:`troubleshooting` for how to copy the assets by hand.

:ref:`release` explains how the version number and the assets belong together, and what happens after an upgrade.


.. _install_headless:

Servers and other machines without a display
############################################

A machine without a display is often called *headless*. Servers, Docker containers and Colab are examples.
The table shows which features need a GPU or a display.

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - What you use
     - Needs a GPU
     - Needs a display
   * - Graphics off, which is the default
     - No
     - No
   * - The 2D top-down view
     - No
     - No
   * - Camera sensors
     - Yes, or a virtual display, which is slow
     - No
   * - The 3D window
     - Yes
     - Yes

With graphics off, the observation is a vector of numbers. You can train RL agents this way.
The 2D top-down view draws the road and the cars from above. :ref:`getting_start` shows how to save it as a GIF.

Camera sensors need OpenGL. OpenGL is the standard interface that programs use to draw 3D graphics.

Drawing camera images on a machine without a display is called *headless rendering*.
There are two ways to do it, and their speed is very different.

* **With a GPU.** The GPU draws the images. This is the fast way.
  On a machine with an NVIDIA GPU, run ``nvidia-smi`` to check that the driver is installed.
* **Without a GPU.** Start a virtual display such as Xvfb. :ref:`troubleshooting` shows how to start one.
  A virtual display cannot use a GPU, so the CPU draws every image. This is slow.
  Use it to check that your code runs, not to train.

When a camera sensor or the 3D window starts, MetaDrive prints a line that contains ``Graphics driver:``.
The line shows the name of the graphics driver. If that name contains ``llvmpipe``, ``softpipe``, ``swrast`` or ``software``, the CPU is drawing.
MetaDrive then also prints a warning that contains ``MetaDrive is rendering on the CPU``.
With a virtual display this warning is expected. To get fast images, use a machine with a GPU and its driver.

To check whether camera sensors work on your machine, run::

    python -m metadrive.examples.verify_headless_installation

The script saves the image ``main_camera_from_observation.png`` in the folder ``metadrive/examples`` inside the cloned folder.
The script prints the folder where it saved the image.
This is the image that your training code would receive.
If it looks like the image below, camera sensors work.

.. image:: figs/main_camera_from_observation.png
  :width: 400
  :align: center

|

The script saves a second image, ``main_camera_from_buffer.png``. It is for debugging, and you can ignore it.

By default the script tests the main camera, which is the camera behind the car.
Add ``--camera rgb`` or ``--camera depth`` to test another camera.
The image is then named ``rgb_camera_from_observation.png`` or ``depth_camera_from_observation.png``.

If the script stops with ``Could not open window``, see :ref:`troubleshooting`.


Optional: the old gym API
#########################

MetaDrive follows `Gymnasium <https://gymnasium.farama.org/>`_, the standard interface for RL environments.
With Gymnasium, ``env.step`` returns five values.
Some older training code expects the earlier ``gym`` package, where ``env.step`` returns four values.
For that code, install ``gym`` together with MetaDrive. Run this inside the cloned folder::

    pip install -e ".[gym]"

Then wrap the environment as shown in :ref:`getting_start`.


.. _install_render_cuda:

Optional: keep camera images on the GPU
#######################################

By default, MetaDrive copies each camera image from the GPU to main memory and returns it as a NumPy array.
The copy is slow. With the setting ``image_on_cuda``, the image stays on the GPU,
and your code can pass it to PyTorch without a copy.
Reading camera images becomes several times faster, and in some setups more than ten times faster.
`Issue 306 <https://github.com/metadriverse/metadrive/issues/306>`_ has the measurements.

This setting helps only if your own training code reads the image on the GPU.
The image in the observation is then a CuPy array, not a NumPy array.
Libraries that expect NumPy observations, such as stable-baselines3, need extra code to use it.

Requirements:

* Linux or Windows
* An NVIDIA GPU with CUDA 12. The extra packages in the first step include ``cuda-python`` 12.1.0.
* OpenGL 4.3 or newer

Steps:

#. Install the extra packages. Run this inside the cloned folder::

    pip install -e ".[cuda]"

#. Install `PyTorch <https://pytorch.org/get-started/locally/>`_ and `CuPy <https://docs.cupy.dev/en/stable/install.html>`_.
   Choose the builds that match your CUDA version.

#. Check the result::

    cd metadrive/examples
    python verify_image_observation.py --cuda

The script takes a while. If it ends with a line that starts with ``Test Successful``, the setting works.
The line ``FPS:`` above it shows the speed.
Add ``--render`` to see the images in a window.
Remove ``--cuda`` to measure the speed without this setting.
Use ``--camera`` to choose the sensor: ``main`` (the default), ``rgb``, ``depth`` or ``semantic``.

To use the setting in your own code, add ``image_on_cuda=True`` next to ``image_observation=True``
when you create the environment. `Observation <obs.html>`_ explains image observations.

On a server, you can also test this setting with ``python -m metadrive.examples.verify_headless_installation --cuda``.
With ``--cuda``, the names of the saved images end with ``_cuda``, for example ``main_camera_from_observation_cuda.png``.

.. note:: On Windows, the package ``PyOpenGL-accelerate`` sometimes fails to compile during the first step.
  Users have reported that an older Python version avoids the problem. The maintainers have not verified this.
