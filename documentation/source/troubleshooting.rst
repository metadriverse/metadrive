.. _troubleshooting:

###############
Troubleshooting
###############

This page lists the problems that users report most often.
Each entry is named after the error message or the symptom. It then gives the cause and the fix.

Some fixes come from user reports, and the maintainers have not verified them. Those entries say so.

In this page, the *cloned folder* is the folder ``metadrive`` that ``git clone`` created.


Installation
############

``ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)``
======================================================================================

**Cause.** You ran a command in the folder one level above the cloned folder, or your script is saved there.
In that folder, Python finds the cloned folder and mistakes it for the package.
This happens with the ``pip install -e .`` installation that this documentation uses.

**Fix.** Run commands and save scripts inside the cloned folder, or in a folder that has nothing to do with MetaDrive.


``ImportError: libxcb.so.1: cannot open shared object file``
============================================================

**What you see.** ``import metadrive`` stops with an ``ImportError`` that names a library file.
The file is ``libxcb.so.1``, ``libgthread-2.0.so.0`` or ``libGL.so.1``.
Which one you see depends on what is already installed.

**Cause.** MetaDrive imports OpenCV, and OpenCV needs graphics libraries of the operating system.
A minimal Linux system does not have them.
Examples are the Docker images ``python:3.11-slim`` and ``ubuntu:22.04``.

**Fix.** On Debian and Ubuntu, install two system packages. The commands need root rights::

    apt-get update
    apt-get install -y libgl1 libglib2.0-0

Afterwards ``import metadrive`` works, and an environment without a 3D window runs.
This fix was checked in the two Docker images above and not on other Linux systems.
For camera sensors on such a machine, see :ref:`install_headless`.


``pip`` installs an old version of MetaDrive
============================================

**What you see.** You installed MetaDrive with ``pip install metadrive-simulator``, and examples from this documentation are missing or fail.
The command ``pip show metadrive-simulator`` prints a version older than 0.5.0.

**Cause.** You installed MetaDrive before release 0.5.0 was published in December 2026.
Until then, the newest release on PyPI was 0.4.3 from December 2024.
The releases from 0.3 to 0.4.3 also declare that they need a Python version below 3.12.
On Python 3.12 or newer, ``pip`` skipped all of them and installed 0.2.6.0 from 2022.

**Fix.** Run ``pip install --upgrade metadrive-simulator``. Then run ``pip show metadrive-simulator`` again.
It should print 0.5.0 or a newer version.
Some fixes on GitHub were made after release 0.5.0.
If an example from this documentation still fails with the release, install from GitHub, as described in :ref:`install`.


The assets do not download
==========================

**What you see.** One of these two things happens.

* The program stops with a network error while it downloads the assets.
* The program prints ``Another instance of this program is already running. Wait for the asset pulling finished from another program...``.
  Later it stops with ``ValueError: Assets folder does not exist!``.

**Cause.** MetaDrive downloads the assets from GitHub.
In the first case, your machine cannot reach GitHub, or the download was interrupted.

The second case happens when several MetaDrive programs start at the same time and the assets are not there yet.
One program downloads the assets. Every other program prints this message and waits until the first program releases its lock.
Then it continues.
If the download in the first program failed, there is no assets folder, and every other program stops with this ``ValueError``.

**Fix.** Stop all MetaDrive programs. Then download the assets once, in a single program::

    python -m metadrive.pull_asset --update

When the command has finished, start your programs again.

If your machine cannot reach GitHub, copy the assets by hand:

#. Find your MetaDrive version with ``pip show metadrive-simulator``. The line ``Version:`` shows it.
#. On another machine, open the `release page <https://github.com/metadriverse/metadrive/releases>`_.
   Download ``assets.zip`` from the release with that version number.
#. Copy the file to your machine. Unzip it in the folder ``metadrive`` inside the cloned folder.
   If you installed the release from PyPI, use the folder ``metadrive`` inside the folder
   that the line ``Location:`` of ``pip show metadrive-simulator`` shows.
   This is the folder that contains ``pull_asset.py``.
   Afterwards the file ``assets/version.txt`` must exist in that folder.
   If you get ``assets/assets/version.txt`` instead, move the inner ``assets`` folder up one level.


The 3D window, cameras and graphics
###################################

The 2D top-down view works on every machine.
Camera sensors need a GPU or a virtual display. The 3D window needs a GPU and a display.
Most problems in this section are about camera sensors and the 3D window.


``Exception: Could not open window.``
=====================================

**Cause.** MetaDrive tried to draw in 3D and the machine could not do it.
This happens when the machine has no GPU driver, or when the program cannot reach a display.
Both are common on servers, in Docker containers, and in SSH sessions.
The error appears with ``use_render=True`` and with camera sensors.

**Fix.** Choose the case that matches your goal.

* *You can work without 3D images.* Remove ``use_render=True`` from your settings.
  Use the default observation, and use the 2D top-down view to see what happens. :ref:`getting_start` shows how.
* *You need camera images on a server with a GPU.* Run ``nvidia-smi``.
  If it prints an error, the GPU driver is missing, and the administrator of the server has to install it.
* *You need camera images on a machine without a GPU.* Start a virtual display.
  Our automated tests do this on Ubuntu. We have not tested it on other systems::

      sudo apt-get install xvfb
      Xvfb :0 -screen 0 1280x1024x24 &
      export DISPLAY=:0

  The CPU then draws the images, so this is slow.
  MetaDrive prints a warning that contains ``MetaDrive is rendering on the CPU``. With a virtual display this warning is expected.

After you install the GPU driver or start a virtual display, run ``python -m metadrive.examples.verify_headless_installation`` to test camera sensors.

Other users have reported two related errors. The maintainers have not verified the fixes.

* ``libGL error: failed to open swrast``: the system cannot find its software graphics library.
  `Issue 654 <https://github.com/metadriverse/metadrive/issues/654>`_ gives the command that fixed it for one user.
* ``tonemap_quad is None`` with camera sensors on a server:
  see `issue 632 <https://github.com/metadriverse/metadrive/issues/632>`_.


The 3D window or the camera images are very slow
================================================

**What you see.** ``python -m metadrive.examples.profile_metadrive`` reports several hundred steps per second or more,
but the 3D window or the camera images reach only a few frames per second.
MetaDrive may also print a warning that contains ``MetaDrive is rendering on the CPU``.

**Cause.** The CPU is drawing the images, not the GPU.
This is common on virtual machines, on remote desktops, and with virtual displays such as Xvfb.
A virtual display cannot use a GPU, so with Xvfb the slow speed is expected.

**Fix.** First find out what is drawing the images.
When the 3D window or a camera sensor starts, MetaDrive prints a line that contains ``Graphics driver:``.
The line shows the name of the graphics driver. If that name contains ``llvmpipe``, ``softpipe``, ``swrast`` or ``software``, the CPU is drawing.
On Linux you can also run ``glxinfo | grep "OpenGL renderer"`` and look for the same words.
On Ubuntu, if the command is missing, install it with ``sudo apt-get install mesa-utils``.

If the CPU is drawing, you have three options.

* For the 3D window, run MetaDrive on a machine with a GPU and a display.
* For camera sensors, run MetaDrive on a machine with a GPU and its driver. See :ref:`install_headless`.
* If you only want to watch the drive, use the 2D top-down view.

`Issue 803 <https://github.com/metadriverse/metadrive/issues/803>`_ shows an example.


The road is grey on Windows
===========================

**Cause.** On a laptop with two GPUs, Windows may run MetaDrive on the weaker one.

**Fix.** One user reports that selecting the NVIDIA GPU for Python in the NVIDIA control panel fixes it.
See `issue 774 <https://github.com/metadriverse/metadrive/issues/774>`_.


The sky looks folded or skewed on macOS
=======================================

**Cause.** Release 0.4.3 and the releases before it have this bug.
Release 0.5.0 has the fix. The code on GitHub also has the fix.
An installation from GitHub can still report the version number 0.4.3, even when it has the fix.
So for an installation from GitHub, the version number does not tell you whether you have the fix.

**Fix.** If you used the three commands on the installation page, you installed from GitHub.
Then run ``git pull`` in the cloned folder.
If you used ``pip install metadrive-simulator``, run ``pip install --upgrade metadrive-simulator``.
See `issue 872 <https://github.com/metadriverse/metadrive/issues/872>`_.


Running your code
#################

``AssertionError: Can not call this API after engine initialization!``
======================================================================

**Cause.** Your program created a second MetaDrive environment while the first one was active.
Only one environment can be active in a Python process.

**Fix.** Call ``close`` on the first environment before you create the second,
or run each environment in its own process. See :ref:`getting_start`.


``AssertionError: Agents: 0 != Num_agents: 1``
==============================================

**Cause.** Your program created two environments, then called ``reset`` on both.
This breaks the same rule as the entry above.

**Fix.** Call ``close`` on the first environment before you call ``reset`` on the second.


``AttributeError: 'NoneType' object has no attribute 'before_step'``
====================================================================

**Cause.** You called ``step`` on an environment that is not active.
Either you have not called ``reset`` yet, or ``close`` was called.

**Fix.** Call ``reset`` before ``step``.


``AssertionError: scenario_index (seed) should be in [0:10)``
=============================================================

**Cause.** You called ``env.reset(seed=...)`` with a seed that the environment does not have.
The message shows the allowed range. In this example, the seeds 0 to 9 are allowed.

**Fix.** Use a seed inside the range, or make the range larger with the settings ``start_seed`` and ``num_scenarios``.


``ValueError: Cannot import GymWrapper``
========================================

**Cause.** ``createGymWrapper`` needs the ``gym`` package, which MetaDrive does not install by default.

**Fix.** Run ``pip install -e ".[gym]"`` inside the cloned folder.
If you installed the release from PyPI, run ``pip install "metadrive-simulator[gym]"`` instead.


``zsh: no matches found: .[gym]``
=================================

**Cause.** The zsh shell, which is the default on macOS, treats square brackets as a pattern.

**Fix.** Put the argument in quotes: ``pip install -e ".[gym]"``.


MetaDrive prints too many messages
==================================

**Fix.** Create the environment with ``MetaDriveEnv(dict(log_level=50))``.
MetaDrive then prints only critical errors. See `Logging <log_msg.html>`_.


Still stuck?
############

Search the `existing issues <https://github.com/metadriverse/metadrive/issues>`_ first.
If you find nothing, open a new issue and include:

* your operating system and Python version;
* how you installed MetaDrive, from GitHub or from PyPI;
* whether the machine has a display and a GPU;
* the command or script you ran;
* everything the terminal printed, as text.
