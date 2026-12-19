.. _release:

##############################
Releases, versions and assets
##############################

This page explains what a MetaDrive release is and how the version number and the assets belong together.
It also shows how to check which version you have and how to repair the assets.
The last section is for maintainers who publish a release.

The *assets* are the 3D models, textures and sample maps that MetaDrive needs. They are not part of the source code.


What a release contains
#######################

A release has a version number, for example 0.5.0. A release consists of three things.

* **The package on PyPI.** Its name is ``metadrive-simulator``. ``pip install metadrive-simulator`` installs the newest release.
  The package holds the code and the examples. It does not hold the assets.
* **The GitHub release.** Its tag is ``MetaDrive-`` followed by the version number, for example ``MetaDrive-0.5.0``.
  You find all of them on the `release page <https://github.com/metadriverse/metadrive/releases>`_.
* **The file assets.zip.** It is attached to the GitHub release. It holds the assets for this version.
  The GitHub release also holds copies of the two PyPI files.

The version number is stored in one place in the code: the variable ``VERSION`` in the file ``metadrive/version.py``.


The release and the code on GitHub
##################################

There are two ways to install MetaDrive, and they give you different code.

* ``pip install metadrive-simulator`` gives you the newest release. The code of a release does not change.
* ``git clone`` followed by ``pip install -e .`` gives you the newest code on GitHub. :ref:`install` shows both ways.

The code on GitHub normally reports the version number of the newest release.
It can still contain fixes that were made after that release.
So the version number alone does not tell you which of the two you have.
The next section shows how to tell them apart.


Check which version you have
############################

Run this command::

    pip show metadrive-simulator

The line ``Version:`` shows the version number.

If you installed from a cloned folder with ``pip install -e .``, the output also has a line that starts with ``Editable project location:``.
That line shows the cloned folder.
If you installed the release from PyPI, this line is missing.
Old versions of pip do not print this line.

You can also read the version in Python::

    from metadrive.version import VERSION, asset_version

    print(VERSION)          # the version of the code, for example 0.5.0
    print(asset_version())  # the version of the assets on your disk

``asset_version()`` fails with an error if the assets are not on your disk yet.
MetaDrive has no attribute ``metadrive.__version__``.

MetaDrive also prints both numbers.
It prints the first line when you create the environment, and the second line in the first ``env.reset()`` if the assets are up to date.
Both lines are hidden if you set ``log_level`` above ``logging.INFO``::

    [INFO] MetaDrive version: 0.5.0
    [INFO] Assets version: 0.5.0


How the version number selects the assets
#########################################

MetaDrive downloads the assets from this address, where ``x.y.z`` is the value of ``VERSION``::

    https://github.com/metadriverse/metadrive/releases/download/MetaDrive-x.y.z/assets.zip

So version 0.5.0 always downloads the ``assets.zip`` of the GitHub release ``MetaDrive-0.5.0``.

The assets on your disk carry their own version number. It is the first line of the file ``assets/version.txt``.

MetaDrive checks the assets when it creates its engine. That happens in the first ``env.reset()`` of each environment.
Creating the environment object does not check them.
The check has three possible results.

* **The assets folder does not exist.** MetaDrive prints ``Assets folder doesn't exist. Begin to download assets...`` and downloads the assets.
* **The assets have a different version than the code, or a texture that MetaDrive needs is missing.** MetaDrive prints a line like
  ``Assets outdated! Current: 0.4.3, Expected: 0.5.0. Updating the assets ...``.
  It then downloads the assets again and replaces the whole assets folder.
  If only the texture is missing, the line shows the same version twice.
* **The two versions are the same.** MetaDrive prints ``Assets version: 0.5.0`` and downloads nothing.


Where the assets are stored
###########################

The assets are in the folder ``assets`` inside the package folder ``metadrive``.
The package folder is the folder that contains ``pull_asset.py``.

* **If you installed from a cloned folder,** the package folder is ``metadrive`` inside the cloned folder.
  Git ignores the ``assets`` folder, so the assets never show up in ``git status``.
* **If you installed the release from PyPI,** the package folder is ``metadrive`` inside the folder
  that the line ``Location:`` of ``pip show metadrive-simulator`` shows.

The download is about 130 MB. The unpacked folder takes about 170 MB.

``pip uninstall metadrive-simulator`` does not remove the assets of a release installation.
The folder ``metadrive/assets`` stays in the ``Location:`` folder. To free the disk space, delete it by hand.


After an upgrade
################

``pip install --upgrade metadrive-simulator`` replaces the code. It leaves the old assets folder in place.
If you run one program at a time, you do not need to do anything about that.
The first ``env.reset()`` after the upgrade finds that the assets are outdated and downloads the new ones, as described above.
If you start many MetaDrive programs at once, for example the workers of a training script, run
``python -m metadrive.pull_asset --update`` once after the upgrade, before you start them.

The same happens in a cloned folder after ``git pull``, if the pull changes the version number.


Download the assets yourself
############################

The commands to download the assets yourself are in :ref:`install:The assets`.

Both commands may first print a ``RuntimeWarning`` that mentions ``sys.modules``. You can ignore it.

If your machine cannot reach GitHub, you can copy the assets by hand.
The entry "The assets do not download" in :ref:`troubleshooting` shows the steps.


Several programs at the same time
#################################

Suppose you start several MetaDrive programs at once and the assets are not there yet.
This happens, for example, when a training script starts many worker processes on a new machine.

A program that downloads the assets holds a lock file named ``assets.lock`` in the package folder.
A second program tries to get the lock for one second.
If it cannot get the lock, it does not download. It prints this line::

    Another instance of this program is already running. Wait for the asset pulling finished from another program...

It then waits until the first program releases the lock, and it does not touch the files of the first program.
This also holds for an update, when an older ``assets`` folder is still there.
When the lock is free, the waiting program continues with the assets of the first program.
If the assets folder is missing afterwards, the waiting program stops with a ``ValueError`` that says so.
This happens when the download in the first program failed on a first install.
In an update where the download in the first program failed, the old assets are still there, and the waiting program continues with them.
On Linux and macOS, the lock file ``assets.lock`` stays in the package folder afterwards. This is on purpose.
On Windows, the ``filelock`` package removes the lock file when the lock is released.
To avoid the wait altogether, run ``python -m metadrive.pull_asset`` once before you start many programs.


The version in exported scenario files
######################################

``env.export_scenarios`` stores the version of the code in every scenario that it writes.
The value is in the key ``"version"`` and looks like ``MetaDrive v0.5.0``.
`Record and Replay <record_replay.html#export-recordings-as-scenario-files>`_ explains ``env.export_scenarios``.


For maintainers: publishing a release
#####################################

The release is built and published by the GitHub workflow in
`.github/workflows/release.yml <https://github.com/metadriverse/metadrive/blob/main/.github/workflows/release.yml>`_.
The steps for a maintainer are written at the end of
`setup.py <https://github.com/metadriverse/metadrive/blob/main/setup.py>`_.
Read both before you publish.
They also explain why the tests of the version change fail until the release is published,
and where the workflow takes ``assets.zip`` from.
