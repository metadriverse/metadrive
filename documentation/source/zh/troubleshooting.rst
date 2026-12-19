.. 本页是 troubleshooting.rst 的中文版，对应 pull request #962 合并时的英文版。
   英文版有改动时，请同步修改本页，并把这里改成那个 pull request 的编号。

.. _troubleshooting_zh:

################################
常见问题排查
################################

本页列出用户最常报告的问题。每一条的标题是报错信息或者现象。标题下面给出原因和解决办法。

有些解决办法来自用户的反馈，维护者没有验证过。这样的条目里会注明。

在本页里，\ *克隆文件夹*\ 指 ``git clone`` 创建的那个 ``metadrive`` 文件夹。

除了“安装 MetaDrive”和“快速上手”，本页链接到的其他页面目前只有英文版。


安装
################################

``ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)``
======================================================================================

**原因。**\ 你在克隆文件夹的上一级文件夹里运行了命令，或者你的脚本保存在那里。在那个文件夹里，Python 会找到克隆文件夹，并把它错当成 MetaDrive 这个包。使用本文档的 ``pip install -e .`` 安装方式时会出现这个问题。

**解决办法。**\ 请在克隆文件夹里运行命令和保存脚本。换到一个和 MetaDrive 无关的文件夹也可以。


``ImportError: libxcb.so.1: cannot open shared object file``
============================================================

**现象。**\ ``import metadrive`` 因为 ``ImportError`` 而停止，错误消息里有一个库文件的名字。这个文件是 ``libxcb.so.1``、``libgthread-2.0.so.0`` 或者 ``libGL.so.1``。你看到的是哪一个，取决于系统里已经装了什么。

**原因。**\ MetaDrive 会导入 OpenCV，而 OpenCV 需要操作系统里的图形库。精简的 Linux 系统里没有这些库。Docker 镜像 ``python:3.11-slim`` 和 ``ubuntu:22.04`` 就是这样的系统。

**解决办法。**\ 在 Debian 和 Ubuntu 上，安装两个系统包。这两条命令需要 root 权限： ::

    apt-get update
    apt-get install -y libgl1 libglib2.0-0

装好之后，``import metadrive`` 可以正常运行，不开 3D 窗口的环境也能运行。这个办法只在上面两个 Docker 镜像里验证过，没有在其他 Linux 系统上验证过。如果要在这样的机器上使用相机传感器，请看\ :ref:`install_headless_zh`。


``pip`` 装到了旧版的 MetaDrive
================================================================

**现象。**\ 你是用 ``pip install metadrive-simulator`` 安装的 MetaDrive。运行本文档里的例子时，Python 找不到它们，或者它们运行失败。运行 ``pip show metadrive-simulator``，它打印的版本号低于 0.5.0。

**原因。**\ 你是在 0.5.0 版发布之前安装的。0.5.0 版发布于 2026 年 12 月。在那之前，PyPI 上最新的版本是 2024 年 12 月的 0.4.3。而且从 0.3 版到 0.4.3 版，每个版本都声明自己需要 3.12 以下的 Python。在 Python 3.12 或更新的版本上，``pip`` 就跳过了这些版本，装上了 2022 年的 0.2.6.0。

**解决办法。**\ 运行 ``pip install --upgrade metadrive-simulator``。然后再运行一次 ``pip show metadrive-simulator``。它应该打印 0.5.0 或更新的版本号。GitHub 上有一些修复是在 0.5.0 版发布之后做的。如果用发布版运行本文档的例子还是失败，请按\ :ref:`安装页面 <install_zh>`\ 的方法从 GitHub 安装。


素材下载不下来
================================================================

**现象。**\ 出现下面两种情况之一。

* 程序在下载素材时因为网络错误而停止。
* 程序打印 ``Another instance of this program is already running. Wait for the asset pulling finished from another program...``。过一会儿它停下来，报错 ``ValueError: Assets folder does not exist!``。

**原因。**\ MetaDrive 从 GitHub 下载素材。第一种情况说明你的机器连不上 GitHub，或者下载被中断了。

第二种情况出现在素材还不存在、而你同时启动了好几个 MetaDrive 程序的时候。其中一个程序负责下载素材。其他程序都会打印这条消息，一直等到第一个程序释放它的锁，然后继续运行。如果第一个程序下载失败，素材文件夹就不存在，其他程序都会停下来，报这个 ``ValueError``。

**解决办法。**\ 停掉所有 MetaDrive 程序。然后只用一个程序把素材下载一次： ::

    python -m metadrive.pull_asset --update

等这条命令运行结束，再重新启动你的程序。

如果你的机器连不上 GitHub，就手动拷贝素材：

#. 用 ``pip show metadrive-simulator`` 查出你的 MetaDrive 版本。``Version:`` 那一行就是版本号。
#. 在另一台机器上打开 `release 页面 <https://github.com/metadriverse/metadrive/releases>`_。找到版本号相同的那个 release，下载其中的 ``assets.zip``。
#. 把这个文件拷到你的机器上。在克隆文件夹里的 ``metadrive`` 文件夹中解压它。如果你装的是 PyPI 上的发布版，请先看 ``pip show metadrive-simulator`` 输出里的 ``Location:`` 一行。它给出一个文件夹，请在这个文件夹里的 ``metadrive`` 文件夹中解压。这个文件夹就是 ``pull_asset.py`` 所在的文件夹。解压之后，这个文件夹里必须有 ``assets/version.txt`` 这个文件。如果你得到的是 ``assets/assets/version.txt``，请把里面那层 ``assets`` 文件夹往上移一级。


3D 窗口、相机和画面渲染
################################

2D 俯视图在任何机器上都能用。相机传感器需要 GPU 或者虚拟显示器。3D 窗口需要 GPU 和显示器。这一节的大多数问题都和相机传感器、3D 窗口有关。


``Exception: Could not open window.``
=====================================

**原因。**\ MetaDrive 想渲染 3D 画面，但是机器做不到。机器没有装 GPU 驱动，或者程序连不上显示器时，就会出现这个错误。这两种情况在服务器上、Docker 容器里和 SSH 会话里都很常见。使用 ``use_render=True`` 或者相机传感器时会出现这个错误。

**解决办法。**\ 根据你的目标，选择对应的情况。

* *你的工作用不到 3D 图像。*\ 把 ``use_render=True`` 从设置里去掉。使用默认的观测，并用 2D 俯视图来查看发生了什么。:ref:`快速上手 <getting_start_zh>`\ 讲了怎么做。
* *你需要在有 GPU 的服务器上得到相机图像。*\ 运行 ``nvidia-smi``。如果它报错，说明缺少 GPU 驱动，需要服务器的管理员来安装。
* *你需要在没有 GPU 的机器上得到相机图像。*\ 启动一个虚拟显示器，命令如下： ::

      sudo apt-get install xvfb
      Xvfb :0 -screen 0 1280x1024x24 &
      export DISPLAY=:0

  我们的自动测试在 Ubuntu 上就是这样做的，没有在其他系统上测试过。这时画面由 CPU 渲染，所以很慢。MetaDrive 会打印一条包含 ``MetaDrive is rendering on the CPU`` 的警告。使用虚拟显示器时，出现这条警告是正常的。

装好 GPU 驱动或者启动虚拟显示器之后，请运行 ``python -m metadrive.examples.verify_headless_installation``，测试相机传感器能不能用。

其他用户还报告过两个相关的错误。维护者没有验证过这些解决办法。

* ``libGL error: failed to open swrast``：系统找不到它的软件图形库。`Issue 654 <https://github.com/metadriverse/metadrive/issues/654>`_ 里有一位用户用来解决它的命令。
* 在服务器上使用相机传感器时出现 ``tonemap_quad is None``：见 `issue 632 <https://github.com/metadriverse/metadrive/issues/632>`_。


3D 窗口或相机图像非常慢
================================================================

**现象。**\ ``python -m metadrive.examples.profile_metadrive`` 显示每秒几百步或者更多，但是 3D 窗口或相机图像每秒只有几帧。MetaDrive 可能还会打印一条包含 ``MetaDrive is rendering on the CPU`` 的警告。

**原因。**\ 渲染图像的是 CPU，不是 GPU。这在虚拟机上、远程桌面里，以及使用 Xvfb 这类虚拟显示器时很常见。虚拟显示器用不了 GPU，所以使用 Xvfb 时速度慢是正常的。

**解决办法。**\ 先弄清楚是谁在渲染图像。3D 窗口或相机传感器启动时，MetaDrive 会打印一行包含 ``Graphics driver:`` 的信息。这一行写着图形驱动的名字。如果名字里有 ``llvmpipe``、``softpipe``、``swrast`` 或 ``software``，说明是 CPU 在渲染。在 Linux 上，你也可以运行 ``glxinfo | grep "OpenGL renderer"``，看输出里有没有这几个词。在 Ubuntu 上，如果没有这条命令，用 ``sudo apt-get install mesa-utils`` 安装它。

如果是 CPU 在渲染，有三种办法。

* 要用 3D 窗口，请换一台有 GPU 和显示器的机器来运行 MetaDrive。
* 要用相机传感器，请换一台有 GPU 并且装好了驱动的机器。见\ :ref:`install_headless_zh`。
* 如果只是想看车是怎么开的，请改用 2D 俯视图。

`Issue 803 <https://github.com/metadriverse/metadrive/issues/803>`_ 里有一个例子。


在 Windows 上路面是灰色的
================================================================

**原因。**\ 在有两块 GPU 的笔记本电脑上，Windows 可能用较弱的那一块来运行 MetaDrive。

**解决办法。**\ 有一位用户反馈，在 NVIDIA 控制面板里为 Python 选择 NVIDIA GPU 可以解决这个问题。见 `issue 774 <https://github.com/metadriverse/metadrive/issues/774>`_。


在 macOS 上天空看起来折叠或歪斜
================================================================

**原因。**\ 0.4.3 版和它之前的版本有这个 bug。0.5.0 版修好了这个 bug。GitHub 上的代码也修好了。不过，从 GitHub 安装的代码即使已经有这个修复，报出的版本号也可能仍然是 0.4.3。所以从 GitHub 安装时，只看版本号，分不出你的代码有没有这个修复。

**解决办法。**\ 如果你用的是安装页面上的三条命令，你就是从 GitHub 安装的。这时请在克隆文件夹里运行 ``git pull``。如果你用的是 ``pip install metadrive-simulator``，请运行 ``pip install --upgrade metadrive-simulator``。见 `issue 872 <https://github.com/metadriverse/metadrive/issues/872>`_。


运行你的代码
################################

``AssertionError: Can not call this API after engine initialization!``
======================================================================

**原因。**\ 第一个 MetaDrive 环境还在运行时，你的程序又创建了第二个环境。一个 Python 进程里同时只能运行一个环境。

**解决办法。**\ 在创建第二个环境之前，先对第一个环境调用 ``close``，或者让每个环境在自己的进程里运行。见\ :ref:`快速上手 <getting_start_zh>`。


``AssertionError: Agents: 0 != Num_agents: 1``
==============================================

**原因。**\ 你的程序创建了两个环境，然后对两个都调用了 ``reset``。这和上一条违反的是同一条规则：一个 Python 进程里同时只能运行一个环境。

**解决办法。**\ 在对第二个环境调用 ``reset`` 之前，先对第一个环境调用 ``close``。


``AttributeError: 'NoneType' object has no attribute 'before_step'``
====================================================================

**原因。**\ 你对一个没有在运行的环境调用了 ``step``。要么是你还没有调用 ``reset``，要么是你已经调用过 ``close``。

**解决办法。**\ 在 ``step`` 之前先调用 ``reset``。


``AssertionError: scenario_index (seed) should be in [0:10)``
=============================================================

**原因。**\ 你调用 ``env.reset(seed=...)`` 时用了一个环境没有的 seed。报错信息里给出了允许的范围。在这个例子里，允许的 seed 是 0 到 9。

**解决办法。**\ 使用范围以内的 seed，或者用 ``start_seed`` 和 ``num_scenarios`` 这两个配置项把范围扩大。


``ValueError: Cannot import GymWrapper``
========================================

**原因。**\ ``createGymWrapper`` 需要 ``gym`` 这个包，而 MetaDrive 默认不安装它。

**解决办法。**\ 在克隆文件夹里运行 ``pip install -e ".[gym]"``。如果你装的是 PyPI 上的发布版，请改为运行 ``pip install "metadrive-simulator[gym]"``。


``zsh: no matches found: .[gym]``
=================================

**原因。**\ zsh 是 macOS 默认的 shell。它把方括号当作文件名匹配的符号。

**解决办法。**\ 给参数加上引号：``pip install -e ".[gym]"``。


MetaDrive 打印的消息太多
================================================================

**解决办法。**\ 用 ``MetaDriveEnv(dict(log_level=50))`` 创建环境。这样 MetaDrive 只打印严重错误。见 `Logging <../log_msg.html>`_。


还是解决不了？
################################

请先搜索\ `已有的 issue <https://github.com/metadriverse/metadrive/issues>`_。如果没有找到答案，请开一个新的 issue，并写上：

* 你的操作系统和 Python 版本；
* 你是怎么安装 MetaDrive 的，从 GitHub 还是从 PyPI；
* 机器有没有显示器和 GPU；
* 你运行的命令或脚本；
* 终端打印的全部内容，请以文字形式粘贴。
