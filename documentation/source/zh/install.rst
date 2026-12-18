.. 本页是 install.rst 的中文版，对应 pull request #962 合并时的英文版。
   英文版有改动时，请同步修改本页，并把这里改成那个 pull request 的编号。

.. _install_zh:

################################
安装 MetaDrive
################################

本页讲怎么安装 MetaDrive，以及怎么检查它能不能正常工作。大多数读者只需要读“安装要求”、“安装步骤”和“检查安装”这三节。

除了“快速上手”和“常见问题排查”，本页链接到的其他页面目前只有英文版。


安装要求
################################

* **Python 3.10 到 3.12。**\ 我们的自动测试在 3.10 和 3.12 上运行。其他版本没有测试过。
* **Linux、Windows 或 macOS。**
* **git**，从 GitHub 安装时需要。
* **大约 1 GB 的空闲磁盘空间。**
* 运行仿真、使用默认的观测、使用 2D 俯视图，**都不需要 GPU，也不需要显示器**。观测（observation）是你的程序收到的数据，描述的是你控制的那辆车的情况。

3D 窗口需要显示器和 GPU。相机传感器需要 GPU。没有 GPU 时，它们也能在虚拟显示器上运行，但是很慢。虚拟显示器是一个模仿屏幕的程序。详见\ :ref:`install_headless_zh`。


安装步骤
################################

我们建议使用 Python 虚拟环境，比如用 ``conda`` 或 ``venv`` 创建的虚拟环境。Python 虚拟环境是一套单独的 Python 包。把 MetaDrive 装在里面，就不会影响你的其他项目。创建一个虚拟环境并激活它： ::

    python3 -m venv metadrive-venv
    source metadrive-venv/bin/activate

在 Windows 上，第二条命令是 ``metadrive-venv\Scripts\activate``。

然后运行下面三条命令： ::

    git clone https://github.com/metadriverse/metadrive.git
    cd metadrive
    pip install -e .

第一条命令会创建一个名叫 ``metadrive`` 的文件夹。本文档把它叫作\ *克隆文件夹*。

.. note:: 你也可以用 ``pip install metadrive-simulator`` 从 PyPI 安装最新的发布版。0.5.0 版发布于 2026 年 12 月。

  * 如果你想用一个固定的版本，并且不打算修改 MetaDrive 的代码，就选发布版。要装这个确切的版本，请运行 ``pip install metadrive-simulator==0.5.0``。
  * 如果你想用最新的代码，就用上面的三条命令。本文档讲的就是这份代码。GitHub 上的一些修复可能还没有进入发布版。

  用发布版时没有克隆文件夹。本页的命令可以在任何文件夹里运行。下面有几步写着“在克隆文件夹里运行”。用发布版时，这几步请改用这些命令：``pip install "metadrive-simulator[gym]"``、``pip install "metadrive-simulator[cuda]"`` 和 ``python -m metadrive.examples.verify_image_observation --cuda``。

  用发布版时，MetaDrive 把素材放在安装好的包里的 ``metadrive/assets`` 文件夹。``pip show metadrive-simulator`` 输出里的 ``Location:`` 一行，就是这个包所在的位置。


检查安装
################################

留在克隆文件夹里，运行： ::

    python -m metadrive.examples.profile_metadrive

第一次运行时会下载素材（assets），也就是大约 130 MB 的 3D 模型、贴图和示例地图。之后，脚本让一辆车跑 10,000 个仿真步。它不打开任何窗口。每跑 100 步，它打印这样一行： ::

    Finish 100/10000 simulation steps. Time elapse: 0.2588. Average FPS: 808.1542, Average number of vehicles: 4.0000

最后一行给出总用时和平均 FPS。这里的 FPS 指每秒运行多少个仿真步。它只计算 ``env.step`` 花的时间，不包括 ``env.reset`` 加载新场景的时间。按 808 FPS 算，100 步大约需要 0.12 秒。上面那一行里的 ``Time elapse`` 是 0.26 秒，因为它还包括 reset 的时间。训练时还要算上 reset 的时间，所以训练的速度比这个数慢。这个数是几百或者更高，都算正常。如果你看到了这些行，MetaDrive 就装好了。如果没有看到，请看\ :ref:`常见问题排查 <troubleshooting_zh>`。

.. warning:: 请留意你当前所在的文件夹。假设你是在 ``~/code`` 里运行 ``git clone`` 的。那么克隆文件夹就是 ``~/code/metadrive``。

  * 请在 ``~/code/metadrive`` 里运行命令和保存你自己的脚本。换到一个和 MetaDrive 无关的文件夹也可以。
  * 不要在 ``~/code`` 里运行命令或保存脚本。在那里，Python 会把克隆文件夹错当成 MetaDrive 这个包，然后报错 ``ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)``。


素材
################################

素材是 MetaDrive 需要的 3D 模型、贴图和示例地图。它们不包含在源代码里。你第一次运行任何 MetaDrive 程序时，MetaDrive 会从 `GitHub 的 release 页面 <https://github.com/metadriverse/metadrive/releases>`_\ 下载素材。下载的文件大约 130 MB。解压后大约 170 MB，放在克隆文件夹里的 ``metadrive/assets`` 文件夹中。用 PyPI 上的发布版时，这个文件夹是安装好的包里的 ``metadrive/assets``。

你也可以自己下载素材： ::

    python -m metadrive.pull_asset

如果素材已经存在，这条命令会打印 ``Fail to update assets. Assets already exists``，并且什么都不改。这是正常的。

如果素材损坏了或者过期了，可以重新下载： ::

    python -m metadrive.pull_asset --update

如果你的机器连不上 GitHub，请看\ :ref:`常见问题排查 <troubleshooting_zh>`，那里讲了怎么手动拷贝素材。

版本号和素材怎么对应、升级之后会发生什么，请看\ :ref:`发布、版本和素材 <release>`。那一页目前只有英文版。


.. _install_headless_zh:

没有显示器的服务器和其他机器
########################################################

没有显示器的机器通常叫作 *headless* 机器。服务器、Docker 容器和 Colab 都属于这种机器。下表列出哪些功能需要 GPU 或显示器。

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - 你用的功能
     - 需要 GPU
     - 需要显示器
   * - 不渲染画面，这是默认情况
     - 不需要
     - 不需要
   * - 2D 俯视图
     - 不需要
     - 不需要
   * - 相机传感器
     - 需要。也可以用虚拟显示器代替，但是很慢。
     - 不需要
   * - 3D 窗口
     - 需要
     - 需要

不渲染画面时，观测是一个由数字组成的向量。agent 是负责选择动作的程序。用这种观测就可以训练强化学习（RL）的 agent。2D 俯视图是从正上方画出的道路和车辆。:ref:`快速上手 <getting_start_zh>`\ 讲了怎么把它存成 GIF。

相机传感器需要 OpenGL。OpenGL 是程序渲染 3D 图形时使用的标准接口。

在没有显示器的机器上渲染相机图像，叫作 *headless rendering*。有两种做法，它们的速度差别很大。

* **有 GPU。**\ 图像由 GPU 渲染。这是快的做法。在装有 NVIDIA GPU 的机器上，运行 ``nvidia-smi`` 可以检查驱动有没有装好。
* **没有 GPU。**\ 启动一个虚拟显示器，比如 Xvfb。:ref:`常见问题排查 <troubleshooting_zh>`\ 讲了怎么启动它。虚拟显示器用不了 GPU，所以每张图像都由 CPU 渲染。这样很慢。可以用它来检查你的代码能不能跑通，不要用它来训练。

相机传感器或 3D 窗口启动时，MetaDrive 会打印一行包含 ``Graphics driver:`` 的信息。这一行写着图形驱动的名字。如果名字里有 ``llvmpipe``、``softpipe``、``swrast`` 或 ``software``，说明是 CPU 在渲染。这时 MetaDrive 还会打印一条包含 ``MetaDrive is rendering on the CPU`` 的警告。使用虚拟显示器时，出现这条警告是正常的。想让图像变快，请换一台有 GPU 并且装好了驱动的机器。

要检查相机传感器在你的机器上能不能用，请运行： ::

    python -m metadrive.examples.verify_headless_installation

脚本会把图片 ``main_camera_from_observation.png`` 存到克隆文件夹里的 ``metadrive/examples`` 文件夹中。脚本会打印出它保存图片的文件夹。你的训练代码收到的就是这张图。如果它看起来像下面这张图，相机传感器就能用。

.. image:: ../figs/main_camera_from_observation.png
  :width: 400
  :align: center

|

脚本还会存第二张图 ``main_camera_from_buffer.png``。它是调试用的，可以不管。

脚本默认测试主相机，也就是车后方的那台相机。加上 ``--camera rgb`` 或 ``--camera depth`` 可以测试别的相机。这时图片的名字是 ``rgb_camera_from_observation.png`` 或 ``depth_camera_from_observation.png``。

如果脚本报错 ``Could not open window`` 并停止，请看\ :ref:`常见问题排查 <troubleshooting_zh>`。


可选：旧的 gym API
################################

MetaDrive 遵循 `Gymnasium <https://gymnasium.farama.org/>`_，它是 RL 环境的标准接口。使用 Gymnasium 时，``env.step`` 返回五个值。一些较旧的训练代码用的是更早的 ``gym`` 包，那里的 ``env.step`` 返回四个值。要运行这样的代码，请把 ``gym`` 和 MetaDrive 一起安装。在克隆文件夹里运行： ::

    pip install -e ".[gym]"

然后按\ :ref:`快速上手 <getting_start_zh>`\ 里的方法，用 ``createGymWrapper`` 把环境类包一层。


.. _install_render_cuda_zh:

可选：让相机图像留在 GPU 上
########################################################

默认情况下，MetaDrive 把每张相机图像从 GPU 拷贝到内存，再以 NumPy 数组的形式返回。这次拷贝很慢。打开 ``image_on_cuda`` 这个配置项后，图像会留在 GPU 上，你的代码可以直接把它交给 PyTorch，不需要拷贝。读取相机图像会快好几倍。在有些机器上，能快十倍以上。`Issue 306 <https://github.com/metadriverse/metadrive/issues/306>`_ 里有实测数据。

只有当你自己的训练代码在 GPU 上读取图像时，这个配置项才有用。这时观测里的图像是 CuPy 数组，不是 NumPy 数组。有些库只接受 NumPy 格式的观测，比如 stable-baselines3。用这类库时，需要你自己写额外的代码。

要求：

* Linux 或 Windows
* 支持 CUDA 12 的 NVIDIA GPU。下面第一步会安装一些额外的包，其中有 ``cuda-python`` 12.1.0。
* OpenGL 4.3 或更新的版本

步骤：

#. 安装额外的包。在克隆文件夹里运行： ::

    pip install -e ".[cuda]"

#. 安装 `PyTorch <https://pytorch.org/get-started/locally/>`_ 和 `CuPy <https://docs.cupy.dev/en/stable/install.html>`_。请选择和你的 CUDA 版本匹配的安装包。

#. 检查结果： ::

    cd metadrive/examples
    python verify_image_observation.py --cuda

脚本要运行一段时间。如果最后有一行以 ``Test Successful`` 开头，这个配置项就能用。它上面以 ``FPS:`` 开头的那一行给出了速度。加上 ``--render`` 可以在窗口里看到图像。去掉 ``--cuda`` 可以测出不用这个配置项时的速度。用 ``--camera`` 选择传感器：``main``、``rgb``、``depth`` 或 ``semantic``。默认值是 ``main``。

要在自己的代码里使用这个配置项，请在创建环境时同时传入 ``image_observation=True`` 和 ``image_on_cuda=True``。`Observation <../obs.html>`_ 页面讲解了图像观测。

在服务器上，你也可以用 ``python -m metadrive.examples.verify_headless_installation --cuda`` 来测试这个配置项。加上 ``--cuda`` 时，保存的图片文件名以 ``_cuda`` 结尾，比如 ``main_camera_from_observation_cuda.png``。

.. note:: 在 Windows 上，执行第一步时，``PyOpenGL-accelerate`` 这个包有时会编译失败。有用户反馈，换用较旧的 Python 版本可以避开这个问题。维护者没有验证过这个办法。
