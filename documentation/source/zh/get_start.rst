.. 本页是 get_start.rst 的中文版，对应 pull request #958 合并时的英文版。
   英文版有改动时，请同步修改本页，并把这里改成那个 pull request 的编号。

.. _getting_start_zh:

################################
MetaDrive 快速上手
################################

本页讲最基础的内容。你会用键盘开一辆车，写出第一个脚本，并弄清楚脚本里每个数字的含义。请先按照\ :ref:`安装页面 <install_zh>`\ 装好 MetaDrive。

除了“安装 MetaDrive”和“常见问题排查”，本页链接到的其他页面目前只有英文版。


用键盘开车
################################

这一步会打开一个 3D 窗口，所以需要一台有显示器和 GPU 的机器。如果你用的是服务器，请直接跳到\ `写你的第一个脚本`_。

运行： ::

    python -m metadrive.examples.drive_in_single_agent_env

窗口打开后，车开始自己行驶。开车的是一个训练好的神经网络。我们把这叫作 *auto-drive* 模式。

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 按键
     - 作用
   * - ``T``
     - 在 auto-drive 模式和自己开车之间切换
   * - ``W`` ``A`` ``S`` ``D``
     - 加速、左转、刹车、右转。按下 ``T`` 之后这些键才起作用。
   * - ``R``
     - 加载另一条随机选出的道路。auto-drive 模式会关闭。按 ``T`` 可以重新打开。
   * - ``Q``
     - 切换到车后方的相机
   * - ``B``
     - 切换到地图上方的相机。在这个视角下，``W`` ``A`` ``S`` ``D`` 移动的是相机，不是车。按 ``Q`` 可以切回去。
   * - ``H``
     - 显示按键列表
   * - ``Esc``
     - 退出

另外两个需要显示器的例子： ::

    # Watch a map being generated, piece by piece
    python -m metadrive.examples.procedural_generation

    # Drive in a scenario recorded on real roads
    python -m metadrive.examples.drive_in_real_env

``procedural_generation`` 让你看着一张地图一块一块地生成出来。``drive_in_real_env`` 让你在真实道路上记录下来的场景里开车。


写你的第一个脚本
################################

MetaDrive 遵循 `Gymnasium <https://gymnasium.farama.org/>`_。Gymnasium 是强化学习（RL）环境的一套 Python 标准。它规定了 ``reset`` 和 ``step`` 这类函数的名字和返回值。所以大多数 RL 库可以直接使用 MetaDrive。

把下面的脚本存成 ``first_script.py``，放在克隆文件夹里，然后运行 ``python first_script.py``。如果你装的是 PyPI 上的发布版，放在任何文件夹里都可以。它不需要显示器，也不需要 GPU。

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv()
    obs, info = env.reset()
    for step in range(1000):
        action = env.action_space.sample()  # a random action
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print("The drive ended at step", step)
            obs, info = env.reset()
    env.close()

不会有窗口打开。脚本先打印几行日志。这一趟行驶结束时，它再打印一行，几秒钟后脚本结束。动作是随机的，车几乎不动。一趟行驶最多 1,000 步，所以这一行通常显示 step 999。有时车会提前开出道路。

下面解释这段脚本做了什么。

* ``MetaDriveEnv()`` 创建一个\ *环境*\ （environment）。环境是运行仿真的那个 Python 对象。
* 负责选择动作的程序叫作 *agent*。在这段脚本里，agent 选的是随机动作。在代码里，``env.agent`` 指的是 agent 开的那辆车，不是 agent 这个程序。
* 每调用一次 ``env.step``，就把一个\ *动作*\ （action）发给车，并让仿真前进 0.1 秒。

``env.step`` 返回五个值：

* ``obs`` 是\ *观测*\ （observation），也就是车感知到的信息。
* ``reward`` 是奖励。它是一个数，表示刚才这一步做得有多好。
* ``terminated``：车到达终点、发生碰撞或开出道路时，它的值是 ``True``。这时这一趟行驶就结束了。
* ``truncated``：达到步数上限时，它的值是 ``True``。这时这一趟行驶也结束了。
* ``info`` 是一个字典，里面是额外的细节。

一个 *episode* 就是一趟行驶，从开始一直到 ``terminated`` 或 ``truncated`` 变成 ``True``。在那之后，调用 ``env.reset`` 开始一个新的 episode。

你可以用\ *设置*\ 来改变环境的行为。设置写在一个字典里，创建环境时把这个字典传进去，比如 ``MetaDriveEnv(dict(horizon=500))``。字典里的每一项叫作一个配置项。下面几节会介绍最常用的配置项。

接下来的四节分别讲动作、观测、奖励，以及 episode 怎么结束。


动作
################################

一个动作是两个数，每个数都在 -1 到 1 之间。

* 第一个数是\ **转向**。1 表示车轮向左打到底，-1 表示向右打到底。
* 第二个数是\ **踏板**。正数表示踩油门。负数表示踩刹车。

比如，``env.step([0, 1])`` 让车笔直向前开，油门踩到底。

有些 RL 算法需要\ *离散*\ 的动作，也就是单个整数。这时请用 ``MetaDriveEnv(dict(discrete_action=True))`` 创建环境。动作就变成 0 到 24 之间的一个整数。转向有 5 个可选的值，踏板也有 5 个可选的值。转向和踏板各取一个值，一共有 25 种组合。每个整数代表其中一种。

更多内容见 `Action and Policy <../action.html>`_。


观测
################################

默认情况下，观测是一个由 259 个数组成的向量，每个数都在 0 到 1 之间。

* 其中 240 个数来自 Lidar。Lidar 测量车周围许多个方向上的距离。这里它看 240 个方向，最远能看到 50 米。
* 另外 19 个数描述车本身和它的路线。其中包括速度、方向盘转角、到道路两侧边缘的距离，以及路线上接下来几个点的方向。

这个向量算起来很快，而且不需要 GPU。

MetaDrive 也可以把相机图像或 2D 俯视图作为观测返回。见 `Observation <../obs.html>`_。


奖励
################################

默认的奖励鼓励车又快又安全地向前开。

* 每一步，车沿着车道每前进一米，就得 1 分。
* 每一步，车还会因为速度得到最多 0.1 分。以最高速度行驶时拿满 0.1 分。
* 如果车在这一步到了终点、开出了道路、或者碰到了车辆或物体，这一步就得不到上面两项奖励，而是得到一个固定的值：到终点是 +10，开出道路是 -5，碰到车辆或物体是 -5。
* 在 ``MetaDriveEnv`` 里，这三种情况都会结束 episode，所以这个固定的值就是最后一步的奖励。有些环境里碰撞不会结束 episode，比如 ``SafeMetaDriveEnv``。在这样的环境里，只要车还和车辆或物体接触，每一步都得 -5。
* 如果 episode 是因为达到步数上限而以 ``truncated`` 结束的，最后一步和其他步一样计分。

每个数都可以用一个配置项来修改，比如 ``success_reward`` 和 ``out_of_road_penalty``。见 `Reward, Cost, Termination and Step Information <../reward_cost_done.html>`_。


episode 怎么结束
################################

下面几种情况会让 ``terminated`` 变成 ``True``：

* 车到达终点。
* 车开出道路。压过实线也算开出道路。
* 车撞到另一辆车、交通锥之类的物体、建筑物，或者行人。

撞到建筑物或行人会结束 episode，但不会改变这一步的奖励和 cost。

episode 达到步数上限时，``truncated`` 变成 ``True``。上限是 1,000 步，相当于行驶 100 秒。``horizon`` 这个配置项可以修改它。

``info`` 字典会告诉你发生的是哪种情况。下面是最常用的几项：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 条目
     - 含义
   * - ``info["arrive_dest"]``
     - 车到达终点时是 ``True``
   * - ``info["out_of_road"]``
     - 车开出道路时是 ``True``
   * - ``info["crash_vehicle"]``
     - 车撞到另一辆车时是 ``True``
   * - ``info["crash_object"]``
     - 车撞到交通锥之类的物体时是 ``True``
   * - ``info["max_step"]``
     - episode 达到步数上限时是 ``True``
   * - ``info["cost"]``
     - 车在道路外面，或者碰到车辆或物体时，这一步的值是 1，否则是 0。这个数叫作 cost（代价）。Safe RL（安全强化学习）是一类训练方法，它们的目标是让这个数尽量小。
   * - ``info["velocity"]``
     - 车的速度，单位是米每秒
   * - ``info["route_completion"]``
     - 路线已经开完的比例，从 0 到 1


看看车在做什么
################################

2D 俯视图是从正上方画出的道路和车辆。它不需要显示器，也不需要 GPU。下面这段脚本把油门踩到一半，不打方向盘。大约 90 步之后车开出道路，episode 结束。脚本把这趟行驶存成当前文件夹里的 ``drive.gif``。

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv()
    obs, info = env.reset()
    for step in range(200):
        obs, reward, terminated, truncated, info = env.step([0, 0.5])
        env.render(mode="topdown", window=False, screen_record=True, screen_size=(500, 500))
        if terminated or truncated:
            break
    env.top_down_renderer.generate_gif("drive.gif")
    env.close()

``window=False`` 告诉 MetaDrive 不要打开窗口。``screen_record=True`` 告诉它保留每一帧，用来生成 GIF。其他选项见 `Top-down Renderer <../top_down_render.html>`_。

如果想看 3D 窗口，请用 ``MetaDriveEnv(dict(use_render=True))`` 创建环境。这需要显示器和 GPU。


场景和 seed
################################

一个\ *场景*\ （scenario）就是一张地图加上地图上的车流。MetaDrive 根据一个整数来生成每个场景，这个整数叫作 *seed*。同一个 seed 总是得到同一个场景。

有两个配置项决定一个环境能用哪些 seed：

* ``start_seed`` 是第一个 seed。默认值是 0。
* ``num_scenarios`` 是这个环境一共有多少个 seed，从 ``start_seed`` 开始数。默认值是 1，所以默认情况下每个 episode 用的都是同一个场景。

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv(dict(start_seed=0, num_scenarios=100))   # seeds 0 to 99
    env.reset(seed=7)    # scenario 7
    env.reset()          # a random scenario from 0 to 99
    env.close()

在大多数 Gymnasium 环境里，``seed`` 只用来初始化随机数生成器。在 MetaDrive 里，它用来选择场景，所以 seed 超出范围时会报错。

要测试训练好的 agent 能不能在没见过的道路上行驶，请用不同的 seed 来训练和测试。比如，训练时用 ``dict(start_seed=1000, num_scenarios=1000)``，得到 seed 1000 到 1999。测试时用 ``dict(start_seed=0, num_scenarios=200)``，得到 seed 0 到 199。这两个环境不能同时运行。`一个进程里同时只能运行一个环境`_\ 这一节解释了原因。


更多配置项
################################

下面这些配置项用来改变地图、车流和输出。

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - 配置项
     - 默认值
     - 含义
   * - ``map``
     - ``3``
     - 一张地图由一串\ *路块*\ （block）连成。一个路块是一段道路，比如一段直路或一个环岛。填整数时，它表示地图有多少个路块。填字符串时，每个字母代表一个路块。比如 ``"SCO"`` 表示先是一段直路，然后是一个弯道，最后是一个环岛。`Environments <../rl_environments.html>`_ 列出了所有字母。
   * - ``traffic_density``
     - ``0.1``
     - 车流有多密。0 表示没有其他车。车的数量还和地图有关。使用默认设置时，0.1 对应 12 辆其他车，0.3 对应 38 辆。
   * - ``use_render``
     - ``False``
     - 打开 3D 窗口
   * - ``manual_control``
     - ``False``
     - 用键盘开车。要和 ``use_render`` 一起使用。
   * - ``log_level``
     - ``20``
     - Python 的日志级别。20 打印普通消息。30 只打印警告和错误。50 只打印严重错误。

比如，下面这个环境的地图更长，车流更密，episode 更短：

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv(dict(map=5, traffic_density=0.2, horizon=300, num_scenarios=100))

完整的配置项列表见 `Configuration <../config_system.html>`_。


一个进程里同时只能运行一个环境
########################################################

在一个 Python 进程里，同一时间只能有一个 MetaDrive 环境在运行。环境在第一次 ``reset`` 之后开始运行。调用 ``close`` 之后，它就停止运行。对任何一个环境调用 ``close``，都会把正在运行的那个环境也关掉。即使你调用 ``close`` 的这个环境从来没有 ``reset`` 过，也是如此。

如果违反这条规则，MetaDrive 会报下面其中一种错误，然后停止：

* ``AssertionError: Can not call this API after engine initialization!`` 第一个环境还在运行时，你又创建了第二个环境。
* ``AssertionError: Agents: 0 != Num_agents: 1`` 你先创建了两个环境，然后对两个都调用了 ``reset``。

要使用多个环境，有两种办法：

* **先关掉一个，再用下一个。**\ 先对第一个环境调用 ``close``，再对第二个环境调用 ``reset``。之后想回到第一个环境，就关掉第二个，再对第一个调用 ``reset``。
* **让每个环境在自己的进程里运行。**\ RL 库会替你做这件事，比如 stable-baselines3 的 ``SubprocVecEnv`` 和 RLlib 的 worker。`Training <../training.html>`_ 里有一个完整的例子。


内置的环境
################################

MetaDrive 内置了好几个环境，``MetaDriveEnv`` 只是其中之一。它们的 ``reset`` 和 ``step`` 用法相同。它们的设置、观测的大小和奖励各不相同。`Environments <../rl_environments.html>`_ 逐个介绍了它们。

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 环境
     - 用途
   * - ``MetaDriveEnv``
     - 一辆车在生成的地图上行驶。用它来测试 agent 应对新道路的能力。
   * - ``SafeMetaDriveEnv``
     - 生成的地图，路上有障碍物。撞到车辆或物体不会结束 episode。只要车还和车辆或物体接触，每一步都让 cost 加 1。用它来做 Safe RL。
   * - ``MultiAgentRoundaboutEnv`` 和另外五个类似的环境
     - 很多辆车，每辆车单独控制。动作、观测和奖励都是字典，每辆车占一项。
   * - ``ScenarioEnv``
     - 在真实道路上记录下来的场景，来自 nuScenes 和 Waymo 等数据集
   * - ``VaryingDynamicsEnv``
     - 和 ``MetaDriveEnv`` 类似，但车的质量、发动机、刹车、转向和轮胎摩擦力会随 seed 变化


使用旧的 gym API
################################

一些较旧的训练代码用的是更早的 ``gym`` 包。使用 ``gym`` 时，``reset`` 只返回观测，``step`` 返回四个值。请先按\ :ref:`安装页面 <install_zh>`\ 里的方法安装 ``gym``。然后用 ``createGymWrapper`` 把环境类包一层：

.. code-block:: python

    from metadrive import MetaDriveEnv
    from metadrive.envs.gym_wrapper import createGymWrapper

    env = createGymWrapper(MetaDriveEnv)(config={})
    obs = env.reset()
    for step in range(1000):
        obs, reward, done, info = env.step(env.action_space.sample())
        if done:
            obs = env.reset()
    env.close()


接下来读什么
################################

* 要训练 agent，请读 `Training <../training.html>`_。
* 要使用相机图像，请读 `Observation <../obs.html>`_ 和 `Sensors <../sensors.html>`_。
* 要使用真实驾驶数据，请读 `Scenario Description <../scenario_description.html>`_。
* 要搭建你自己的环境，请读 `Build New Env <../new_env.html>`_。
* 如果遇到问题，请读\ :ref:`常见问题排查 <troubleshooting_zh>`。
