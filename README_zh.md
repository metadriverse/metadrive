<!-- 本文件是 README.md 的中文版，对应 pull request #958 合并时的英文版。英文版有改动时，请同步修改本文件，并把这里改成那个 pull request 的编号。 -->

<br>

![](documentation/source/figs/logo-horizon.png)

<br>

# MetaDrive：面向 AI 和自动驾驶研究的开源驾驶模拟器

[![build](https://github.com/metadriverse/metadrive/workflows/test/badge.svg)](http://github.com/metadriverse/metadrive/actions)
[![Documentation](https://readthedocs.org/projects/metadrive-simulator/badge/?version=latest)](https://metadrive-simulator.readthedocs.io)
[![GitHub license](https://img.shields.io/github/license/metadriverse/metadrive)](https://github.com/metadriverse/metadrive/blob/main/LICENSE.txt)
[![GitHub contributors](https://img.shields.io/github/contributors/metadriverse/metadrive)](https://github.com/metadriverse/metadrive/graphs/contributors)
[![Downloads](https://static.pepy.tech/badge/MetaDrive-simulator)](https://pepy.tech/project/MetaDrive-simulator)

<div style="text-align: center; width:100%; margin: 0 auto; display: inline-block">
<strong>
[
<a href="https://metadrive-simulator.readthedocs.io">文档</a>
|
<a href="https://colab.research.google.com/github/metadriverse/metadrive/blob/main/metadrive/examples/Basic_MetaDrive_Usages.ipynb">Colab 示例</a>
|
<a href="https://www.youtube.com/watch?v=3ziJPqC_-T4">演示视频</a>
|
<a href="https://metadriverse.github.io/metadrive/">网站</a>
|
<a href="https://arxiv.org/pdf/2109.12674.pdf">论文</a>
|
<a href="https://metadriverse.github.io/">相关项目</a>
]
</strong>
</div>

<br>

[English](README.md) | 中文

MetaDrive 是一个驾驶模拟器，用于强化学习（reinforcement learning，简称 RL）和自动驾驶的研究。你写一个开车的程序，MetaDrive 负责模拟道路、车流和你的车。

- **Compositional（可组合）**：MetaDrive 用路块（block）拼出无限多个驾驶场景。路块是一小段道路，比如一段直路或一个环岛。一个场景就是一张地图加上地图上的车流。它也可以回放 nuScenes 和 Waymo 数据集里的真实驾驶记录。单智能体环境、安全驾驶环境和多智能体环境都是内置的。
- **Lightweight（轻量）**：在 Linux、Windows 或 macOS 上，三条命令就能装好。不渲染画面时，它在台式机的 CPU 上每秒大约运行 800 到 1,500 个仿真步。这个数只计算 `env.step` 花的时间，不包括 `env.reset` 加载新场景的时间。
- **Realistic（真实）**：物理引擎驱动每一辆车，并检测碰撞。传感器包括 Lidar（激光雷达），以及彩色、深度、语义三种相机。MetaDrive 还能画出 2D 俯视图，也就是从正上方看道路的一张简单的图。

![路块和由路块生成的地图](documentation/source/figs/blocks_and_big_case_page.jpg)

*最上面一排：MetaDrive 用来拼出地图的路块。下面：用 5 个、7 个和 20 个路块生成的地图。*

![安全驾驶环境和多智能体环境](documentation/source/figs/metadrive-envs.jpg)

*左边：安全驾驶环境，路上有障碍物。右边：多智能体环境，每辆车由它自己的程序来开。*

## 🛠 安装

你需要 Python 3.10 到 3.12。从 GitHub 安装时，还需要 `git`。我们建议使用 Python 虚拟环境。安装页面会教你怎么创建。

```bash
git clone https://github.com/metadriverse/metadrive.git
cd metadrive
pip install -e .
```

请留在 `git clone` 创建的 `metadrive` 文件夹里。我们把它叫作克隆文件夹。接着检查安装是否成功：

```bash
python -m metadrive.examples.profile_metadrive
```

第一次运行时，它会下载大约 130 MB 的 3D 模型和示例地图。之后，脚本每运行 100 个仿真步就打印一行。最后一行给出平均 FPS。这里的 FPS 指每秒运行多少个仿真步，而且只计算 `env.step` 花的时间。这个数是几百或者更高，都算正常。这项检查不打开任何窗口，所以在服务器上也能运行。

两点提醒：

- **你也可以用 `pip install metadrive-simulator` 从 PyPI 安装最新的发布版。** 如果你想用一个固定的版本，并且不打算修改 MetaDrive 的代码，就选发布版。要装这个确切的版本，请运行 `pip install metadrive-simulator==0.5.0`。如果你想用最新的代码，就用上面的三条命令。文档讲的就是这份代码，GitHub 上的一些修复可能还没有进入发布版。用发布版时没有克隆文件夹。你可以在任何文件夹里运行命令。
- **请在克隆文件夹里运行命令和保存脚本。换到一个和 MetaDrive 无关的文件夹也可以。** 不要在克隆文件夹的上一级文件夹里运行命令或保存脚本。在那里，Python 会把克隆文件夹错当成 MetaDrive 这个包，然后报错 `ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)`。

[安装页面](https://metadrive-simulator.readthedocs.io/en/latest/zh/install.html)讲了怎么在服务器和其他没有显示器的机器上使用。如果遇到问题，请看[常见问题排查](https://metadrive-simulator.readthedocs.io/en/latest/zh/troubleshooting.html)。

## 🚕 在有显示器的电脑上试一试

下面四个例子都会打开一个 3D 窗口。它们需要一台有显示器和 GPU 的机器。如果你用的是服务器，请直接跳到[在你的代码里使用](#-在你的代码里使用)。

**在生成的场景里开车。** 一开始，车会自己开。按 `T` 可以改成由你来开，然后用 `W`、`A`、`S`、`D` 控制。按 `H` 查看其他按键，按 `Esc` 退出。

```bash
python -m metadrive.examples.drive_in_single_agent_env
```

**在安全驾驶场景里开车。** 路上有障碍物，比如交通锥和停着的车。只要车碰到障碍物，每一步都会让一个数加 1。这个数叫作 cost（代价）。开出道路也会让它加 1。窗口里会显示 cost 的总和。

```bash
python -m metadrive.examples.drive_in_safe_metadrive_env
```

**在很多辆车中间开车。** 这是一个多智能体场景，也就是每辆车都可以单独控制的场景。在这个例子里，镜头跟着其中一辆车，你用 `W`、`A`、`S`、`D` 来开它。其他的车都由一条内置的驾驶规则来开。按 `Q` 可以换到另一辆车。

```bash
python -m metadrive.examples.drive_in_multi_agent_env --env roundabout
```

`--env` 用来选择道路的布局。它接受 `roundabout`（默认值）、`intersection`、`tollgate`、`bottleneck`、`parkinglot` 和 `pgma`。其中 `pgma` 是 MetaDrive 用路块生成的一张地图。加上 `--top_down` 可以看 2D 俯视图，这时不再打开 3D 窗口。2D 俯视图也会打开一个窗口，所以仍然需要显示器。

**在真实驾驶记录里开车。** MetaDrive 自带少量来自 nuScenes 和 Waymo 的示例场景。

```bash
python -m metadrive.examples.drive_in_real_env
```

你开其中一辆车。其他车只是重复它们在记录里的动作，所以不会对你做出反应。加上 `--reactive_traffic` 可以让它们做出反应。加上 `--waymo` 可以使用 Waymo 的示例。默认使用 nuScenes。按 `R` 加载另一个场景。

## 🚀 在你的代码里使用

MetaDrive 遵循 [Gymnasium](https://gymnasium.farama.org/)，它是 RL 环境的标准接口。下面这段脚本不需要显示器，也不需要 GPU：

```python
from metadrive import MetaDriveEnv

env = MetaDriveEnv()
obs, info = env.reset()
for step in range(1000):
    action = env.action_space.sample()  # [steering, pedal], each from -1 to 1
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

[快速上手](https://metadrive-simulator.readthedocs.io/en/latest/zh/get_start.html)逐行解释了这段脚本。它还讲了怎么看到车在做什么，以及怎么改变地图和车流。

agent 是负责选择动作的程序。要训练一个会开车的 agent，请看 [Training](https://metadrive-simulator.readthedocs.io/en/latest/training.html)（英文）。

## 🚧 局限

- 相机传感器和 3D 窗口需要 GPU 才能达到可用的速度。即使有 GPU，它们也比不渲染画面时每秒 800 到 1,500 步的速度慢得多。
- 画面比较简单，达不到照片级的真实感。
- 一个 Python 进程同一时间只能运行一个环境。要并行训练，请让每个环境各用一个进程。
- MetaDrive 只自带少量来自 nuScenes 和 Waymo 的示例场景。要加载完整的数据集，请使用另一个工具 [ScenarioNet](https://github.com/metadriverse/scenarionet)。

## 🏫 文档

完整的文档在 https://metadrive-simulator.readthedocs.io 。

大多数页面是 Jupyter notebook，也就是文字和可运行代码混在一起的页面。每个 notebook 页面都有一个 "Open in Colab" 按钮，点它就能在 Colab 里打开这一页。Colab 里没有安装 MetaDrive。在那里运行页面之前，请在最上面加一个代码单元格，写上 `%pip install git+https://github.com/metadriverse/metadrive.git` 这一行并运行它。notebook 文件放在 [documentation/source](https://github.com/metadriverse/metadrive/tree/main/documentation/source)。

目前只有安装、快速上手和常见问题排查这三页有中文版。其他页面只有英文版。

## 📎 引用

如果你在工作中用到了 MetaDrive，请引用：

```latex
@article{li2022metadrive,
  title={Metadrive: Composing diverse driving scenarios for generalizable reinforcement learning},
  author={Li, Quanyi and Peng, Zhenghao and Feng, Lan and Zhang, Qihang and Xue, Zhenghai and Zhou, Bolei},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2022}
}
```

## 致谢

MetaDrive 构建在游戏引擎 [Panda3D](https://www.panda3d.org/) 之上。没有 Panda3D 社区和下面这些开源项目，就没有 MetaDrive：
- panda3d-simplepbr: https://github.com/Moguri/panda3d-simplepbr
- panda3d-gltf: https://github.com/Moguri/panda3d-gltf
- RenderPipeline (RP): https://github.com/tobspr/RenderPipeline
- RenderPipeline 的水面效果：https://github.com/kergalym/RenderPipeline
- procedural_panda3d_model_primitives: https://github.com/Epihaius/procedural_panda3d_model_primitives
- DiamondSquare（用于生成地形）：https://github.com/buckinha/DiamondSquare
- KITSUNETSUKI-Asset-Tools: https://github.com/kitsune-ONE-team/KITSUNETSUKI-Asset-Tools
