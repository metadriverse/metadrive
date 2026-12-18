<br>

![](https://raw.githubusercontent.com/metadriverse/metadrive/main/documentation/source/figs/logo-horizon.png)

<br>

# MetaDrive: an Open-source Driving Simulator for AI and Autonomy Research

[![build](https://github.com/metadriverse/metadrive/workflows/test/badge.svg)](http://github.com/metadriverse/metadrive/actions)
[![Documentation](https://readthedocs.org/projects/metadrive-simulator/badge/?version=latest)](https://metadrive-simulator.readthedocs.io)
[![GitHub license](https://img.shields.io/github/license/metadriverse/metadrive)](https://github.com/metadriverse/metadrive/blob/main/LICENSE.txt)
[![GitHub contributors](https://img.shields.io/github/contributors/metadriverse/metadrive)](https://github.com/metadriverse/metadrive/graphs/contributors)
[![Downloads](https://static.pepy.tech/badge/MetaDrive-simulator)](https://pepy.tech/project/MetaDrive-simulator)

<div style="text-align: center; width:100%; margin: 0 auto; display: inline-block">
<strong>
[
<a href="https://metadrive-simulator.readthedocs.io">Documentation</a>
|
<a href="https://colab.research.google.com/github/metadriverse/metadrive/blob/main/metadrive/examples/Basic_MetaDrive_Usages.ipynb">Colab Example</a>
|
<a href="https://www.youtube.com/watch?v=3ziJPqC_-T4">Demo Video</a>
|
<a href="https://metadriverse.github.io/metadrive/">Website</a>
|
<a href="https://arxiv.org/pdf/2109.12674.pdf">Paper</a>
|
<a href="https://metadriverse.github.io/">Related Projects</a>
]
</strong>
</div>

<br>

English | [中文](https://github.com/metadriverse/metadrive/blob/main/README_zh.md)

MetaDrive is a driving simulator for research on reinforcement learning (RL) and autonomous driving.
You write a program that drives a car, and MetaDrive simulates the road, the traffic and the car.

- **Compositional**: MetaDrive builds an unlimited number of driving scenarios from road blocks. A scenario is one road map plus the traffic on it. It can also replay real driving recordings from the nuScenes and Waymo datasets. Single-agent, safety and multi-agent environments are built in.
- **Lightweight**: three commands install it on Linux, Windows or macOS. With graphics turned off, it runs about 800 to 1,500 simulation steps per second on a desktop CPU. This number counts only the time spent in `env.step`. It leaves out the time that `env.reset` needs to load a new scenario.
- **Realistic**: a physics engine moves every vehicle and detects collisions. Sensors include Lidar and color, depth and semantic cameras. MetaDrive can also draw a 2D top-down view, a simple picture of the road from above.

![Road blocks and maps generated from them](https://raw.githubusercontent.com/metadriverse/metadrive/main/documentation/source/figs/blocks_and_big_case_page.jpg)

*Top row: the road blocks that MetaDrive joins to make a map. Below: maps generated from 5, 7 and 20 blocks.*

![Safety and multi-agent environments](https://raw.githubusercontent.com/metadriverse/metadrive/main/documentation/source/figs/metadrive-envs.jpg)

*Left: safety environments, with obstacles on the road. Right: multi-agent environments, where each car is driven by its own program.*

## 🛠 Install

You need Python 3.10 to 3.12. To install from GitHub you also need `git`. We recommend a virtual environment. The installation page shows how to make one.

```bash
git clone https://github.com/metadriverse/metadrive.git
cd metadrive
pip install -e .
```

Stay in the `metadrive` folder that `git clone` created. We call it the cloned folder. Check that the installation works:

```bash
python -m metadrive.examples.profile_metadrive
```

The first run downloads about 130 MB of 3D models and sample maps. The script then prints one line for every 100 simulation steps. The last line shows the average FPS. Here FPS means simulation steps per second, and it counts only the time spent in `env.step`. Several hundred or more is normal. This check opens no window, so it also works on a server.

Two notes:

- **You can also install the latest release from PyPI with `pip install metadrive-simulator`.** Choose the release if you want a version that does not change, and you do not plan to change MetaDrive's code. To install exactly this version, run `pip install metadrive-simulator==0.5.0`. Choose the three commands above if you want the newest code. The documentation describes that code, and some fixes on GitHub may not be in the release yet. With the release there is no cloned folder. You can run the commands from any folder.
- **Run commands and save your scripts inside the cloned folder, or in an unrelated folder.** Do not run commands or save scripts in the folder that contains the cloned folder. Python then mistakes the cloned folder for the package and fails with `ImportError: cannot import name 'MetaDriveEnv' from 'metadrive' (unknown location)`.

The [installation page](https://metadrive-simulator.readthedocs.io/en/latest/install.html) covers servers and other machines without a display. If something fails, see [Troubleshooting](https://metadrive-simulator.readthedocs.io/en/latest/troubleshooting.html).

## 🚕 Try it on a machine with a display

The four examples below open a 3D window. They need a machine with a display and a GPU. On a server, skip to [Use it in your code](#-use-it-in-your-code).

**Drive in a generated scenario.** At first, the car drives itself. Press `T` to drive it yourself, then use `W`, `A`, `S`, `D`. Press `H` to list the other keys and `Esc` to quit.

```bash
python -m metadrive.examples.drive_in_single_agent_env
```

**Drive in a safety scenario.** The road has obstacles such as traffic cones and stopped cars. While the car touches an obstacle, a number called the cost grows by 1 at every step. Leaving the road also adds 1. The window shows the total cost.

```bash
python -m metadrive.examples.drive_in_safe_metadrive_env
```

**Drive among many cars.** This is a multi-agent scenario, where every car can be controlled separately. In this example the camera follows one car, and you drive it with `W`, `A`, `S`, `D`. A built-in driving rule controls all the other cars. Press `Q` to switch to another car.

```bash
python -m metadrive.examples.drive_in_multi_agent_env --env roundabout
```

`--env` chooses the road layout. It accepts `roundabout` (the default), `intersection`, `tollgate`, `bottleneck`, `parkinglot` and `pgma`. `pgma` is a map that MetaDrive generates from blocks. Add `--top_down` to see the 2D top-down view in place of the 3D window. The 2D top-down view also opens a window, so it still needs a display.

**Drive in a real recording.** MetaDrive includes a few sample scenarios from nuScenes and Waymo.

```bash
python -m metadrive.examples.drive_in_real_env
```

You drive one car. The other cars repeat what they did in the recording, so they do not react to you. Add `--reactive_traffic` to make them react. Add `--waymo` to use the Waymo samples. The default is nuScenes. Press `R` to load another scenario.

## 🚀 Use it in your code

MetaDrive follows [Gymnasium](https://gymnasium.farama.org/), the standard interface for RL environments. This script needs no display and no GPU:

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

[Getting Started](https://metadrive-simulator.readthedocs.io/en/latest/get_start.html) explains each line, and shows how to watch the car and how to change the map and the traffic.

To train a driving agent, see [Training](https://metadrive-simulator.readthedocs.io/en/latest/training.html).

## 🚧 Limits

- Camera sensors and the 3D window need a GPU to run at a useful speed. Even then, they are much slower than the 800 to 1,500 steps per second of the simulation with graphics turned off.
- The graphics are simple. They are not photo-realistic.
- One Python process can run one environment at a time. For parallel training, use one process per environment.
- Only a few sample scenarios from nuScenes and Waymo are included. To load full datasets, use the separate tool [ScenarioNet](https://github.com/metadriverse/scenarionet).

## 🏫 Documentation

The full documentation is at https://metadrive-simulator.readthedocs.io.

Most pages are Jupyter notebooks, which mix text with runnable code. Each notebook page has an "Open in Colab" button that opens the page in Colab. Colab does not have MetaDrive installed. Before you run a page there, add a cell at the top with the line `%pip install git+https://github.com/metadriverse/metadrive.git` and run it. The notebook files are in [documentation/source](https://github.com/metadriverse/metadrive/tree/main/documentation/source).

## 📎 Citation

If you use MetaDrive in your work, please cite:

```latex
@article{li2022metadrive,
  title={Metadrive: Composing diverse driving scenarios for generalizable reinforcement learning},
  author={Li, Quanyi and Peng, Zhenghao and Feng, Lan and Zhang, Qihang and Xue, Zhenghai and Zhou, Bolei},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2022}
}
```

## Acknowledgements

MetaDrive is built on the [Panda3D](https://www.panda3d.org/) game engine. It could not have been built without the Panda3D community and these open-source projects:
- panda3d-simplepbr: https://github.com/Moguri/panda3d-simplepbr
- panda3d-gltf: https://github.com/Moguri/panda3d-gltf
- RenderPipeline (RP): https://github.com/tobspr/RenderPipeline
- Water effect for RP: https://github.com/kergalym/RenderPipeline
- procedural_panda3d_model_primitives: https://github.com/Epihaius/procedural_panda3d_model_primitives
- DiamondSquare for terrain generation: https://github.com/buckinha/DiamondSquare
- KITSUNETSUKI-Asset-Tools: https://github.com/kitsune-ONE-team/KITSUNETSUKI-Asset-Tools
