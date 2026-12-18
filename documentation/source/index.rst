.. image:: figs/logo-horizon.png
   :width: 1800
   :align: center


|
|

########################
MetaDrive Documentation
########################


Welcome to the MetaDrive documentation!
MetaDrive is a driving simulator for research on reinforcement learning (RL) and autonomous driving.
You write a program that drives a car, and MetaDrive simulates the road, the traffic and the car.

* **Compositional**: MetaDrive builds an unlimited number of driving scenarios from road blocks. A scenario is one road map plus the traffic on it. It can also replay real driving recordings from the nuScenes and Waymo datasets. Single-agent, safety and multi-agent environments are built in.
* **Lightweight**: three commands install it on Linux, Windows or macOS. With graphics turned off, it runs about 800 to 1,500 simulation steps per second on a desktop CPU. This number counts only the time spent in ``env.step``. It leaves out the time that ``env.reset`` needs to load a new scenario.
* **Realistic**: a physics engine moves every vehicle and detects collisions. Sensors include Lidar and color, depth and semantic cameras. MetaDrive can also draw a 2D top-down view, a simple picture of the road from above.

Where to start
##############

* New to MetaDrive? Read :ref:`install`, then :ref:`getting_start`.
* Something does not work? Read :ref:`troubleshooting`.
* Looking for a topic? Use the menu on the left.

The source code is in the `GitHub repository <https://github.com/metadriverse/metadrive>`_.
Questions and suggestions are welcome in the `issue tracker <https://github.com/metadriverse/metadrive/issues>`_.


.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Quick Start

   install.rst
   get_start.rst
   before_reading.ipynb
   troubleshooting.rst
   release.rst

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: 中文文档

   zh/install.rst
   zh/get_start.rst
   zh/troubleshooting.rst

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: RL Training with MetaDrive

   rl_environments.ipynb
   config_system.ipynb
   obs.ipynb
   action.ipynb
   reward_cost_done.ipynb
   training.ipynb
   multigoal_intersection.ipynb

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Concepts and Customization

   new_env.ipynb
   system_design.ipynb
   world.rst
   sensors.ipynb
   top_down_render.ipynb
   panda_render.ipynb
   map.ipynb
   vehicle.ipynb
   coordinates.ipynb
   navigation.ipynb
   scenario_description.ipynb
   record_replay.ipynb
   simgen_render.ipynb

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Debugging

   debug_mode.ipynb
   points_and_lines.ipynb
   log_msg.ipynb

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Ecosystem

   scenarionet.rst
   ros.rst
   di_drive.rst
   sumo.rst
   opendrive.rst


.. raw:: html

    <table width="100%" style="margin: 0pt 0pt; text-align: center;">
        <tr>
            <td>
                <video style="display:block; width:100%; height:auto; "
                       autoplay="autoplay" muted loop="loop" controls playsinline>
                    <source src="https://raw.githubusercontent.com/decisionforce/archive/master/MetaDrive/metadrive_teaser.mp4"
                            type="video/mp4"/>
                </video>
            </td>
        </tr>
    </table>
    <br><br>


The video above shows MetaDrive running. A second video on `YouTube <https://youtu.be/8P4jKAvq_54>`_ shows its speed on different machines.


Related Projects
################

.. raw:: html

    <b>
        Learning to Simulate Self-driven Particles System with Coordinated Policy Optimization
    </b> <br>
    Zhenghao Peng, Quanyi Li, Chunxiao Liu, Bolei Zhou
    <br>
    <i>NeurIPS 2021</i><br>
    [<a href="https://arxiv.org/pdf/2110.13827.pdf" target="_blank">Paper</a>]
    [<a href="https://github.com/decisionforce/CoPO" target="_blank">Code</a>]
    [<a href="https://decisionforce.github.io/CoPO" target="_blank">Webpage</a>]
    [<a href="https://decisionforce.github.io/CoPO/copo_poster.pdf" target="_blank">Poster</a>]
    [<a href="https://youtu.be/sOw43l8lwxE" target="_blank">Talk</a>]

    <br><br>
    <b>Safe Driving via Expert Guided Policy Optimization</b> <br>
    Zhenghao Peng*, Quanyi Li*, Chunxiao Liu, Bolei Zhou
    <br>
    <i>Conference on Robot Learning (CoRL) 2021</i><br>
    [<a href="https://arxiv.org/pdf/2110.06831.pdf" target="_blank">Paper</a>]
    [<a href="https://github.com/decisionforce/EGPO" target="_blank">Code</a>]
    [<a href="https://decisionforce.github.io/EGPO/" target="_blank">Webpage</a>]
    [<a href="https://decisionforce.github.io/EGPO/images/egpo_poster.png" target="_blank">Poster</a>]

    <br><br>
    <b>
        Efficient Learning of Safe Driving Policy via Human-AI Copilot Optimization
    </b> <br>
    Quanyi Li*, Zhenghao Peng*, Bolei Zhou
    <br>
    <i>ICLR 2022</i><br>
    [<a href="https://arxiv.org/pdf/2202.10341.pdf" target="_blank">Paper</a>]
    [<a href="https://github.com/decisionforce/HACO" target="_blank">Code</a>]
    [<a href="https://decisionforce.github.io/HACO" target="_blank">Webpage</a>]

    <br><br>


And more:

* Quanyi Li, Zhenghao Peng, Haibin Wu, Lan Feng, Bolei Zhou. "Human-AI Shared Control via Policy Dissection." (**NeurIPS 2022**)

* Yujie Yang, Yuxuan Jiang, Yichen Liu, Jianyu Chen, Shengbo Eben Li. "Model-Free Safe Reinforcement Learning through Neural Barrier Certificate." (**IEEE Robotics and Automation Letters 2023**)

* Lan Feng, Quanyi Li, Zhenghao Peng, Shuhan Tan, Bolei Zhou. "TrafficGen: Learning to Generate Diverse and Realistic Traffic Scenarios." (**ICRA 2023**)

* Zhenghai Xue, Zhenghao Peng, Quanyi Li, Zhihan Liu, Bolei Zhou. "Guarded Policy Optimization with Imperfect Online Demonstrations." (**ICLR 2023**)




Citation
########

The `MetaDrive paper <https://arxiv.org/pdf/2109.12674.pdf>`_ describes the design in detail. If you use MetaDrive in your work, please cite:

.. code-block:: latex

    @article{li2022metadrive,
      title={Metadrive: Composing diverse driving scenarios for generalizable reinforcement learning},
      author={Li, Quanyi and Peng, Zhenghao and Feng, Lan and Zhang, Qihang and Xue, Zhenghai and Zhou, Bolei},
      journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
      year={2022}
    }
