.. _sumo:

####################
SUMO road networks
####################

`SUMO <https://eclipse.dev/sumo/>`_ is an open-source traffic simulator. It stores a road network in a file that ends with ``.net.xml``.
MetaDrive can load such a file as a map. This page shows how.

This feature is experimental. It is not covered by the automated tests of MetaDrive, and it loads the road network only.
It does not load SUMO traffic, traffic lights or routes.

What you need
#############

Install the SUMO Python library::

    pip install sumolib

You also need a ``.net.xml`` file. If you do not have one, the next section makes one from a file that ships with MetaDrive.

Get a road network file
#######################

MetaDrive ships one OpenDRIVE map, CARLA Town 1, in its assets folder as ``carla/CARLA_town01.xodr``.
OpenDRIVE is another map format, see :ref:`opendrive`.
SUMO has a tool called ``netconvert`` that turns it into a ``.net.xml`` file.
The tool is part of SUMO. One way to get it is ``pip install eclipse-sumo``.

The assets are downloaded the first time MetaDrive runs. If you have never run MetaDrive, run ``python -m metadrive.pull_asset`` first.

Then print where the map is on your machine::

    python -c "from metadrive.engine.asset_loader import AssetLoader; print(AssetLoader.file_path('carla', 'CARLA_town01.xodr', unix_style=False))"

Now convert it. Replace the path with the one printed above::

    netconvert --opendrive-files /path/to/CARLA_town01.xodr -o CARLA_town01.net.xml

``netconvert`` prints ``Success.`` and writes ``CARLA_town01.net.xml`` to the current folder.

Load the road network in MetaDrive
##################################

A *manager* is the part of MetaDrive that creates one kind of thing in the scene. The map manager creates the map.
To use a SUMO road network, write a small environment that registers ``SumoMapManager`` as its map manager.

The script below does this. It places the ego vehicle at position (0, 0), facing +y. The ego vehicle is the vehicle that your policy controls.
It then drives forward for 100 steps and saves a picture of the map.
It needs no screen.

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np

    from metadrive.envs import BaseEnv
    from metadrive.manager.sumo_map_manager import SumoMapManager
    from metadrive.obs.observation_base import DummyObservation
    from metadrive.utils.draw_top_down_map import draw_top_down_map


    class SumoMapEnv(BaseEnv):
        """A minimal environment that drives on a SUMO road network."""
        def setup_engine(self):
            super().setup_engine()
            self.engine.register_manager("map_manager", SumoMapManager("CARLA_town01.net.xml"))

        # BaseEnv has no reward, cost, end condition or observation of its own.
        # These four methods return empty values so that the environment can run.
        def reward_function(self, agent):
            return 0, {}

        def cost_function(self, agent):
            return 0, {}

        def done_function(self, agent):
            return False, {}

        def get_single_observation(self):
            return DummyObservation()


    env = SumoMapEnv(dict(vehicle_config=dict(spawn_position_heading=[(0, 0), np.pi / 2]), log_level=50))
    try:
        env.reset()
        print("number of lanes:", len(env.current_map.road_network.graph))
        for _ in range(100):
            env.step([0, 0.5])
        print("ego vehicle position: x={:.1f}, y={:.1f}".format(*env.agent.position))
        plt.imsave("sumo_map.png", draw_top_down_map(env.current_map), cmap="bone")
    finally:
        env.close()

The output is::

    number of lanes: 152
    ego vehicle position: x=0.0, y=68.6

and ``sumo_map.png`` shows the street grid of the town:

.. image:: figs/sumo_map_town01.png
   :width: 350
   :align: center

What this does not do
#####################

* It loads one map. ``SumoMapManager`` does not switch between several maps.
* The environment above has no reward, no end condition and no observation. You add them in the four methods.
  See `Build New Env <new_env.html>`_ for how an environment is put together.
* There is no navigation to a destination and no traffic. You place the ego vehicle yourself with ``spawn_position_heading``.
  Its value is a position in meters and a heading in radians.
* The repository has one more example, ``metadrive/tests/vis_env/vis_sumo_map.py``. It adds one traffic vehicle and opens a 3D window.
  It does not run as shipped, because it looks for ``CARLA_town01.net.xml`` in the assets folder and that file is not there.
  To run it, create the file with ``netconvert`` as shown above. Then change the line ``map_path = ...`` in the script to the path of your file.
