.. _sumo:

####################
SUMO road networks
####################

`SUMO <https://eclipse.dev/sumo/>`__ is an open-source traffic simulator. It stores a road network in a file that ends with ``.net.xml``.
MetaDrive can load such a file as a map. This page shows how.

This feature is experimental. It is not covered by the automated tests of MetaDrive, and it loads the road network only.
It does not load SUMO traffic, traffic lights or routes.

What you need
#############

Install the SUMO Python library::

    pip install sumolib

You also need a ``.net.xml`` file. If you do not have one, the next section shows how to make one from a map that ships with MetaDrive.
This needs the SUMO tool ``netconvert``.

Get a road network file
#######################

MetaDrive ships one map that you can convert. It is Town 1 of the CARLA simulator, stored in the OpenDRIVE format.
OpenDRIVE is another map format. See :ref:`opendrive`.
The file is ``carla/CARLA_town01.xodr`` in the assets folder of MetaDrive.

SUMO has a tool called ``netconvert`` that converts an OpenDRIVE file into a ``.net.xml`` file. One way to install it is::

    pip install eclipse-sumo

This page was tested with SUMO 1.28.0.

The assets are downloaded the first time MetaDrive runs. If you have never run MetaDrive, run ``python -m metadrive.pull_asset`` first.

Then print where the map is on your machine::

    python -c "from metadrive.engine.asset_loader import AssetLoader; print(AssetLoader.file_path('carla', 'CARLA_town01.xodr', unix_style=False))"

The command prints one line. It is the full path of the file and ends with ``CARLA_town01.xodr``.

Now convert the file. Replace the path with the one printed above::

    netconvert --opendrive-files /path/to/CARLA_town01.xodr -o CARLA_town01.net.xml

``netconvert`` prints ``Success.`` and writes ``CARLA_town01.net.xml`` to the current folder. For this map it prints no warnings.

Load the road network in MetaDrive
##################################

A *manager* is the part of MetaDrive that creates one kind of thing in the scene. The map manager creates the map.
To use a SUMO road network, write a small environment that registers ``SumoMapManager`` as its map manager.

The script below does this. Run it in the folder that contains ``CARLA_town01.net.xml``. It needs no display.

The *ego vehicle* is the car that your code controls.
By default, MetaDrive places the ego vehicle on the lane named by the setting ``spawn_lane_index``.
The script builds its environment on ``BaseEnv``. ``BaseEnv`` gives ``spawn_lane_index`` no value.
The lane names of the default maps would not help anyway, because a SUMO map has lane names of its own.
So the script gives an explicit start position instead, the point (0, 0).
This point is not on a road. After ``env.reset()`` the script picks the longest lane of the map and moves the ego vehicle to the middle of that lane.
It then drives the ego vehicle forward for 100 steps and saves a picture of the map.
You can use the same lines to find a start position in your own map.
Positions are in meters and headings are in radians.

.. code-block:: python

    import matplotlib.pyplot as plt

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


    # Give the ego vehicle an explicit start position. We move it onto a road below.
    env = SumoMapEnv(dict(vehicle_config=dict(spawn_position_heading=[(0, 0), 0]), log_level=50))
    try:
        env.reset()
        road_network = env.current_map.road_network
        print("number of lanes:", len(road_network.graph))

        # Pick the longest lane and put the ego vehicle on its middle, facing along the lane.
        lanes = [road_network.get_lane(name) for name in road_network.graph.keys()]
        lane = max(lanes, key=lambda lane: lane.length)
        middle = lane.length / 2
        env.agent.set_position(lane.position(middle, 0))
        env.agent.set_heading_theta(lane.heading_theta_at(middle))
        print("start: x={:.1f}, y={:.1f}".format(*env.agent.position))

        for _ in range(100):
            env.step([0, 0.5])
        print("after 100 steps: x={:.1f}, y={:.1f}".format(*env.agent.position))
        longitudinal, lateral = lane.local_coordinates(env.agent.position)
        print("distance from the center line of the lane: {:.1f} m".format(abs(lateral)))
        plt.imsave("sumo_map.png", draw_top_down_map(env.current_map))
    finally:
        env.close()

The output is::

    number of lanes: 152
    start: x=199.1, y=0.0
    after 100 steps: x=199.1, y=68.6
    distance from the center line of the lane: 0.0 m

The ego vehicle drove 68.6 meters along the lane and stayed on its center line.
The file ``sumo_map.png`` shows the street grid of the town:

.. image:: figs/sumo_map_town01.png
   :width: 350
   :align: center

What this does not do
#####################

* ``SumoMapManager`` loads one map. It does not switch between several maps.
* The environment above has no reward, no end condition and no observation.
  To add them, fill in ``reward_function``, ``done_function`` and ``get_single_observation``.
  ``cost_function`` returns the cost, a penalty number used in Safe RL.
  See `Build New Env <new_env.html>`_ for how an environment is put together.
* There is no navigation to a destination and no traffic. You place the ego vehicle yourself, as the script above does.
* MetaDrive does not check whether the ego vehicle is on a road. A start position away from every road gives no error.

Another example in the repository
#################################

The repository has one more example, ``metadrive/tests/vis_env/vis_sumo_map.py``. It adds one traffic vehicle and opens a 3D window.
It does not run as shipped, because it looks for ``CARLA_town01.net.xml`` in the assets folder and that file is not there.
To run it, create the file with ``netconvert`` as shown above. Then change the line ``map_path = ...`` in the script to the path of your file.
