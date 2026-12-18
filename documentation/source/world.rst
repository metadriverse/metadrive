.. _world:

######################################
The scene graph and the physics worlds
######################################

This page explains where MetaDrive keeps the objects of a simulation.
You need it when you write your own objects, sensors or managers, or when you debug collisions.
You do not need it to train an agent.

Every example below assumes this setup::

    from metadrive.envs import MetaDriveEnv

    env = MetaDriveEnv(dict(map="SCS", traffic_density=0.1, num_scenarios=1, start_seed=0, log_level=50))
    env.reset()
    engine = env.engine

``env.engine`` is the simulation engine. It exists after the first ``env.reset()``.
The engine holds two things that this page calls the world: the scene graph and the physics worlds.


The scene graph
###############

MetaDrive uses `Panda3D <https://www.panda3d.org/>`_ to draw the scene.
Panda3D keeps everything that can be drawn in a tree of nodes. This tree is called the *scene graph*.

* ``engine.render`` is the root of the tree.
* ``engine.worldNP`` is a node below the root. Its name is ``world_np``.
  MetaDrive attaches the vehicles, the map blocks and the other objects of the simulation to this node.
* Every object has a node of its own, ``obj.origin``. The position and the heading of the object are stored there.

::

    print(engine.worldNP)                  # render/world_np
    print(env.agent.origin.getParent())    # render/world_np

The scene graph exists even when nothing is drawn. With the default ``use_render=False``, MetaDrive still builds the nodes.
`Coordinate Systems <coordinates.html>`_ explains the axes that positions and headings use.


The two physics worlds
######################

MetaDrive uses the Bullet physics engine, which is part of Panda3D.
A Bullet *world* is a container of physics bodies. A body is the shape that the physics engine uses for an object.
MetaDrive keeps two such worlds in ``engine.physics_world``.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - ``dynamic_world``
     - ``static_world``
   * - What is in it
     - Bodies that move or that other bodies can hit: vehicles, pedestrians, traffic cones, barriers, sidewalks and the ground.
     - Bodies that are only looked up: lane surfaces, lane lines and crosswalks.
   * - Gravity
     - 9.81 m/s² downwards
     - Zero
   * - Advanced in time
     - Yes, in every physics step
     - Never

The dynamic world is the one that simulates. In every physics step MetaDrive advances it by 0.02 seconds.
One ``env.step`` runs five physics steps by default, so it advances the simulation by 0.1 seconds.
Collisions between vehicles and other objects are detected in this world.

The static world is never advanced. MetaDrive only asks it questions. Two examples:

* *Which lane is this position on?* MetaDrive sends a short vertical ray through the static world and reads which lane surface it hits.
* *Is the vehicle on a lane line?* MetaDrive tests whether the body of the vehicle overlaps a lane line body.
  The results are ``vehicle.on_broken_line``, ``vehicle.on_white_continuous_line`` and ``vehicle.on_yellow_continuous_line``.

You can count the bodies in both worlds::

    print(engine.physics_world.report_bodies())

::

    dynamic bodies:35, static_bodies: 872

In this example the dynamic world holds 11 vehicles, 12 sidewalk bodies and the ground.
Each vehicle is counted twice, because Bullet lists the body of a vehicle and its wheel system separately. So the total is 35.
The static world holds 36 lane surfaces and 835 pieces of lane lines, plus one helper body of the lidar.

Objects that you add by hand go to the dynamic world. After a traffic cone, a barrier and a pedestrian are added
with ``engine.spawn_object``, the dynamic world has three more bodies and the static world is unchanged.


Why there are two worlds
########################

A map has many more lane and line bodies than moving bodies. In the example above the ratio is 872 to 35.
If all of them were in the world that is advanced, every physics step would have to consider all of them.

The setting ``debug_static_world=True`` does exactly that. It puts every body into one world,
so that ``static_world`` and ``dynamic_world`` are the same object.
We measured both cases on one machine, on the same map, without rendering.
Your numbers will differ, but the ratio is what matters:

* two worlds, the default: about 390 steps per second;
* one world, ``debug_static_world=True``: about 70 steps per second.

So use ``debug_static_world=True`` only to look at the bodies.
`Debug physics <debug_mode.html#debug-physics>`_ shows how to draw the bodies of both worlds in the 3D window.


Choose the world for your own object
####################################

A class that inherits from ``BaseObject`` registers its body with ``self.add_body(body)``.
By default the body goes to the dynamic world.
With ``self.add_body(body, add_to_static_world=True)`` it goes to the static world.

Use the dynamic world if vehicles must be able to hit the object, or if the lidar must detect it.
Use the static world if the object is only a region that you want to look up, like a lane.

Every body also belongs to a *collision group*, for example ``Vehicle``, ``Sidewalk`` or ``LaneSurface``.
A table decides which groups collide with each other. The groups and the table are in the class ``CollisionGroup``
in `metadrive/constants.py <https://github.com/metadriverse/metadrive/blob/main/metadrive/constants.py>`_.
