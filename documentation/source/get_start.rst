.. _getting_start:

##############################
Getting Started with MetaDrive
##############################

This page teaches the basics.
You will drive a car with the keyboard, write a first script, and learn what each number in the script means.
Install MetaDrive first, as described in :ref:`install`.


Drive with the keyboard
#######################

This step opens a 3D window, so it needs a machine with a display and a GPU.
On a server, skip to `Write your first script`_.

Run::

    python -m metadrive.examples.drive_in_single_agent_env

A window opens and the car starts driving by itself.
A trained neural network is steering it. We call this *auto-drive*.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - What it does
   * - ``T``
     - Switch between auto-drive and driving the car yourself
   * - ``W`` ``A`` ``S`` ``D``
     - Accelerate, turn left, brake, turn right. These keys work after you press ``T``.
   * - ``R``
     - Load another road, chosen at random. Auto-drive turns off. Press ``T`` to turn it on again.
   * - ``Q``
     - Switch to the camera behind the car
   * - ``B``
     - Switch to the camera above the map. In this view, ``W`` ``A`` ``S`` ``D`` move the camera and do not drive the car. Press ``Q`` to go back.
   * - ``H``
     - Show the list of keys
   * - ``Esc``
     - Quit

Two more examples that need a display::

    # Watch a map being generated, piece by piece
    python -m metadrive.examples.procedural_generation

    # Drive in a scenario recorded on real roads
    python -m metadrive.examples.drive_in_real_env


Write your first script
#######################

MetaDrive follows `Gymnasium <https://gymnasium.farama.org/>`_.
Gymnasium is a Python standard for RL environments. It defines the names and the return values of functions such as ``reset`` and ``step``.
Most RL libraries can therefore use MetaDrive directly.

Save the script below as ``first_script.py`` inside the cloned folder, then run ``python first_script.py``.
If you installed the release from PyPI, any folder works.
It needs no display and no GPU.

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

No window opens. After a few log lines, the script prints one line when the drive ends, and then stops after a few seconds.
With random actions the car hardly moves, so the line usually says step 999: a drive is limited to 1,000 steps.
Sometimes the car leaves the road earlier.

Here is what the script does.

* ``MetaDriveEnv()`` creates an *environment*. The environment is the Python object that runs the simulation.
* The program that chooses the actions is called the *agent*. In this script, the agent chooses random actions.
  In code, ``env.agent`` is the car that the agent drives, not the agent program.
* Each call to ``env.step`` sends one *action* to the car and moves the simulation forward by 0.1 seconds.

``env.step`` returns five values:

* ``obs``, the *observation*: what the car senses.
* ``reward``: a number that says how good the last step was.
* ``terminated``: ``True`` when the drive has ended because the car arrived, crashed, or left the road.
* ``truncated``: ``True`` when the drive has ended because it reached the step limit.
* ``info``: a dictionary with extra details.

An *episode* is one drive, from the start until ``terminated`` or ``truncated`` becomes ``True``.
After that, call ``env.reset`` to start a new episode.

You change how an environment behaves with *settings*.
You pass them as a dictionary when you create the environment, for example ``MetaDriveEnv(dict(horizon=500))``.
The sections below introduce the most useful settings.

The next four sections explain the action, the observation, the reward, and how an episode ends.


The action
##########

An action is two numbers, each from -1 to 1.

* The first number is the **steering**. 1 turns the wheels fully to the left, and -1 fully to the right.
* The second number is the **pedal**. A positive value presses the accelerator. A negative value presses the brake.

For example, ``env.step([0, 1])`` drives straight ahead with the accelerator fully pressed.

Some RL algorithms need a *discrete* action, which is a single integer.
Create the environment with ``MetaDriveEnv(dict(discrete_action=True))``.
The action is then an integer from 0 to 24. Each integer stands for one of 5 steering values combined with one of 5 pedal values.

See `Action and Policy <action.html>`_ for more.


The observation
###############

By default, the observation is a vector of 259 numbers, each from 0 to 1.

* 240 numbers come from a Lidar. A Lidar measures distances in many directions around the car. Here it looks in 240 directions and sees up to 50 meters.
* The other 19 numbers describe the car and its route. Examples are the speed, the steering angle, the distance to the edges of the road, and the direction of the next points on the route.

This vector is fast to compute and needs no GPU.

MetaDrive can also return camera images, or the 2D top-down view, as the observation.
See `Observation <obs.html>`_.


The reward
##########

The default reward encourages the car to move forward quickly and safely.

* At each step, the car earns 1 point for each meter it moves forward along its lane.
* At each step, it also earns up to 0.1 point for speed. Driving at top speed earns the full 0.1.
* On a step where the car is at the destination, off the road, or touching a vehicle or an object, it does not earn the two rewards above.
  It earns one fixed value instead: +10 at the destination, -5 off the road, and -5 when it touches a vehicle or an object.
* In ``MetaDriveEnv`` each of these three cases also ends the episode, so the fixed value is the reward of the last step.
  In an environment where a crash does not end the episode, such as ``SafeMetaDriveEnv``, every step on which the car touches a vehicle or an object earns -5.
* When the episode is truncated by the step limit, the last step is scored like any other step.

You can change each number with a setting, for example ``success_reward`` and ``out_of_road_penalty``.
See `Reward, Cost, Termination and Step Information <reward_cost_done.html>`_.


How an episode ends
###################

``terminated`` becomes ``True`` in these cases:

* The car reaches the destination.
* The car leaves the road. Crossing a solid lane line counts as leaving the road.
* The car hits another vehicle, an object such as a traffic cone, a building, or a person.

Hitting a building or a person ends the episode, but it does not change the reward or the cost of that step.

``truncated`` becomes ``True`` when the episode reaches the step limit.
The limit is 1,000 steps, which is 100 seconds of driving. The setting ``horizon`` changes it.

The ``info`` dictionary tells you which case happened. These are the entries used most often:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Entry
     - Meaning
   * - ``info["arrive_dest"]``
     - ``True`` if the car reached the destination
   * - ``info["out_of_road"]``
     - ``True`` if the car left the road
   * - ``info["crash_vehicle"]``
     - ``True`` if the car hit another vehicle
   * - ``info["crash_object"]``
     - ``True`` if the car hit an object such as a traffic cone
   * - ``info["max_step"]``
     - ``True`` if the episode reached the step limit
   * - ``info["cost"]``
     - 1 on every step where the car is off the road or touches a vehicle or an object, otherwise 0. Safe RL is a family of training methods that try to keep this number low.
   * - ``info["velocity"]``
     - The speed of the car in meters per second
   * - ``info["route_completion"]``
     - The fraction of the route already driven, from 0 to 1


See what the car is doing
#########################

The 2D top-down view draws the road and the cars from above.
It needs no display and no GPU.
This script presses the accelerator halfway and does not steer.
The car leaves the road after about 90 steps, and the episode ends.
The script saves the drive as ``drive.gif`` in the current folder.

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

``window=False`` tells MetaDrive not to open a window. ``screen_record=True`` tells it to keep every frame for the GIF.
See `Top-down Renderer <top_down_render.html>`_ for the other options.

To watch the 3D window instead, create the environment with ``MetaDriveEnv(dict(use_render=True))``.
This needs a display and a GPU.


Scenarios and seeds
###################

A *scenario* is one road map together with the traffic on it.
MetaDrive builds each scenario from an integer called the *seed*.
The same seed always gives the same scenario.

Two settings decide which seeds an environment has:

* ``start_seed`` is the first seed. The default is 0.
* ``num_scenarios`` is how many seeds the environment has, counting from ``start_seed``.
  The default is 1, so by default every episode uses the same scenario.

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv(dict(start_seed=0, num_scenarios=100))   # seeds 0 to 99
    env.reset(seed=7)    # scenario 7
    env.reset()          # a random scenario from 0 to 99
    env.close()

In most Gymnasium environments, ``seed`` only starts the random number generator. In MetaDrive it selects the scenario, so a seed outside the range raises an error.

To test whether a trained agent can drive on roads it has never seen, train and test on different seeds.
For example, train with ``dict(start_seed=1000, num_scenarios=1000)``, which gives the seeds 1000 to 1999.
Then test with ``dict(start_seed=0, num_scenarios=200)``, which gives the seeds 0 to 199.
The two environments must not be active at the same time. The section `One active environment per process`_ explains why.


More settings
#############

These settings change the map, the traffic and the output.

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Setting
     - Default
     - Meaning
   * - ``map``
     - ``3``
     - A map is a chain of *blocks*. A block is one piece of road, such as a straight road or a roundabout. An integer sets how many blocks the map has. A string names each block with one letter. For example, ``"SCO"`` means a straight road, then a curve, then a roundabout. `Environments <rl_environments.html>`_ lists the letters.
   * - ``traffic_density``
     - ``0.1``
     - How much traffic there is. 0 means no other cars. The number of cars also depends on the map. With the default settings, 0.1 gives 12 other cars and 0.3 gives 38.
   * - ``use_render``
     - ``False``
     - Open the 3D window
   * - ``manual_control``
     - ``False``
     - Drive with the keyboard. Use it together with ``use_render``.
   * - ``log_level``
     - ``20``
     - A Python logging level. 20 prints normal messages. 30 prints only warnings and errors. 50 prints only critical errors.

For example, this environment has longer maps, more traffic and shorter episodes:

.. code-block:: python

    from metadrive import MetaDriveEnv

    env = MetaDriveEnv(dict(map=5, traffic_density=0.2, horizon=300, num_scenarios=100))

See `Configuration <config_system.html>`_ for the full list of settings.


One active environment per process
##################################

Only one MetaDrive environment can be active in a Python process at a time.
An environment becomes active at its first ``reset``. It stops being active when you call ``close``.
Calling ``close`` on any environment, even one you never reset, also closes the active one.

If you break this rule, MetaDrive stops with one of two errors:

* ``AssertionError: Can not call this API after engine initialization!``
  You created a second environment while the first one was active.
* ``AssertionError: Agents: 0 != Num_agents: 1``
  You created two environments first, then called ``reset`` on both.

There are two ways to use several environments:

* **Close one before you use the next.** Call ``close`` on the first environment, then ``reset`` the second.
  To come back to the first one later, close the second and call ``reset`` on the first again.
* **Run each environment in its own process.** RL libraries do this for you,
  for example ``SubprocVecEnv`` in stable-baselines3 and the workers in RLlib.
  `Training <training.html>`_ has a full example.


The built-in environments
#########################

``MetaDriveEnv`` is one of several environments.
They share the same ``reset`` and ``step`` calls.
Their settings, observation size and reward differ. `Environments <rl_environments.html>`_ describes each of them.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Environment
     - What it is for
   * - ``MetaDriveEnv``
     - One car on generated maps. Use it to test how well an agent handles new roads.
   * - ``SafeMetaDriveEnv``
     - Generated maps with obstacles on the road. Hitting a vehicle or an object does not end the episode. Every step on which the car touches a vehicle or an object adds 1 to the cost. Use it for Safe RL.
   * - ``MultiAgentRoundaboutEnv`` and five similar environments
     - Many cars, each one controlled separately. Actions, observations and rewards are dictionaries with one entry per car.
   * - ``ScenarioEnv``
     - Scenarios recorded on real roads, from datasets such as nuScenes and Waymo
   * - ``VaryingDynamicsEnv``
     - Like ``MetaDriveEnv``, but the car's mass, engine, brakes, steering and tire friction depend on the seed


Use the old gym API
###################

Some older training code expects the earlier ``gym`` package.
With ``gym``, ``reset`` returns only the observation, and ``step`` returns four values.
First install ``gym`` as described in :ref:`install`. Then wrap the environment class:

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


Where to go next
################

* To train an agent, read `Training <training.html>`_.
* To use camera images, read `Observation <obs.html>`_ and `Sensors <sensors.html>`_.
* To use real driving data, read `Scenario Description <scenario_description.html>`_.
* To build your own environment, read `Build New Env <new_env.html>`_.
* If something does not work, read :ref:`troubleshooting`.
