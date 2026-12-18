Here we define the policies that can be plugged in to control vehicles.

They are:

* EnvInputPolicy(BasePolicy): The default policy. It passes the action given to `env.step()` to the vehicle.

* ExtraEnvInputPolicy(EnvInputPolicy): Like EnvInputPolicy, but `env.step()` takes a dict with the keys `action` and `extra`.

* LaneChangePolicy(EnvInputPolicy): The discrete steering input selects a target lane. It needs `discrete_action=True`.

* ManualControlPolicy(EnvInputPolicy): The vehicle that the main camera tracks is driven with the keyboard, a gamepad or a steering wheel.

* TakeoverPolicy(EnvInputPolicy) and TakeoverPolicyWithoutBrake(TakeoverPolicy): The action comes from `env.step()`. In every step where the human uses the control device, the human action is used instead.

* AIProtectPolicy(ManualControlPolicy): Manual control, with a trained expert that can replace the human action.

* ExpertPolicy(BasePolicy): A trained neural network policy.

* IDMPolicy(BasePolicy): A heuristic rule-based policy.

* ManualControllableIDMPolicy(IDMPolicy): The vehicle that the main camera tracks is controlled by a ManualControlPolicy. All other vehicles use the IDM policy.

* TrajectoryIDMPolicy(IDMPolicy): An IDM policy that follows a given trajectory. ScenarioEnv uses it for traffic vehicles when `reactive_traffic=True`. It can also drive the ego car in ScenarioEnv.

* ReplayTrafficParticipantPolicy(BasePolicy): Make an object replay its recorded track. It needs ScenarioEnv.

* ReplayEgoCarPolicy(ReplayTrafficParticipantPolicy): Make the ego car replay the logged trajectory. It needs ScenarioEnv.

* WaypointPolicy(BasePolicy): A policy that follows the waypoints given to `env.step()`. It is used by ScenarioWaypointEnv.

Change the `env_config["agent_policy"]` to one of these classes, for example `IDMPolicy`, `TrajectoryIDMPolicy` or `ReplayEgoCarPolicy`, to let the ego car follow a different policy.
