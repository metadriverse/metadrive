import copy
import logging

from metadrive.base_class.base_object import BaseObject
from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import PGMap, MapGenerateMethod
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.constants import DEFAULT_AGENT
from metadrive.constants import ObjectState
from metadrive.constants import PolicyState
from metadrive.constants import REPLAY_DONE
from metadrive.manager.base_manager import BaseManager
from metadrive.obs.state_obs import LidarStateObservation
from metadrive.utils import recursive_equal


class ReplayManager(BaseManager):
    """
    Replay an episode recorded by RecordManager. The recording is given in the config "replay_episode".

    With only_reset_when_replay=False the whole episode is replayed. During the episode the engine then
    steps only this manager, which sets the state of every object from the recording in each simulation step.
    With only_reset_when_replay=True only the first frame is restored. The other managers then run as usual.

    Limits:
    - Only a recording with a PG map can be replayed.
    - While replaying, every agent gets its observation from one LidarStateObservation built from the global
      config, whatever observation the environment was created with.
    - With only_reset_when_replay=True the policies are restored for the agent named "default_agent", so this mode
      needs a single-agent recording.
    """
    PRIORITY = 99  # called after every manager except the record manager

    def __init__(self):
        super(ReplayManager, self).__init__()
        self.restore_episode_info = None
        self.current_map = None
        self.current_frames = None
        self.current_frame = None
        self.replay_done = False
        self._remaining_frames = []
        self._own_map = None
        self._objects_owned_by_other_managers = False
        self.record_name_to_current_name = dict()
        self.current_name_to_record_name = dict()
        self.observation = self.get_observation()

    def before_reset(self, *args, **kwargs):
        """
        Clean generated objects
        """
        # What to clean depends on the mode of the episode that just ended, not on the mode of the next one.
        if self._objects_owned_by_other_managers:
            for name in self.spawned_objects.keys():
                assert name not in self.engine._spawned_objects, \
                    "Other Managers failed to clean objects loaded by ReplayManager"
            self.spawned_objects = {}
            assert len(self.engine._object_policies) == 0, "Policy should be cleaned for reducing memory usage"
        else:
            self.clear_objects([name for name in self.spawned_objects])
        self._objects_owned_by_other_managers = False
        if self._own_map is not None:
            # No other manager knows the map spawned for a full replay, so it has to be removed here.
            self.engine._spawned_objects.pop(self._own_map.id, None)
            self._own_map.detach_from_world()
            self._own_map.destroy()
            self._own_map = None
        self.replay_done = False

    def spawn_object(self, object_class, **kwargs):
        """
        Spawn one objects
        """
        object = self.engine.spawn_object(object_class, **kwargs)
        if not isinstance(object, BaseMap):
            # map has different treatment as what has been done in MapManager
            self.spawned_objects[object.id] = object
        return object

    def reset(self):
        if not self.engine.replay_episode:
            return
        assert not self.engine.record_episode, "When replay, please set record to False"
        self.record_name_to_current_name = dict()
        self.current_name_to_record_name = dict()
        self.restore_episode_info = self.engine.global_config["replay_episode"]
        # Work on copies of the frame lists, so the recording stays intact and can be replayed again.
        self._remaining_frames = [list(frames) for frames in reversed(self.restore_episode_info["frame"])]
        map_data = self.restore_episode_info["map_data"]
        assert len(map_data) > 0, "Can not find map info in episode data"

        if "map_config" not in map_data or "block_sequence" not in map_data:
            raise NotImplementedError(
                "This recording has a map of type {}. Only recordings with a PG map can be replayed. To replay "
                "an episode recorded in ScenarioEnv, export it with env.export_scenarios() and load the "
                "exported scenario in ScenarioEnv.".format(map_data.get("map_type", "unknown"))
            )
        map_config = copy.deepcopy(map_data["map_config"])
        map_config[BaseMap.GENERATE_TYPE] = MapGenerateMethod.PG_MAP_FILE
        map_config[BaseMap.GENERATE_CONFIG] = map_data["block_sequence"]
        if self.engine.map_manager.maps[self.engine.global_seed] is not None:
            self.current_map = self.engine.map_manager.maps[self.engine.global_seed]
            if not recursive_equal(self.current_map.get_meta_data()["block_sequence"], map_data["block_sequence"]):
                raise ValueError(
                    "The map kept for seed {} is not the map of the recording, so the episode can not be replayed. "
                    "This happens when the environment already ran an episode with this seed on other map settings "
                    "and kept that map (store_map=True). Replay in a new environment, set store_map=False, or use "
                    "the same map settings as the recording.".format(self.engine.global_seed)
                )
            self.engine.map_manager.load_map(self.current_map)
        else:
            self.current_map = self.spawn_object(
                PGMap, map_config=map_config, auto_fill_random_seed=False, force_spawn=True
            )
            if not self.engine.only_reset_when_replay:
                self._own_map = self.current_map
        self.current_frames = self._remaining_frames.pop()
        self.replay_frame()
        if self.engine.only_reset_when_replay:
            # do not replay full trajectory! set state for managers for interaction
            self.restore_manager_states(self.current_frame.manager_info)
            # Do special treatment to map manager
            self.engine.map_manager.current_map = self.current_map
            self.engine.map_manager.maps[self.engine.global_seed] = self.current_map
            self._objects_owned_by_other_managers = True

    def restore_policy_states(self, policy_spawn_infos):
        # restore agent policy
        agent_policy = self.engine.agent_manager.agent_policy
        agent_obj_name = self.engine.agent_manager.active_agents[DEFAULT_AGENT].name
        for name, policy_spawn_info in policy_spawn_infos.items():
            obj_name = self.record_name_to_current_name[name]
            p_class = policy_spawn_info[PolicyState.POLICY_CLASS] if obj_name != agent_obj_name else agent_policy
            args = policy_spawn_info[PolicyState.ARGS]
            kwargs = policy_spawn_info[PolicyState.KWARGS]
            assert obj_name == self.record_name_to_current_name[policy_spawn_info[PolicyState.OBJ_NAME]]
            assert obj_name in self.engine.get_objects().keys(), "Can not find obj when restoring policies"
            policy = self.add_policy(obj_name, p_class, *args, **kwargs)
            if policy.control_object is BaseObject:
                obj = list(self.engine.get_objects([obj_name]).values())[0]
                policy.control_object = obj
                assert obj.id == obj_name

    def restore_manager_states(self, states):
        current_managers = [manager.class_name for manager in self.engine.managers.values()]
        data_managers = states.keys()
        assert len(current_managers - data_managers
                   ) == 0, "Manager not match, data: {}, current: {}".format(data_managers, current_managers)
        for manager in self.engine.managers.values():
            manager.set_state(states[manager.class_name], old_name_to_current=self.record_name_to_current_name)

    def step(self, *args, **kwargs):
        # The simulator steps decision_repeat times for each env.step(), and one recorded frame is replayed in each
        # of these steps.
        if self.engine.replay_episode and not self.engine.only_reset_when_replay:
            if self.replay_done and len(self.current_frames) == 0:
                self._hold_last_frame()
            else:
                self.replay_frame()

    def _hold_last_frame(self):
        """
        Keep every object at its last recorded state when the environment is stepped after the replay is done.
        """
        for name, state in self.current_frame.step_info.items():
            if name in self.record_name_to_current_name:
                self.spawned_objects[self.record_name_to_current_name[name]].set_state(state)

    def after_step(self, *args, **kwargs):
        if self.engine.replay_episode and not self.engine.only_reset_when_replay:
            if len(self._remaining_frames) == 0:
                self.replay_done = True
            return self.engine.agent_manager.for_each_active_agents(lambda v: {REPLAY_DONE: self.replay_done})
        else:
            return dict()

    def destroy(self):
        self.record_name_to_current_name = dict()
        self.current_name_to_record_name = dict()
        self.restore_episode_info = None
        self._remaining_frames = []
        self._own_map = None
        self.current_map = None

    def replay_frame(self):
        if len(self.current_frames) == 0:
            return
        self.current_frame = self.current_frames.pop()
        # create
        for name, config in self.current_frame.spawn_info.items():
            if config[ObjectState.CLASS] == DefaultVehicle:
                config[ObjectState.INIT_KWARGS]["vehicle_config"]["use_special_color"] = True
            obj = self.spawn_object(object_class=config[ObjectState.CLASS], **config[ObjectState.INIT_KWARGS])
            self.current_name_to_record_name[obj.name] = name
            self.record_name_to_current_name[name] = obj.name
            if issubclass(config[ObjectState.CLASS], BaseVehicle):
                obj.navigation.set_route(
                    self.current_frame.step_info[name]["spawn_road"],
                    self.current_frame.step_info[name]["destination"][-1]
                )
        if self.engine.only_reset_when_replay:
            # for generation policies
            self.restore_policy_states(self.current_frame.policy_spawn_info)
        else:
            # Full replay: the state of every recorded object is set directly from the recording.
            for name, state in self.current_frame.step_info.items():
                self.spawned_objects[self.record_name_to_current_name[name]].before_step()
                self.spawned_objects[self.record_name_to_current_name[name]].set_state(state)
                self.spawned_objects[self.record_name_to_current_name[name]].after_step()

        to_clear = []
        for name in self.current_frame.clear_info:
            to_clear.append(self.record_name_to_current_name[name])
            self.current_name_to_record_name.pop(self.record_name_to_current_name[name])
            self.record_name_to_current_name.pop(name)
        self.clear_objects(to_clear)

        self.replay_done = False

    @property
    def replay_agents(self):
        return {k: self.get_object_from_agent(k) for k in self.current_frame.agents}

    def __del__(self):
        logging.debug("Replay system is destroyed")

    def get_object_from_agent(self, agent_id):
        return self.spawned_objects[self.record_name_to_current_name[self.current_frame.agent_to_object(agent_id)]]

    def get_observation(self):
        """
        Build the observation that every agent gets while an episode is replayed.
        It is always a LidarStateObservation. Override this function to use another observation.
        """
        return LidarStateObservation(self.engine.global_config)

    def get_replay_agent_observations(self):
        return {k: self.observation for k in self.current_frame.agents}

    def set_state(self, state: dict, old_name_to_current=None):
        return {}

    def get_state(self):
        return {}

    def before_step(self, *args, **kwargs) -> dict:
        super(ReplayManager, self).before_step()
        if self.engine.replay_episode and not self.engine.only_reset_when_replay:
            if len(self._remaining_frames) == 0:
                # The recording is used up. Keep the last frame instead of failing.
                return {}
            self.current_frames = self._remaining_frames.pop()
            self.current_frames.reverse()
        return {}
