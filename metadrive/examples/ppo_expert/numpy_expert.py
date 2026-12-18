"""
The layer names and shapes in the numpy file expert_weights.npz:
default_policy/fc_1/kernel (275, 256)
default_policy/fc_1/bias (256,)
default_policy/fc_2/kernel (256, 256)
default_policy/fc_2/bias (256,)
default_policy/fc_out/kernel (256, 4)
default_policy/fc_out/bias (4,)

The arrays of the value network are not in the file. Their names contain "value":
default_policy/fc_value_1, default_policy/fc_value_2 and default_policy/value_out.
"""

import os.path as osp
from metadrive.engine.logger import get_logger
import numpy as np

from metadrive.engine.engine_utils import get_global_config
from metadrive.obs.state_obs import LidarStateObservation

ckpt_path = osp.join(osp.dirname(__file__), "expert_weights.npz")
_expert_weights = None
_expert_observation = None

logger = get_logger()


def obs_correction(obs):
    # Entries 10 and 15 are the sideways positions of the next two checkpoints relative to the vehicle, scaled to
    # [0, 1]. Both are mirrored (1 - value) before the observation goes into the network.
    obs[15] = 1 - obs[15]
    obs[10] = 1 - obs[10]
    return obs


def expert(vehicle, deterministic=False, need_obs=False):
    """
    Compute an action for the vehicle with the PPO policy stored in expert_weights.npz.

    The policy uses its own observation, a LidarStateObservation with 275 values. It comes from a lidar with 240
    lasers that reports 4 other vehicles, with no side detector lasers and no lane line detector lasers. The
    function writes these settings into the vehicle config, takes the observation, and restores the config. The
    observation object is created at the first call. If its size is not 275, that call raises AssertionError.

    :param vehicle: the vehicle to control
    :param deterministic: if True, return the mean action of the policy. If False (default), sample the action from
        a normal distribution around the mean.
    :param need_obs: if True, also return the observation that was fed to the policy
    :return: the action, an array with 2 values that is not clipped. If need_obs is True, (action, observation).
    """
    global _expert_weights
    global _expert_observation
    expert_obs_cfg = dict(
        lidar=dict(num_lasers=240, distance=50, num_others=4, gaussian_noise=0.0, dropout_prob=0.0),
        side_detector=dict(num_lasers=0, distance=50, gaussian_noise=0.0, dropout_prob=0.0),
        lane_line_detector=dict(num_lasers=0, distance=20, gaussian_noise=0.0, dropout_prob=0.0),
        random_agent_model=False
    )
    origin_obs_cfg = vehicle.config.copy()
    # Only the keys in expert_obs_cfg are replaced. If another setting changes the size of the observation, the
    # assertion below fails.

    if _expert_weights is None:
        _expert_weights = np.load(ckpt_path)
        config = get_global_config().copy()
        config["vehicle_config"].update(expert_obs_cfg)
        _expert_observation = LidarStateObservation(config)
        assert _expert_observation.observation_space.shape[0] == 275, "Observation not match"
        logger.info("Use numpy PPO expert.")

    vehicle.config.update(expert_obs_cfg)
    obs = _expert_observation.observe(vehicle)
    vehicle.config.update(origin_obs_cfg)
    obs = obs_correction(obs)
    weights = _expert_weights
    obs = obs.reshape(1, -1)
    x = np.matmul(obs, weights["default_policy/fc_1/kernel"]) + weights["default_policy/fc_1/bias"]
    x = np.tanh(x)
    x = np.matmul(x, weights["default_policy/fc_2/kernel"]) + weights["default_policy/fc_2/bias"]
    x = np.tanh(x)
    x = np.matmul(x, weights["default_policy/fc_out/kernel"]) + weights["default_policy/fc_out/bias"]
    x = x.reshape(-1)
    mean, log_std = np.split(x, 2)
    if deterministic:
        return (mean, obs) if need_obs else mean
    std = np.exp(log_std)
    action = np.random.normal(mean, std)
    ret = action
    # ret = np.clip(ret, -1.0, 1.0) all clip should be implemented in env!
    return (ret, obs) if need_obs else ret


def load_weights(path: str):
    """
    Load NN weights
    :param path: weights file path path
    :return: NN weights object
    """
    try:
        model = np.load(path)
        return model
    except FileNotFoundError:
        print("Can not find {}, didn't load anything".format(path))
        return None


def value(obs, weights):
    """
    Given weights, return the evaluation to one state/obseration
    This function reads the arrays of the value network. expert_weights.npz does not contain them, so the call
    raises KeyError with the weights loaded from that file.
    :param obs: observation
    :param weights: variable weights of NN. If None, the function returns 0.
    :return: value
    """
    if weights is None:
        return 0
    obs = obs.reshape(1, -1)
    x = np.matmul(obs, weights["default_policy/fc_value_1/kernel"]) + weights["default_policy/fc_value_1/bias"]
    x = np.tanh(x)
    x = np.matmul(x, weights["default_policy/fc_value_2/kernel"]) + weights["default_policy/fc_value_2/bias"]
    x = np.tanh(x)
    x = np.matmul(x, weights["default_policy/value_out/kernel"]) + weights["default_policy/value_out/bias"]
    ret = x.reshape(-1)
    return ret


# if __name__ == '__main__':
#     for i in range(100):
#         print("Weights? ", type(_expert_weights))
#         ret = expert(np.clip(np.random.normal(0.5, 1, size=(275,)), 0.0, 1.0))
#         print("Return: ", ret)
