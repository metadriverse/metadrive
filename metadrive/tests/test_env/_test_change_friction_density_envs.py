# pytest does not collect this file, because its name does not start with `test_`.
# The two imports from metadrive.envs.generation_envs fail, because that package does not exist.
import numpy as np

from metadrive.envs.generation_envs.change_density_env import ChangeDensityEnv
from metadrive.envs.generation_envs.change_friction_env import ChangeFrictionEnv


def _run(env):
    try:
        for _ in range(5):
            obs, _ = env.reset()
            for s in range(100):
                action = np.array([0.0, 1.0])
                o, r, tm, tc, i = env.step(action)
                if tm or tc:
                    env.reset()
    finally:
        env.close()


def test_change_friction():
    _run(ChangeFrictionEnv(config={"num_scenarios": 100, "start_seed": 1000, "change_friction": True}))
    _run(ChangeFrictionEnv(config={"num_scenarios": 100, "start_seed": 1000, "change_friction": False}))


# MetaDrive has no SidePassEnv, so this test is commented out.
# def test_side_pass_env():
#     _run(SidePassEnv({"agent_configs": {"default_agent": {"show_navi_mark": False}}}))


def test_change_density_env():
    _run(ChangeDensityEnv(config={"change_density": False}))
    _run(ChangeDensityEnv(config={"change_density": True}))


if __name__ == '__main__':
    # pytest.main(["-sv", "_test_change_friction_density_envs.py"])
    # test_side_pass_env()
    test_change_friction()
