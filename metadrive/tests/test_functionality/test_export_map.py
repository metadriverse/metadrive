from metadrive.engine.asset_loader import AssetLoader
from metadrive.scenario import utils as scenario_utils
from metadrive.scenario.utils import draw_map
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.policy.idm_policy import TrajectoryIDMPolicy
from metadrive.type import MetaDriveType


def test_export_waymo_map(render=False):
    TrajectoryIDMPolicy.NORMAL_SPEED = 30
    asset_path = AssetLoader.asset_path
    env = ScenarioEnv(
        {
            "manual_control": False,
            "no_traffic": True,
            "use_render": False,
            "data_directory": AssetLoader.file_path(asset_path, "waymo", unix_style=False),
            "num_scenarios": 3
        }
    )
    try:
        for seed in range(3):
            env.reset(seed=seed)
            map_vector = env.current_map.get_map_features()
            draw_map(map_vector, True if render else False)
    finally:
        env.close()


def test_metadrive_map_export(render=False):
    env = MetaDriveEnv(dict(image_observation=False, map=6, num_scenarios=1, start_seed=0))
    try:
        env.reset(seed=0)
        map_vector = env.current_map.get_map_features()
        draw_map(map_vector, True if render else False)
    finally:
        env.close()


def test_draw_map_draws_road_boundaries(monkeypatch):
    """
    draw_map() draws the lanes in a colour chosen by matplotlib and the road boundaries in black.
    A feature whose type is the string "road_edge" counts as a road boundary. Other map features are not drawn.
    """
    calls = []
    monkeypatch.setattr(scenario_utils.plt, "scatter", lambda *args, **kwargs: calls.append(kwargs))
    polyline = [[0, 0], [1, 0], [2, 0]]
    map_features = {
        "lane": {
            "type": MetaDriveType.LANE_SURFACE_STREET,
            "polyline": polyline
        },
        "boundary": {
            "type": MetaDriveType.BOUNDARY_LINE,
            "polyline": polyline
        },
        "median": {
            "type": MetaDriveType.BOUNDARY_MEDIAN,
            "polyline": polyline
        },
        "road_edge": {
            "type": "road_edge",
            "polyline": polyline
        },
        "line": {
            "type": MetaDriveType.LINE_SOLID_SINGLE_WHITE,
            "polyline": polyline
        },
    }
    draw_map(map_features, show=False)
    scenario_utils.plt.close("all")
    assert len(calls) == 4
    assert [kwargs.get("c") for kwargs in calls] == [None, (0, 0, 0), (0, 0, 0), (0, 0, 0)]


if __name__ == "__main__":
    test_export_waymo_map(True)
