import pytest

from metadrive.engine.asset_loader import AssetLoader
from metadrive.scenario.utils import read_dataset_summary, read_scenario_data


def test_read_waymo_data():
    summary_dict, summary_list, mapping = read_dataset_summary(AssetLoader.file_path("waymo", unix_style=False))
    for p in summary_list:
        data = read_scenario_data(AssetLoader.file_path("waymo", mapping[p], p, unix_style=False))
        data.sanity_check(data, check_self_type=False, valid_check=False)
        print("Finish: ", p)


def test_read_nuscenes_data():
    summary_dict, summary_list, mapping = read_dataset_summary(AssetLoader.file_path("nuscenes", unix_style=False))
    for p in summary_list:
        data = read_scenario_data(AssetLoader.file_path("nuscenes", mapping[p], p, unix_style=False))
        data.sanity_check(data, check_self_type=False, valid_check=False)
        print("Finish: ", p)


def test_sanity_check_requires_sdc_id():
    """
    ScenarioEnv can not reset a scenario without the ego car ID, so the sanity check rejects such a scenario.
    """
    summary_dict, summary_list, mapping = read_dataset_summary(AssetLoader.file_path("nuscenes", unix_style=False))
    p = summary_list[0]
    data = read_scenario_data(AssetLoader.file_path("nuscenes", mapping[p], p, unix_style=False))
    data.sanity_check(data)

    sdc_id = data["metadata"].pop("sdc_id")
    with pytest.raises(AssertionError):
        data.sanity_check(data)

    data["metadata"]["sdc_id"] = "not_an_object_in_tracks"
    with pytest.raises(AssertionError):
        data.sanity_check(data)

    data["metadata"]["sdc_id"] = sdc_id
    data.sanity_check(data)
