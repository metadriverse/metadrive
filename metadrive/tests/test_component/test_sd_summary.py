import os

import numpy as np

from metadrive.engine.asset_loader import AssetLoader
from metadrive.scenario.scenario_description import ScenarioDescription as SD
from metadrive.scenario.utils import read_scenario_data, read_dataset_summary
from metadrive.type import MetaDriveType


def test_moving_objects_of_a_scenario_without_summaries():
    """The moving object queries compute summaries that the metadata does not contain."""
    car = {
        "type": MetaDriveType.VEHICLE,
        "metadata": {},
        "state": {
            "position": np.array([[0, 0, 0], [5, 0, 0]]),
            "valid": np.ones(2)
        },
    }

    def scenario():
        """Return a new scenario with one car that moves 5 m."""
        return SD(metadata={SD.SDC_ID: "car"}, tracks={"car": car}, dynamic_map_states={}, map_features={})

    assert SD.get_num_moving_objects(scenario(), MetaDriveType.VEHICLE) == 1
    assert SD.sdc_moving_dist(scenario()) == 5


def test_read_data_and_create_summary():
    # waymo = AssetLoader.file_path("waymo", unix_style=False)
    nuscenes = AssetLoader.file_path("nuscenes", unix_style=False)
    summary, scenarios, mapping = read_dataset_summary(nuscenes)
    sd_scenario = read_scenario_data(os.path.join(nuscenes, mapping[scenarios[2]], scenarios[2]))

    summary_dict = {}
    for track_id, track in sd_scenario[SD.TRACKS].items():
        summary_dict[track_id] = SD.get_object_summary(object_dict=track, object_id=track_id)
    sd_scenario[SD.METADATA][SD.SUMMARY.OBJECT_SUMMARY] = summary_dict

    # test
    assert sd_scenario[SD.METADATA][SD.SDC_ID] in summary_dict

    # count some objects occurrence
    sd_scenario[SD.METADATA][SD.SUMMARY.NUMBER_SUMMARY] = SD.get_number_summary(sd_scenario)

    all_v = sd_scenario[SD.METADATA][SD.SUMMARY.NUMBER_SUMMARY][SD.SUMMARY.NUM_OBJECTS_EACH_TYPE][MetaDriveType.VEHICLE]
    moving_v = sd_scenario[SD.METADATA][SD.SUMMARY.NUMBER_SUMMARY][SD.SUMMARY.NUM_MOVING_OBJECTS_EACH_TYPE][
        MetaDriveType.VEHICLE]
    static_v = all_v - moving_v
    assert static_v == 14, "Wrong calculation"


def test_read_all_data_and_create_summary():
    dataset_path = AssetLoader.file_path("nuscenes", unix_style=False)
    summary, scenarios, mapping = read_dataset_summary(dataset_path)
    for sid in range(len(scenarios)):
        sd_scenario = read_scenario_data(os.path.join(dataset_path, mapping[scenarios[sid]], scenarios[sid]))
        for track_id, track in sd_scenario[SD.TRACKS].items():
            SD.get_object_summary(object_dict=track, object_id=track_id)
        SD.get_number_summary(sd_scenario)
        SD.get_num_objects(sd_scenario)

    dataset_path = AssetLoader.file_path("waymo", unix_style=False)
    summary, scenarios, mapping = read_dataset_summary(dataset_path)
    for sid in range(len(scenarios)):
        sd_scenario = read_scenario_data(os.path.join(dataset_path, mapping[scenarios[sid]], scenarios[sid]))
        for track_id, track in sd_scenario[SD.TRACKS].items():
            SD.get_object_summary(object_dict=track, object_id=track_id)
        SD.get_number_summary(sd_scenario)
        SD.get_num_objects(sd_scenario)


def test_repeated_key_check():
    def _check_dict_variable(d):
        attributes = {key: value for key, value in d.__dict__.items() if not key.startswith('__') and not callable(key)}
        keys = set()
        values = set()
        for k, v in attributes.items():
            if isinstance(v, str):
                keys.add(k)
                values.add(v)
        assert len(keys) == len(values)

    _check_dict_variable(SD)
    _check_dict_variable(SD.SUMMARY)


if __name__ == '__main__':
    # test_repeated_key_check()
    # test_read_data_and_create_summary()
    test_read_all_data_and_create_summary()
