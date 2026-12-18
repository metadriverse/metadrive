"""Test of concat_step_infos."""


def test_concat_step_infos_keeps_inputs():
    """concat_step_infos merges nested dicts into a new dict and leaves the dicts passed to it unchanged."""
    from metadrive.utils import concat_step_infos

    first = {"agent0": {"cost": 1, "nested": {"a": 1}}}
    second = {"agent0": {"reward": 2, "nested": {"b": 2}}, "agent1": {"cost": 0}}
    third = {"agent0": {"cost": 3}, "agent1": {"reward": 5}}
    merged = concat_step_infos([first, second, third])
    assert merged == {
        "agent0": {
            "cost": 3,
            "reward": 2,
            "nested": {
                "a": 1,
                "b": 2
            }
        },
        "agent1": {
            "cost": 0,
            "reward": 5
        }
    }
    assert first == {"agent0": {"cost": 1, "nested": {"a": 1}}}
    assert second == {"agent0": {"reward": 2, "nested": {"b": 2}}, "agent1": {"cost": 0}}
    assert third == {"agent0": {"cost": 3}, "agent1": {"reward": 5}}


if __name__ == '__main__':
    test_concat_step_infos_keeps_inputs()
