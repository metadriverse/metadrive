from metadrive.envs.metadrive_env import MetaDriveEnv


def test_render_without_3d_warns_once(caplog):
    """
    Without 3D rendering, env.render() has nothing to draw and logs a warning. The warning is logged once, however
    often render() is called, and it carries no exception information.
    """
    env = MetaDriveEnv({"use_render": False})
    try:
        env.reset()
        caplog.clear()
        for _ in range(3):
            assert env.render() is None
        records = [record for record in caplog.records if "Panda Rendering is off" in record.getMessage()]
        assert len(records) == 1
        assert not records[0].exc_info
    finally:
        env.close()


if __name__ == "__main__":
    env = MetaDriveEnv({"use_render": False})
    env.reset()
    for _ in range(3):
        env.render()
    env.close()
