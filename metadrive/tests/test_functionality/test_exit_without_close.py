"""Test that a script which never closes its environment still exits with code 0."""
import os
import subprocess
import sys
import textwrap

import metadrive

SCRIPT = textwrap.dedent(
    """
    from metadrive.envs import MetaDriveEnv

    env = MetaDriveEnv(dict(log_level=50))
    env.reset(seed=0)
    env.step([0, 1])
    print("end of script")
    """
)


def test_script_that_does_not_close_the_env_exits_cleanly():
    """Run a script without env.close() in a new Python process and check that its exit code is 0."""
    # The Bullet contact callback must be cleared before the interpreter shuts down, also without env.close().
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(metadrive.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in [package_root, env.get("PYTHONPATH")] if p)
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, timeout=300)
    assert "end of script" in result.stdout, result.stderr
    assert result.returncode == 0, "exit code {}: {}".format(result.returncode, result.stderr[-2000:])


if __name__ == "__main__":
    test_script_that_does_not_close_the_env_exits_cleanly()
