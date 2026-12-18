#!/usr/bin/env python

import os.path
import subprocess
from metadrive import MetaDrive_PACKAGE_DIR
import time
import pytest
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ""
os.environ["METADRIVE_TEST_EXAMPLE"] = "1"

# Only the example scripts in this list are run by this test.
examples = [
    "draw_maps.py", ["drive_in_multi_agent_env.py", "--top_down"], ["drive_in_real_env.py", "--top_down"],
    ["drive_in_real_env.py", "--top_down",
     "--waymo"], ["drive_in_real_env.py",
                  "--reactive_traffic"], "drive_in_safe_metadrive_env.py", "drive_in_single_agent_env.py",
    "procedural_generation.py", "profile_metadrive.py", "profile_metadrive_marl.py", "top_down_metadrive.py",
    "generate_video_for_bev_and_interface.py", "verify_headless_installation.py", "verify_image_observation.py"
]
examples_dir_path = os.path.join(MetaDrive_PACKAGE_DIR, "examples")
scripts = []
for exp in examples:
    if isinstance(exp, list):
        exp[0] = os.path.join(examples_dir_path, exp[0])
        scripts.append(exp)
    elif isinstance(exp, str):
        scripts.append(os.path.join(examples_dir_path, exp))


@pytest.mark.parametrize("script", scripts, ids=[i for i, _ in enumerate(examples)])
def test_script(script, timeout=60):
    """
    Run script in a subprocess. The test fails if the script exits with an error code or is ended by a signal
    within `timeout` seconds.
    Args:
        script: the path to the script
        timeout: a script that is still running after `timeout` seconds is killed and passes the test

    Returns: None

    """
    # Run your script using subprocess
    process = subprocess.Popen(['python'] + (script if isinstance(script, list) else [script]))

    # Wait for the script to finish or timeout after 60 seconds
    killed = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # If the script is still running after 60 seconds, terminate it and pass the test
        process.kill()
        killed = True
    finally:
        if killed:
            return
            # Check if the process was terminated by a signal
        if process.returncode < 0:
            raise ValueError(f"Process terminated by signal {-process.returncode}.")
        elif process.returncode > 0:
            raise ValueError(f"Process exited with error code {process.returncode}.")


if __name__ == '__main__':
    test_script(scripts[1])
