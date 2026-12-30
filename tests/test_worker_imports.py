"""The worker's keeper thread waits on its input all along, and on Windows a library first loaded meanwhile can wait for that read to
end, which it never does: the first real run of the faster build hung so in scipy, before any motion (2026-12-30). The stand-ins of
rehearse_two.py have no keeper, so only this shows it. No arm, no camera."""
import subprocess
import sys

import pytest

LATE = ["scipy.optimize", "cv2", "pyrealsense2"]             # what the build loads after its keeper has started


@pytest.mark.parametrize("module", LATE)
def test_a_library_loads_while_the_keeper_waits(module):
    if module == "pyrealsense2":
        pytest.importorskip(module)
    code = ("import os, time\nfrom urcell import keep_going\nkeep_going.watch_links()\ntime.sleep(0.5)\n"
            f"import {module}\nos.write(1, b'loaded')\nos._exit(0)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        p.wait(25)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{module} never finished loading")
    finally:
        p.kill()
        out = p.stdout.read()
        p.stdin.close()
    assert b"loaded" in out
