"""Load the pre-V2 simulator (commit 6de98fa) for step-by-step regression tests."""
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_COMMIT = "6de98fa"


def load_reference_environment():
    try:
        source = subprocess.check_output(["git", "show", "{}:sim.py".format(REF_COMMIT)], cwd=str(ROOT))
    except (OSError, subprocess.CalledProcessError):
        return None
    folder = tempfile.mkdtemp(prefix="ref_sim_")
    path = os.path.join(folder, "sim_ref.py")
    with open(path, "wb") as handle:
        handle.write(source)
    spec = importlib.util.spec_from_file_location("sim_ref", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Environment
