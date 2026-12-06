"""Run the preserved baseline scripts without editing baseline/.

Upstream exp_sota_comparison.py (commit 668ab69) imports `enfs_uni0_evolving`,
a local module the author never published. The class is never used, so an
empty placeholder is registered before the script runs.
"""
import os
import sys
import types
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repository root
BASELINE = ROOT / "baseline"
OUT = ROOT / "baseline_reproduction" / "results" / "baseline"
if not (BASELINE / "exp_sota_comparison.py").is_file():
    sys.exit(f"Baseline code not found in {BASELINE}")
OUT.mkdir(parents=True, exist_ok=True)

# Placeholder for the unpublished module
stub = types.ModuleType("enfs_uni0_evolving")

class ENFSUni0Evolving:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("enfs_uni0_evolving is not in the public baseline")

stub.ENFSUni0Evolving = ENFSUni0Evolving
sys.modules["enfs_uni0_evolving"] = stub

script = sys.argv[1] if len(sys.argv) > 1 else "exp_sota_comparison.py"
sys.path.insert(0, str(BASELINE))   # so ENF_UnimNeuron_*.py can be imported
os.chdir(OUT)                       # results_exp/ is written here, not inside baseline/
sys.argv = [script]
runpy.run_path(str(BASELINE / script), run_name="__main__")