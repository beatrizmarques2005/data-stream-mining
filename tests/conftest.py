import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "baseline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# module imported by the baseline but never published or used
stub = types.ModuleType("enfs_uni0_evolving")
stub.ENFSUni0Evolving = type("ENFSUni0Evolving", (), {})
sys.modules.setdefault("enfs_uni0_evolving", stub)

# the baseline creates output folders in the working directory on import
cwd = os.getcwd()
os.chdir(tempfile.gettempdir())
import exp_sota_comparison  # noqa: E402,F401
os.chdir(cwd)
