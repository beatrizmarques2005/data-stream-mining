"""T12: DDM vs EDDM vs ADWIN. Run from the repo root: python experiments/run_t12.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extension import drift

OUT = ROOT / "results" / "t12"
OUT.mkdir(parents=True, exist_ok=True)

results = drift.run_experiment()
results.to_csv(OUT / "metrics_long.csv", index=False)
summary = drift.summarise(results)
summary.to_csv(OUT / "metrics_summary.csv")
print(summary.to_string())

for stream in ("SEA", "Hyperplane", "Sine"):
    X, y, drifts = drift.build_stream(stream, drift.CONFIG["n_samples"], 42)
    alarms = {}
    for name, params in drift.CONFIG["detectors"].items():
        err, alarms[name] = drift.prequential_with_detector(X, y, drift.make_detector(name, params))
    drift.plot_detections(err, drifts, alarms, title=stream).savefig(OUT / f"{stream}_detections.png", dpi=120)
