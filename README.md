# 🌊 Data Stream Mining — Final Research Project

**Data Stream Mining · Data Science & Advanced Analytics Degree · NOVA IMS**

> Group capstone (40% of the final grade). Starting from the evolving neuro-fuzzy baseline **UnimNeuron-EvolvingNF** (FUZZ-IEEE 2026), we compare three concept-drift detectors (DDM, EDDM and ADWIN) on the same UnimNeuron error stream, evaluate them under a prequential streaming protocol, and report the findings in an IEEE-style conference paper.

## 📋 Project Card

| Field | Value |
|---|---|
| Topic code | T12 — DDM vs EDDM vs ADWIN: Detector Choice Matters |
| Track | C — Drift-Aware Learning |
| Working title | Detector Choice Matters: Comparing DDM, EDDM and ADWIN on an Evolving Neuro-Fuzzy Classifier |
| Group ID | *TBD (Registration Sheet)* |
| Baseline | [UnimNeuron-EvolvingNF](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF) @ `668ab69`, preserved in `baseline/` |

## ❓ Research Question

When DDM, EDDM and ADWIN monitor the same error signal of UnimNeuron, do they make noticeably different decisions about **when the data has changed**? And which one gives the **best balance** between reacting quickly, avoiding false alarms and not missing real changes, under abrupt, gradual and recurring drift?

| | |
|---|---|
| What we add | DDM, EDDM and ADWIN (from `river`) watching UnimNeuron's 0/1 prequential error signal |
| What stays fixed | The baseline code, the streams and their order, min–max preprocessing, the prequential protocol, the detector settings |
| Main comparison | Alarm timing against known drift points: detection delay, false alarms, missed drifts, precision / recall / F1 |
| Extra analysis | Reset utility: on each alarm the model restarts from scratch, and accuracy is compared with the passive run |

## 🧱 Baseline

`baseline/` holds a verbatim copy of the upstream code (commit recorded in [`baseline/BASELINE_SOURCE.md`](baseline/BASELINE_SOURCE.md)):

| File | Role |
|---|---|
| `ENF_UnimNeuron_PA.py` | UnimNeuron with Passive–Aggressive consequents |
| `ENF_UnimNeuron_Safe.py` | UnimNeuron with safe-histogram consequents |
| `exp_sota_comparison.py` | Experiment 1 — comparison with evolving fuzzy systems (accuracy, rule growth, Friedman / post-hoc) |
| `exp_ablation.py` | Experiment 2 — ablation (FULL, FIXED_AND, FIXED_OR, FIXED_COMP, NO_W) |

**Rule:** the baseline is never edited. Our code lives in `extension/` and the notebooks, so the original model is always used as published.

## 🧪 Experimental Protocol

All settings are in the `CONFIG` dictionary (section 2.1 of `notebooks/complete.ipynb`) and are saved to `results/drift_experiment/experiment_config.json` on every run.

- **Streams (12 000 samples each unless noted):** SEA with abrupt drift, SEA with gradual drift (width 1000), Sine with recurring drift (drifts at 3000, 6000 and 9000), Rotating Hyperplane with continuous drift (no ground truth), and Elec2 (45 312 real samples, no ground truth).
- **Models:** UnimNeuron Safe and PA with the same hyperparameters as the baseline's `main()`.
- **Protocol:** chronological order, prequential test-then-train; features min–max scaled to [0, 1] with the full-stream range, as in the baseline.
- **Detectors:** river `DDM`, `EDDM` and `ADWIN` with default settings. They see the whole error stream, but alarms in the first `burn_in = 1000` samples (and in the first 1000 samples after each reset) are not counted.
- **Detection window:** an alarm counts as a detection if it falls between the start of the drift transition and `tolerance_window = 500` samples after its end.
- **Seed:** `42`.

## 📁 Repository Structure

```
data-stream-mining/
├── README.md
├── requirements.txt
├── guidelines.pdf              # course project guidelines
├── baseline/                   # verbatim UnimNeuron-EvolvingNF — DO NOT EDIT
├── extension/
│   ├── comparison.py           # builders for the SEA, Hyperplane and Sine streams and the Elec2 loader
│   ├── sota.py                 # helpers for the baseline SOTA reproduction
│   ├── mechanics.py            # helpers for the UnimNeuron mechanics notebook
│   ├── streams.py              # helpers for the stream inspection notebook
│   └── ablation.py             # helpers for the ablation reproduction
├── notebooks/
│   └── complete.ipynb          # main experiment: streams → UnimNeuron → detectors → metrics → resets
├── results/
│   └── drift_experiment/       # outputs of complete.ipynb
├── docs/                       # topic proposal and report draft
└── 00_lixo/                    # archived notebooks: baseline reproduction (M3) and earlier drafts
```

## ⚙️ Setup

Use **Python 3.12** (3.13 also works). NumPy is pinned to 2.2.6 because the baseline's ePL model fails with newer NumPy, and NumPy 2.2.6 has no wheels for Python 3.14.

```powershell
# Windows (PowerShell), from the repository root
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt "numpy==2.2.6"
```

```bash
# macOS / Linux, from the repository root
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "numpy==2.2.6"
```

The Elec2 dataset is downloaded by `river` on the first run, so the first run needs internet access.

## ▶️ Running the Experiment

**In VS Code / Jupyter:** open `notebooks/complete.ipynb`, select the `.venv` kernel, then **Restart the kernel and Run All**. Always restart first: the setup cell changes the working directory, so re-running cells in an old kernel writes the outputs to the wrong folder.

**From the terminal:**

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace complete.ipynb
```

A full run takes about 5 minutes on a laptop.

### Outputs (`results/drift_experiment/`)

| File | Content |
|---|---|
| `experiment_config.json` | The `CONFIG` used and the Python / river / NumPy versions |
| `baseline/error_signals.npz` | UnimNeuron 0/1 error signal per stream and model |
| `baseline/baseline_dynamics.png` | Accuracy and rolling error over time |
| `timeline_<stream>.png` | Detector warnings and alarms next to the true drifts |
| `detections.csv` | Every counted alarm, matched to a drift or marked as false |
| `summary.csv` | All detection and reset metrics per stream, model and detector |
| `report_<stream>.png` | Per-regime comparison charts |

## 📝 Notes on the Baseline

Found while reproducing the baseline (see the notebooks in `00_lixo/`):

- `RandomRBFDrift_synth` is built without a seed, so it changes on every run. In our reproduction 49 of 56 reference results matched exactly; the 7 mismatches are all from this stream, and the Friedman p-value moved from 0.0498 to 0.081.
- In `exp_sota_comparison.main()` the evolvingfuzzysystems models modify the shared input array in place, so UnimNeuron (run last) sees modified data. Our drift experiment only runs the two UnimNeuron models, which do not modify their input.

## 🗓️ Milestones

| | Milestone | Date | Submission |
|---|---|---|---|
| ☐ | M1 Team formation & registration | Fri 30 Oct | — |
| ☐ | M2 Environment & repository ready | Thu 5 Nov | — |
| ☐ | M3 Baseline reproduced, rule evolution inspected | Fri 6 Nov | Class checkpoint |
| ☐ | M4 Topic selected, preliminary RQ | Fri 6 Nov | Registration Sheet |
| ☐ | **M5 Research Proposal (1–2 p.)** | **Fri 13 Nov, 23:59** | **Moodle** |
| ☐ | M6 Experimental protocol freeze | Fri 20 Nov | — |
| ☐ | M7 Implementation checkpoint | Thu 26 Nov | Repo / demo |
| ☐ | **M8 Progress Report (2–3 p.)** | **Fri 27 Nov, 23:59** | **Moodle** |
| ☐ | M9 Paper readiness check | 3–4 Dec | Overleaf / repo |
| ☐ | **M10 Final paper + reproducible project** | **Fri 11 Dec, 23:59** | **Moodle** |
| ☐ | Presentations & oral defense | 17–18 Dec | In class |

## 📦 Final Deliverables (M10)

- [ ] IEEE-format paper PDF and Overleaf source
- [ ] Reproducible code snapshot with preserved baseline
- [ ] Proposed extension / analysis
- [x] README with environment and execution instructions
- [ ] Configuration and random seed information
- [ ] Experiment scripts, final result tables, figures and output files
- [ ] AI-use statement

## 👥 Team

| Name | Student number |
|---|---|
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| José Brites | 20260505 |
| Rodrigo Gaspar | 20260506 |
