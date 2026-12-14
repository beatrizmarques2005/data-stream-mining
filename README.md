# Detector Choice Matters: DDM, EDDM and ADWIN on UnimNeuron

Data Stream Mining · Master in Data Science and Advanced Analytics · NOVA IMS (2026/27)

**Group T12** (Track C, Drift-Aware Learning). Baseline: [UnimNeuron-EvolvingNF](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF) at commit `668ab69`.

**Research question.** When DDM, EDDM and ADWIN monitor the same UnimNeuron prequential error stream, do they take different drift decisions? Which one gives the best balance between detection delay, false alarms and missed drifts under abrupt, gradual and recurring drift?

## Repository structure

```
baseline/                 verbatim upstream code (never edited)
baseline_reproduction/    reproduction of the baseline's experiments (milestone M3)
  01_… to 04_….ipynb      environment and streams, UnimNeuron mechanics, model comparison, ablation
  experiments/            run_baseline.py, runs the upstream scripts unchanged
  helpers/                functions used by the four notebooks
  results/                outputs of the reproduction
extension/                our code
  streams.py              SEA, Sine and Hyperplane builders, Elec2 loader
  drift.py                detectors, alarm matching, metrics, prequential runs with resets and structural log
  stats.py                Friedman, Kendall's W, Holm correction, Nemenyi
notebooks/complete.ipynb  the full experiment
results/                  outputs of the full experiment (config, error signals)
  tables/                 CSV and LaTeX tables
  figures/                PNG figures
tests/                    pytest tests for extension/
data/README.md            data provenance
docs/
  topic_proposal.pdf      topic proposal
  report.pdf              final report
  presentation.pdf        presentation slides
guidelines.pdf            course project guidelines
requirements.txt          direct dependencies
requirements-lock.txt     exact versions used
CONTRIBUTIONS.md          who did what
```

## Setup

Python 3.13 (verified with 3.13.5):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements-lock.txt
```

`requirements.txt` lists the direct dependencies; `requirements-lock.txt` the exact versions used. Elec2 is downloaded by `river` on the first run (needs internet; the loader fails with a clear error otherwise).

## Running

```bash
python -m pytest tests
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 complete.ipynb
```

The notebook takes about 15–30 minutes, depending on the machine, and overwrites the files in `results/` (previous versions are in the git history). In Jupyter, use *Restart & Run All*.

To reproduce the baseline (milestone M3; about 1.5 hours in total), run from the repository root:

```bash
python baseline_reproduction/experiments/run_baseline.py exp_sota_comparison.py
python baseline_reproduction/experiments/run_baseline.py exp_ablation.py
cd baseline_reproduction
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_environment_and_streams.ipynb 02_unimneuron_mechanics.ipynb 03_sota_comparison.ipynb 04_ablation.ipynb
```

The two scripts run the upstream code unchanged. Notebooks 03 and 04 run the same experiments again, cell by cell, and write to the same `baseline_reproduction/results/baseline/` folders. Notebook 03 compares its results with the `exp_stream_summary.tex` on disk when it starts.

## Protocol

All settings are in `CONFIG` (section 2.1 of the notebook) and are saved with the library versions to `results/experiment_config.json`.

- **Streams** (12 000 samples, drifts at 3000, 6000, 9000): SEA abrupt, SEA gradual (sigmoid transitions of width 1000), Sine recurring (F0 → F1 → F0 → F1), Rotating Hyperplane as a control without drift points, and Elec2 (45 312 samples, no ground truth).
- **Seeds**: 42, 52, 62, 72, 82 for every synthetic stream (results as mean ± std); Elec2 is run once. UnimNeuron is deterministic, so the stream is the only source of randomness.
- **Models**: UnimNeuron Safe and PA with the baseline's hyperparameters, prequential test-then-train with the baseline's `prequential_nf_generic`. Features are min–max scaled with the range of the whole stream, as in the baseline.
- **Detectors**: river `DDM`, `EDDM`, `ADWIN` with default settings on the 0/1 error stream. Alarms in the first 1000 samples of a model (`burn_in`) are not counted.
- **Metrics**: an alarm is a true positive if it is the first one between the start of a drift transition and 500 samples after its end; all other alarms are false alarms. Delay, false alarms per 1000 samples, missed drifts, precision, recall, F1, detector overhead.
- **Extra analyses**: structural activity of the rule base (births, rejected rule creations, rule age) around drifts and alarms; accuracy when the model is reset on every alarm; a sensitivity check with ADWIN keeping only alarms on a rising error (it reacts to changes in both directions, DDM and EDDM only to increases).
- **Statistics**: Friedman test with Kendall's W and Nemenyi post-hoc over (stream, seed, model) blocks; Holm correction for multiple tests (overall tests and per-regime tests as separate families).

### Changes since the proposal

| Proposal | Final | Reason |
|---|---|---|
| SEA, Agrawal, STAGGER | SEA (abrupt, gradual), Sine (recurring) | Agrawal is already evaluated in the baseline and its labelling functions use different attributes, so drift size can't be controlled. STAGGER has nominal attributes (27 distinct points), and Gaussian memberships would impose a false order on their codes. Sine gives a clean recurring drift. |
| Tolerance of 1000 samples after the drift | 500 samples after the end of the transition | The window already contains the 1000-sample gradual transition. With 1000 after it, windows would cover 27% (abrupt) and 55% (gradual) of the evaluated samples; with 500, 14% and 41%. |
| Hyperplane as continuous drift | Hyperplane as a control | UnimNeuron stays near chance on it (accuracy 0.50 Safe, 0.54 PA), so there is no change to detect. Decided after the first results. |
| Number of rules before and after alarms | Births, rejected creations, rule age | The number of rules is always at the maximum of 5. |
| Detectors only monitor | Monitoring plus reset-on-alarm analysis | To test whether the alarms are useful to the model. |
| Optional Hoeffding Tree reference | Not included | Time; the reference is UnimNeuron without a detector. |

### Limitations

- Min–max scaling over the whole stream (inherited from the baseline) uses future information.
- Five seeds; one Elec2 run; per regime only 10 blocks, and Safe and PA blocks with the same seed share the stream.
- Default detector settings without tuning; the only variant tested is ADWIN restricted to error increases.
- No per-regime difference remains significant after Holm correction (only the tests over all ground-truth streams do).

## Outputs (`results/`)

| File | Content |
|---|---|
| `experiment_config.json` | configuration and library versions |
| `error_signals.npz` | 0/1 error stream per stream, seed and model |
| `tables/summary.csv` | all metrics, one row per stream, seed, model and detector |
| `tables/summary_agg.csv` | mean and std over seeds |
| `tables/detections.csv` | every counted alarm and its match |
| `tables/structure.csv` | structural measures of the passive runs |
| `tables/stats_friedman.csv`, `tables/stats_nemenyi.csv` | statistical tests (`p_holm` = Holm-corrected p-value) |
| `tables/adwin_increase_only.csv` | ADWIN with all alarms vs only alarms on a rising error |
| `tables/*.tex` | LaTeX tables for the paper |
| `figures/*.png` | dynamics, alarm timelines, per-regime charts, critical-difference diagrams |

## Notes on the baseline

- `baseline/` is a verbatim copy (see `baseline/BASELINE_SOURCE.md`) and is never edited. The unpublished module `enfs_uni0_evolving` imported by `exp_sota_comparison.py` is replaced by a stub; it is not used.
- With `max_rules = 5` a new rule has the lowest support and is dropped at once, so the rule base does not change after the first samples.
- `RandomRBFDrift_synth` has no seed, so it changes on every run; it explains all 7 of the 56 reference results that our reproduction did not match.
- `baseline_reproduction/` re-runs the baseline's experiments; it needs NumPy 2.2.6 (the baseline's ePL fails with newer versions), which is the version in `requirements-lock.txt`.

## AI-use statement

The only generative AI tool used was Claude Code (Anthropic), for coding assistance, debugging, documentation and auditing the repository against the course guidelines. All generated code was run, tested (`tests/`) and checked against the baseline's own prequential loop. The team reviewed all code and text and is responsible for it. No private data or credentials were shared.

## Team

| Name | Student number |
|---|---|
| Beatriz Marques | 20231605 |
| Joana Geraldes | 20231700 |
| Laura Bernhard | 20231606 |
| José Brites | 20260505 |
| Rodrigo Gaspar | 20260506 |
