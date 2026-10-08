# 🌊 Data Stream Mining — Final Research Project

**Data Stream Mining · Data Science & Advanced Analytics Degree · NOVA IMS**

> Group capstone (40% of the final grade). Starting from the evolving neuro-fuzzy baseline **UnimNeuron-EvolvingNF** (FUZZ-IEEE 2026), we reproduce the baseline, formulate one focused research question, implement an isolated extension, evaluate it under a prequential streaming protocol, and report the findings in an IEEE-style conference paper.

## 📋 Project Card

| Field | Value |
|---|---|
| Topic code | *TBD — T01–T30 or Custom Proposal* |
| Track | *TBD* |
| Working title | *TBD* |
| Group ID | *TBD (Registration Sheet)* |
| Baseline | [UnimNeuron-EvolvingNF](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF) @ `668ab69`, preserved in `baseline/` |

## ❓ Research Question

*TBD (preliminary by M4, 6 Nov; near-final by M8, 27 Nov).*

> Can / Does **[proposed mechanism or analysis]** improve, explain, reduce, detect, or characterise **[target property]** compared with **[baseline]** under **[stream condition]**, as measured by **[primary evidence]**?

| | |
|---|---|
| Hypothesis / expected mechanism | *TBD* |
| What changes | *TBD* |
| What stays fixed | *TBD* |
| Minimum Viable Experiment | *TBD* |

## 🧱 Baseline

`baseline/` holds a verbatim copy of the upstream code (commit recorded in [`baseline/BASELINE_SOURCE.md`](baseline/BASELINE_SOURCE.md)):

| File | Role |
|---|---|
| `ENF_UnimNeuron_PA.py` | UnimNeuron with Passive–Aggressive consequents |
| `ENF_UnimNeuron_Safe.py` | UnimNeuron with safe-histogram consequents |
| `exp_sota_comparison.py` | Experiment 1 — comparison with evolving fuzzy systems (accuracy, rule growth, Friedman / post-hoc) |
| `exp_ablation.py` | Experiment 2 — ablation (FULL, FIXED_AND, FIXED_OR, FIXED_COMP, NO_W) |

**Rule:** the baseline is never edited. Every modification lives in `extension/` so baseline and proposal run side by side under identical conditions.

## 🧪 Experimental Protocol

Defined in [`configs/experiment.yaml`](configs/experiment.yaml) and frozen at **M6 (20 Nov)**.

- Chronological stream order; prequential **test-then-train**: every prediction is made before its label is used for learning
- Identical streams, preprocessing (min–max to [0, 1]), seeds and checkpoints for baseline and extension
- No future-information leakage
- Stochastic experiments repeated over several seeds; variability reported, not only the best run
- Predictive metrics **plus** metrics that match the question (rule count/growth, structural stability, drift recovery, feature relevance, connective regimes, memory, runtime)

## 📁 Repository Structure

```
data-stream-mining/
├── README.md
├── requirements.txt
├── CONTRIBUTIONS.md          # individual contribution log
├── AI_USE.md                 # Generative AI use statement
├── baseline/                 # verbatim UnimNeuron-EvolvingNF — DO NOT EDIT
│   ├── BASELINE_SOURCE.md
│   ├── ENF_UnimNeuron_PA.py
│   ├── ENF_UnimNeuron_Safe.py
│   ├── exp_sota_comparison.py
│   └── exp_ablation.py
├── extension/                # proposed modification (isolated)
├── experiments/              # baseline-vs-extension scripts
├── configs/
│   └── experiment.yaml       # frozen protocol: streams, seeds, metrics
├── notebooks/                # exploration, rule inspection, figures
├── results/                  # raw per-run outputs, tables, figures
├── docs/                     # M5 proposal, M8 progress report
└── paper/                    # IEEE / Overleaf source + final PDF
```

## ⚙️ Setup & Reproduction

```bash
# macOS / Linux
python3 -m venv .venv
source venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# Reproduce the baseline (M3)
cd baseline
python exp_sota_comparison.py
python exp_ablation.py
```

| Item | Value |
|---|---|
| Python | *fill in* |
| Package versions | `requirements-lock.txt` (generate after M2) |
| Random seeds | `configs/experiment.yaml` |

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
- [ ] README with environment and execution instructions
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
