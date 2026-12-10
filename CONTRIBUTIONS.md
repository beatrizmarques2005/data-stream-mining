# Contribution Log

Who did what in this project (Group T12). All members are responsible for the whole project.

## Summary

| Member | Main contributions |
|---|---|
| Beatriz Marques | Repository structure, research proposal, final experiment (`extension/`, tests, `notebooks/complete.ipynb`), report draft |
| Joana Geraldes | Notebook 04 (ablation), first version of the detector comparison, report Sections II–IV (rewrite of II, additions to III, review of IV) |
| Laura Bernhard | Notebook 01 (environment and streams), explanation of the undefined values in the final notebook |
| José Brites | Notebook 03 (comparison with other models), burn-in for detectors and resets, README update |
| Rodrigo Gaspar | Notebook 02 (UnimNeuron mechanics), Holm correction, ADWIN sensitivity check |

## Final phase

| Member | Task | Status |
|---|---|---|
| Laura Bernhard | IEEE paper in LaTeX: template, abstract and Sections I–IV; bibliography file and check of all references against the original sources | To do |
| Rodrigo Gaspar | IEEE paper in LaTeX: Sections V–VII with their tables and figures; check of all numbers against `results/` | To do |
| José Brites | Presentation slides; reproducibility test on a clean machine following the README | To do |
| Joana Geraldes | Shortening the report to the page limit; defense preparation (likely questions, rehearsal) | To do |
| Beatriz Marques | Final review of the paper, submission checklist; walkthrough of `drift.py` and `stats.py` for the team | To do |

## Work in the repository

Based on the git history.

Notebooks 01–04 are now in `baseline_reproduction/`, and their helper modules in `baseline_reproduction/helpers/`.

| Date | Member | Work done | Commits |
|---|---|---|---|
| 2026-10-02 to 10-08 | Beatriz Marques | Repository structure, verbatim copy of the baseline, first baseline run | `b3f0865`…`9a7d012` |
| 2026-10-15 to 10-16 | Beatriz Marques | Initial versions of the baseline reproduction notebooks | `1ec65b9`, `890cf6f`, `85a2382` |
| 2026-11-05 | Laura Bernhard | Notebook 01 (environment and streams) and its stream helper module | `16f4630`, `d79799a` |
| 2026-11-06 | Beatriz Marques | Comments on notebook 01, start of notebook 02 | `a07ba8f` |
| 2026-11-07 | Rodrigo Gaspar | Notebook 02 (UnimNeuron mechanics), `mechanics.py` and results | `826548c` |
| 2026-11-09 to 11-12 | José Brites | Notebook 03 (comparison with other models), `sota.py`, check against the reference results (49 of 56 match), rankings and cost analysis | `47a8996`…`ceef4c5`, `705c831`, `180dc04`, `72d9b84` |
| 2026-11-09 to 11-26 | Beatriz Marques | Research proposal, report template | `5c8e8bf`, `fcc63ae`, `3bf4451` |
| 2026-11-20 | Joana Geraldes | Notebook 04 (ablation), `ablation.py` and results | `ed454a3`, `a545fb1`, `930f1ff` |
| 2026-11-21 to 11-25 | Joana Geraldes | First version of the drift detector comparison notebook and its stream builders | `8b97919`, `0a129fd`, `597805e` |
| 2026-11-26 to 11-29 | Beatriz Marques | Revision of the comparison notebook into `notebooks/complete.ipynb`, first full set of results | `65effaa`…`7fc2906` |
| 2026-12-03 | José Brites | Burn-in for the detectors and after each model reset, re-run of the results, README update | `4bc1274`…`3422fa4` |
| 2026-12-06 | Beatriz Marques | Final repository structure, `extension/drift.py` and `extension/stats.py`, tests, data provenance, locked requirements, updated experiment and results | `dedc9c1`, `de75349`, `0f0f724` |
| 2026-12-06 | Beatriz Marques | Full report draft | `5d594c2` |
| 2026-12-06 to 12-07 | Joana Geraldes | Report: rewrite of Section II (background and related work), additions to Section III, review of Section IV | `223a437`, `ccd9669`, `4c731e2` |
| 2026-12-08 | Laura Bernhard | Explanation of the undefined (NaN) values in sections 6 and 7 of `notebooks/complete.ipynb` | `d61ee34` |
| 2026-12-08 | Rodrigo Gaspar | Holm correction, sensitivity check with ADWIN on error increases only, and their tests | `c0d484c` |
| 2026-12-09 | Beatriz Marques | Re-run of all experiments; report and README updated to match | `5c56d36` |

## Work outside the repository

Work that leaves no commits, for example reading papers, discussing the design, working in pairs or reviewing.

| Member | Work done |
|---|---|
| Beatriz Marques | TODO |
| Joana Geraldes | TODO |
| Laura Bernhard | TODO |
| José Brites | TODO |
| Rodrigo Gaspar | TODO |

The use of generative AI is described in the AI-use statement in `README.md`.
