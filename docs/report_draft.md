# DDM vs EDDM vs ADWIN: Does Drift Detector Choice Matter?

**Authors:** Beatriz Marques, Joana Geraldes, Laura Bernhard, José Brites, Rodrigo Gaspar
NOVA Information Management School (NOVA IMS), Universidade NOVA de Lisboa, Lisbon, Portugal

*Progress report draft, 27 November 2026. Preliminary results; final paper due 11 December.*

---

## I. Introduction

Data streams are processed one observation at a time, and the relation between inputs and labels can change over time (concept drift). A model that never adapts loses accuracy after a drift. Drift detectors monitor the model's error and raise an alarm so the learner can adapt.

Detectors differ in what they monitor and how they decide. DDM tracks the error rate, EDDM tracks the distance between errors, and ADWIN keeps an adaptive window and compares sub-windows. Their trade-offs (how fast they react, how often they raise false alarms, how quickly the learner recovers) are rarely compared under one protocol.

**Research question (RQ):** Does the choice of drift detector (DDM, EDDM or ADWIN) change detection latency, false alarm rate and recovery speed on streams with known drift?

**Contributions:**
- A single prequential protocol where the three detectors are compared on the same streams, seeds and learner.
- Three metrics defined on streams with known drift points: latency, false alarm rate and recovery speed.
- Preliminary evidence on three synthetic streams with abrupt, recurring and gradual drift.

---

## II. Background and Related Work

### II-A. Data Stream Mining and Online Learning
Prequential (test-then-train) evaluation predicts each observation before learning from it. Drift is a change in the data-generating process; it can be abrupt, gradual or recurring.

### II-B. Drift detectors
- **DDM** monitors the online error rate and its standard deviation. It signals a warning and then a drift when the error exceeds its recorded minimum by a set number of standard deviations.
- **EDDM** monitors the distance between consecutive errors, which makes it more sensitive to gradual drift.
- **ADWIN** keeps a variable-length window and drops the older part when two sub-windows have significantly different means.

### II-C. Baseline
The project builds on the UnimNeuron-EvolvingNF baseline. *[Group to complete: cite Souza et al. and describe the rule/cloud mechanism relevant to drift.]*

*[Group to complete: references for DDM (Gama et al.), EDDM (Baena-García et al.), ADWIN (Bifet & Gavaldà). Verify each manually.]*

---

## III. Proposed Investigation

This is an analysis project. The learner is unchanged; a detector is attached to its error signal and, on alarm, the learner is reset.

| Aspect | Description |
|---|---|
| State stored | Detector statistics over the binary error signal |
| Trigger | Detector alarm |
| Action on alarm | Learner reset |
| Unchanged | Stream order, learner, evaluation protocol |

---

## IV. Experimental Setup

### IV-A. Streams
Three synthetic streams generated with `river`, 12 000 samples each, with known drift points.

| Stream | Samples | Features | Drift type | True drift points |
|---|---:|---:|---|---|
| SEA (10% noise) | 12 000 | 3 | Abrupt, 4 concepts | 3000, 6000, 9000 |
| Sine | 12 000 | 2 | Recurring, 2 concepts | 3000, 6000, 9000 |
| Hyperplane (5% noise) | 12 000 | 6 | Gradual, width 2000 | 6000 |

### IV-B. Evaluation protocol
For each sample: predict, record the error (0/1), learn, then update the detector. On an alarm, the learner is re-created.

### IV-C. Metrics
- **Latency:** samples between a true drift and the first alarm inside a 500-sample tolerance window, averaged over detected drifts.
- **False alarm rate:** alarms not matching any true drift, per 1000 samples.
- **Recovery speed:** samples after a drift until accuracy (window of 100) reaches 95% of its pre-drift value.
- **Missed drifts:** true drifts with no alarm in the tolerance window.

### IV-D. Implementation
Code in `extension/drift.py`, run with `experiments/run_t12.py`.

| Parameter | Value |
|---|---|
| DDM | warm_start 30, warning 2.0, drift 3.0 |
| EDDM | warm_start 30, alpha 0.95, beta 0.9 |
| ADWIN | delta 0.002 |
| Learner (current) | River Hoeffding Tree |
| Seeds | 42–46 |

**Current limitation:** the learner is a Hoeffding Tree, not UnimNeuron. Swapping it in is the next step (the loop takes any model factory).

---

## V. Preliminary Results

**Table I.** Mean over 5 seeds (std in the CSV `results/t12/metrics_summary.csv`).

| Stream | Detector | Latency | False alarms /1000 | Recovery | Missed (of drifts) |
|---|---|---:|---:|---:|---:|
| SEA | ADWIN | 235.0 | 0.1 | 364.9 | 2.2 of 3 |
| SEA | DDM | 267.8 | 0.2 | 305.8 | 2.0 of 3 |
| SEA | EDDM | 315.5 | 0.4 | 311.9 | 1.6 of 3 |
| Sine | ADWIN | 32.1 | 0.2 | 170.7 | 0 of 3 |
| Sine | DDM | 24.1 | 0.1 | 158.1 | 0 of 3 |
| Sine | EDDM | 28.6 | 1.3 | 189.3 | 0 of 3 |
| Hyperplane | ADWIN | 303.0 | 0.2 | 198.6 | 0.6 of 1 |
| Hyperplane | DDM | 238.3 | 0.1 | 164.2 | 0.4 of 1 |
| Hyperplane | EDDM | 265.3 | 0.5 | 102.6 | 0.4 of 1 |

Figures: `results/t12/*_detections.png` (to be generated by `run_t12.py`).

**Observations**
- On Sine (clear recurring drift) all detectors react within about 30 samples; DDM is fastest and EDDM raises the most false alarms (1.3 per 1000).
- On SEA, detectors miss on average 1.6–2.2 of 3 drifts. The 10% label noise makes the error signal noisy, and the drifts between SEA variants change the error rate little.
- On Hyperplane, DDM detects fastest; EDDM recovers fastest with low variability.
- Standard deviations are large relative to the gaps on SEA and Hyperplane, so these differences are not yet conclusive.

---

## VI. Next Steps (until 11 December)
- Replace the Hoeffding Tree with UnimNeuron-EvolvingNF.
- Add the passive baseline (no detector) to quantify the benefit of detection.
- Add Elec2 as a real-data check (no known drift points, so only accuracy and alarm count).
- Sensitivity to detector parameters and statistical tests across seeds.
- Write the final paper in the IEEE template.

## References
*[To verify manually before submission.]*
