# Research Proposal — Detector Choice Matters

**Data Stream Mining · Final Research Project · M5 Research Proposal**

| | |
|---|---|
| **Topic code** | T12 — DDM vs EDDM vs ADWIN: Detector Choice Matters (Track C – Drift-Aware Learning) |
| **Group** | *Group ID TBD (Registration Sheet)* |
| **Members** | Beatriz Marques (20231605), Joana Geraldes (20231700), Laura Bernhard (20231606), José Brites (20260505), Rodrigo Gaspar (20260506) |
| **Baseline** | UnimNeuron-EvolvingNF, kept unchanged in `baseline/` |

## Working title

**Detector Choice Matters: Comparing DDM, EDDM and ADWIN on an Evolving Neuro-Fuzzy Classifier**

## Research question

When DDM, EDDM and ADWIN watch the same error signal of UnimNeuron, do they make noticeably different decisions about *when* the data has changed — and which one gives the best balance between reacting quickly, avoiding false alarms and not missing real changes?

## Motivation

Data streams change over time (concept drift), and a model that does not notice it slowly becomes wrong. Drift detectors are the "alarm system" that tells the model when to react. Many studies pick one detector without justifying it, but the detectors work in different ways and may behave very differently on the same data. We want to show whether that choice really matters for an evolving neuro-fuzzy model like UnimNeuron, which already adapts its rule base on its own.

## Hypothesis / expected mechanism

- **ADWIN** should raise fewer false alarms, because it only signals change when two windows of recent errors are clearly different.
- **EDDM** should react earlier to slow (gradual) changes, but raise more false alarms.
- **DDM** should work well for sudden changes but be slower with gradual ones.
- Because UnimNeuron already adapts by itself, the detectors may change *when* alarms are raised more than they change final accuracy.

## What we change / add / investigate

- Add a drift detector (DDM, EDDM or ADWIN) that watches UnimNeuron's prediction errors as the stream is processed.
- When an alarm is raised, the model reacts in the **same way for every detector**, so only the detector differs.
- Record when alarms happen and compare them with the moments where we know the drift really happened.

## What stays fixed

- The UnimNeuron baseline code (never edited — all new code lives in `extension/`).
- The streams, their order, preprocessing and random seeds.
- The evaluation protocol: prequential *test-then-train* (each example is first predicted, then used for learning).
- The reaction to an alarm and the default settings of each detector.

## Baseline comparison

UnimNeuron **without any detector** is the reference. Each detector is compared against it and against the others under exactly the same conditions. A simple streaming learner (Hoeffding Tree) may be added as a second reference, to see whether the results depend on the model.

## Intended datasets / streams

- **Synthetic streams with known drift points** (e.g. SEA, Agrawal, STAGGER), built with sudden, gradual and recurring drift, so we can check whether alarms are correct.
- **One real dataset** (Electricity / Elec2), to see how the detectors behave when the true drift points are unknown.

## Metrics

| Type | Metric |
|---|---|
| **Primary predictive** | Prequential accuracy (and Cohen's kappa for imbalanced streams) |
| **Detection quality** | Detection delay, false alarms, missed drifts |
| **Structural / resource** | Number of alarms, number of rules before and after alarms, runtime |

## Relevant papers

1. J. Gama, P. Medas, G. Castillo and P. Rodrigues, "Learning with Drift Detection," *SBIA 2004*, LNCS 3171, Springer, 2004. — introduces **DDM**.
2. M. Baena-García, J. del Campo-Ávila, R. Fidalgo, A. Bifet, R. Gavaldà and R. Morales-Bueno, "Early Drift Detection Method," *4th Int. Workshop on Knowledge Discovery from Data Streams*, 2006. — introduces **EDDM**.
3. A. Bifet and R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," *SIAM Int. Conf. on Data Mining (SDM)*, 2007. — introduces **ADWIN**.

## Minimum Viable Experiment

One synthetic stream with a **single sudden drift at a known position**, run with UnimNeuron under four settings (no detector, DDM, EDDM, ADWIN) over 5 seeds. We compare accuracy over time, when each detector raised its alarm, and how many false alarms it gave. If the detectors already disagree here, we extend the study to gradual and recurring drift and to the real dataset.
