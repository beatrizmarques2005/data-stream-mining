# Research Proposal — Detector Choice Matters

**Data Stream Mining · M5 Research Proposal**

| | |
|---|---|
| **Topic code** | T12 — DDM vs EDDM vs ADWIN: Detector Choice Matters (Track C – Drift-Aware Learning) |
| **Members** | Beatriz Marques (20231605), Joana Geraldes (20231700), Laura Bernhard (20231606), José Brites (20260505), Rodrigo Gaspar (20260506) |
| **Baseline** | UnimNeuron-EvolvingNF, kept unchanged in `baseline/` |

## Chosen Topic

**Detector Choice Matters: Comparing DDM** (Drift Detection Method)**, EDDM** (Early Drift Detection Method) **and ADWIN** (Adaptive Windowing) **on an Evolving Neuro-Fuzzy Classifier**

## Research Question

When DDM, EDDM and ADWIN watch the same error signal of UnimNeuron, do they make noticeably different decisions about *when* the data has changed? And which one gives the best balance between reacting quickly, avoiding false alarms and not missing real changes?

## Motivation

Data streams change over time (*concept drift*), and a model that does not notice the change, slowly becomes wrong. Drift detectors act as the "alarm system" that tells the model when to react. Many studies use one detector without explaining why. But the three detectors work in different ways, so they may behave very differently on the same data. We want to find out whether this choice really matters for an evolving neuro-fuzzy model like UnimNeuron, which already adapts its rule base on its own.

## What we have so far

### Background Research 
We studied the three main types of drift (below) and how the three detectors work.

The 3 drift types:

- **Abrupt** – the behaviour of the data changes suddenly at one point.
- **Gradual** – the old behaviour is slowly replaced by the new one over a period of time.
- **Recurring** – a previous behaviour disappears and comes back later (often due to seasonality).

The 3 detectors:
- **DDM** tracks the error rate and its standard deviation. It raises a warning, then an alarm, when the error rises clearly above its best level so far.
- **EDDM** tracks the *distance between consecutive errors* instead of the error rate. This makes it more sensitive to slow changes.
- **ADWIN** keeps a window of recent errors that grows and shrinks. It drops the older part of the window when the two parts differ by more than a statistical bound.

### Papers
We located and read the three original papers that introduced each detector (see *Relevant papers*).

### Repository
We set up a shared GitHub repository with a fixed structure:

- `baseline/`: the original UnimNeuron code, never edited
- `extension/`: all of our new code
- `experiments/` and `configs/`: run scripts and settings
- `notebooks/`: environment, model mechanics, baseline reproduction
- `results/`: all outputs

### Baseline reproduced (M3)
We re-ran the reference experiment: 7 evolving fuzzy models on 8 streams, with prequential evaluation.

- **49 of the 56** results match the reference. The mismatches come from the RandomRBFDrift stream, which the original code generates without a fixed seed.
- UnimNeuron (PA version) reached the **best mean accuracy on Elec2** (≈0.80), the real dataset we plan to use.
- On the Agrawal stream with a gradual drift, the Safe version came first in final accuracy (≈0.67). On RandomRBFDrift, both versions were close to chance (≈0.50).
- A Friedman test over all streams gave **p = 0.081**: at the 5% level, no model is significantly better overall.
- UnimNeuron always **ended with 5 rules**, and it ran quickly (≈6 s for 10,000 Elec2 samples).

**Understanding the model.** In notebook 02 we followed the prequential *test-then-train* loop step by step and watched how the rule base evolves over time.

## Hypothesis

Given the different mechanisms behind each detector, we formulate the following hypotheses:

- **ADWIN** should raise the fewest false alarms, because it only signals change when two windows of recent errors are clearly different.
- **EDDM** should react earlier to gradual changes, but raise more false alarms on noisy streams.
- **DDM** should work well for abrupt changes but be slower with gradual ones.
- Because UnimNeuron already adapts by itself, the detectors may change *when* alarms are raised more than they change final accuracy.

## What we change / add / investigate

- Add a drift detector (DDM, EDDM or ADWIN) that watches UnimNeuron's prediction errors as the stream is processed.
- When an alarm is raised, the model reacts in the **same way for every detector**, so the detector is the only thing that differs.
- Record when alarms happen and compare them with the points where we know the drift really happened.

## What stays fixed

- The UnimNeuron baseline code (all new code lives in `extension/`).
- The streams, their order, preprocessing and random seeds. We will fix the seed of every synthetic stream, including the ones the original code leaves unseeded.
- The evaluation protocol: prequential *test-then-train*.
- The reaction to an alarm and the default settings of each detector.

## Baseline comparison

The reference is UnimNeuron **without any detector**, as reproduced above. Each detector is compared against it and against the other detectors, under exactly the same conditions. We may add a simple streaming learner (Hoeffding Tree) as a second reference, to see whether the results depend on the model.

## Intended datasets / streams

- **Synthetic streams with known drift points** (e.g. SEA, Agrawal, STAGGER), built with abrupt, gradual and recurring drift, so we can check whether each alarm is correct.
- **One real dataset** (Electricity / Elec2), where UnimNeuron already performs well, to see how the detectors behave when the true drift points are unknown.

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

We take one synthetic stream with a **single abrupt drift at a known position** and run UnimNeuron under four settings: no detector, DDM, EDDM and ADWIN, each over 5 seeds. We then compare accuracy over time, when each detector raised its alarm, and how many false alarms it gave. If the detectors already disagree here, we extend the study to gradual and recurring drift and to Elec2.