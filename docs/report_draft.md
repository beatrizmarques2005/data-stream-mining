# Detector Choice Matters? Comparing DDM, EDDM and ADWIN on the Error Stream of an Evolving Neuro-Fuzzy Classifier

**Authors:** Beatriz Marques, Joana Geraldes, Laura Bernhard, José Brites, Rodrigo Gaspar
NOVA Information Management School (NOVA IMS), Universidade NOVA de Lisboa, Lisbon, Portugal

---

## Abstract

Concept drift detectors are often attached to online learners without justifying the choice of detector. We study whether this choice matters for UnimNeuron, an evolving neuro-fuzzy classifier whose rules select their own logical connective. DDM, EDDM and ADWIN monitor the same 0/1 prequential error stream of two UnimNeuron variants (Safe and PA). The streams are SEA with abrupt and gradual drift and Sine with recurring drift, all with known drift points, plus a rotating-hyperplane control and the real Elec2 stream. Each synthetic stream is repeated with five seeds. Alarms are matched to the known drifts to measure delay, false alarms, missed drifts and F1. Two extra analyses log the rule base around drifts and alarms and test whether resetting the model on every alarm improves accuracy. Over 30 (stream, seed, model) blocks with known drifts, the detectors differ significantly in F1 (Friedman p = 0.020, Kendall's W = 0.13), false alarms (p = 0.0001, W = 0.33) and missed drifts (p = 0.0005, W = 0.25). No detector dominates. DDM raises the fewest false alarms (0.04 per 1000 samples, precision 0.70) but finds only 32% of the drifts. ADWIN misses the fewest drifts and has the highest mean F1 (0.44), and EDDM raises the most false alarms. All three overall differences remain significant after Holm correction; the per-regime differences do not. Most of ADWIN's false alarms come from decreases of the error: keeping only its alarms on a rising error cuts its false alarms from 0.18 to 0.03 per 1000 samples and raises its F1 to 0.50. How detectable a drift is depends mainly on how much it raises the model's error. The rule base of UnimNeuron stays frozen after the first samples and does not react to these drifts. Resetting on alarms helps only where the drift reverses the concept (+7 accuracy points on Sine with PA), and the accuracy gain does not differ between detectors (p = 0.95).

**Keywords:** data streams, concept drift, drift detection, evolving neuro-fuzzy systems, UnimNeuron, prequential evaluation

---

## I. Introduction

Data streams arrive one observation at a time, potentially without end, and must be processed with bounded memory and time [3], [17]. Their distribution can also change over time. This *concept drift* makes a model learned on past data increasingly wrong [4], [5]. A common response is to pair the learner with a drift detector that monitors its error and raises an alarm when the error changes, so that the model can be adapted or rebuilt [4].

Several detectors are in common use. DDM [6] monitors the error rate, EDDM [7] the distance between consecutive errors, and ADWIN [8] an adaptive window of recent values. Because these mechanisms differ, they may raise alarms at different times and with different frequencies on the same stream. Yet many studies use a single detector with default settings and give no reason for choosing it. Comparative studies exist [9], but they usually pair detectors with simple base learners such as naive Bayes or Hoeffding trees.

Evolving neuro-fuzzy systems learn their rule base online and are often presented as able to follow changes in the data on their own [10], [11]. UnimNeuron [1] is a recent model of this family whose rules select an AND-like, OR-like or compensatory connective from the data. It is not known how standard drift detectors behave on the error stream of such a model, nor whether their alarms add anything to the model's own structural adaptation.

This paper asks: **when DDM, EDDM and ADWIN monitor the same UnimNeuron error stream, do they take different drift decisions, and which one gives the best balance between detection delay, false alarms and missed drifts under abrupt, gradual and recurring drift?** Following the research proposal, we tested three hypotheses. H1: ADWIN raises fewer false alarms. H2: EDDM reacts earlier to gradual drift but raises more false alarms. H3: DDM performs well on abrupt drift but is slower on gradual drift.

**Contributions:**

- A controlled comparison of DDM, EDDM and ADWIN on identical UnimNeuron error streams, covering three drift regimes with known drift points (5 seeds each), a control stream and a real stream, with a Friedman/Nemenyi analysis.
- A structural log of the rule base (rule births, rejected rule creations, rule age) around true drifts and around alarms, showing that the rule base does not react to these drifts.
- An analysis of whether resetting the model on alarms is useful, which separates *well-timed* alarms from *useful* ones.
- A reproducible code archive that keeps the published baseline unchanged.

---

## II. Background and Related Work

### II-A. Data Streams, Concept Drift and Prequential Evaluation

Data stream mining involves extracting knowledge from continuously arriving data and adapting models as new observations become available. Unlike traditional datasets, which are usually treated as fixed collections of data, data streams continuously evolve as new entries arrive over time. To learn from these evolving data streams, online learning is used as a machine learning approach in which a model is updated incrementally as new data arrives, either one observation or a small batch at a time, instead of being trained on a static, stored dataset all at once.

However, continuously receiving new observations is not the only challenge in data stream mining. The underlying data distribution may also change over time, a phenomenon known as concept drift. A data stream classifier sees each observation $(x_t, y_t)$ once and in order [3]. Concept drift is a change in the joint distribution $P(x, y)$ [4]. When only $P(y \mid x)$ changes, the drift is *real*: the decision boundary moves even though the inputs look the same [4], [5]. 

Concept drift can be classified according to how it unfolds over time. *Abrupt* drift occurs when the underlying concept changes suddenly at a specific point. *Gradual* drift happens when observations from the old and new concepts coexist during a transition. *Incremental* drift refers to a progressive change in the underlying concept, while *recurring* drift occurs when a previously observed concept returns [4], [5].

Stream learners are usually evaluated *prequentially* (test-then-train): each observation is first used to test the model and then to train it [3], [18]. This evaluation approach reflects the chronological nature of data streams, allowing model performance to be monitored as new observations arrive.

### II-B. Drift Detectors

Drift detectors monitor a model's prediction errors over time to identify changes in the underlying data distribution. Although they share this objective, they use different statistical approaches, which can lead to differences in detection timing and frequency.

The Drift Detection Method (DDM) [6] monitors the classification error rate $p_t$ and its standard deviation $s_t$, assuming that errors follow a Bernoulli distribution. It records the minimum observed value of $p_t + s_t$, raising a warning when the current value exceeds this minimum by two standard deviations and a drift alarm when it exceeds it by three. EDDM [7], instead, monitors the distance between consecutive classification errors and its standard deviation. By tracking the decrease in the average distance between errors, it was designed to detect gradual changes earlier. It raises a warning or drift alarm when the ratio between the current and maximum observed distance statistics falls below predefined thresholds.

ADWIN [8] uses a variable-sized window of recent observations, which grows while the data remains stable. It compares the means of two sub-windows and, when their difference is statistically significant according to a confidence parameter $\delta$, removes the older portion of the window. Unlike DDM and EDDM, it does not have a separate warning zone. These three detectors therefore rely on different mechanisms: DDM monitors the error rate, EDDM monitors the distance between errors, and ADWIN compares distributions across time windows. All three are available in the River library [15].

### II-C. Evolving Neuro-Fuzzy Systems and Drift

Fuzzy systems represent knowledge through interpretable IF-THEN rules, which operate on degrees of truth between 0 and 1 rather than rigid yes/no decisions. Neuro-fuzzy systems combine this rule-based reasoning with neural network learning capabilities, allowing the model to learn and adjust its fuzzy rules from data. Evolving systems extend this approach by dynamically adapting their internal structure as new observations arrive, for example, by adding, modifying, merging or removing rules [10], [11]. This ability to continuously update their structure makes evolving neuro-fuzzy systems particularly suitable for data stream environments, where the underlying patterns may change over time.

UnimNeuron [1] is a neuro-fuzzy neuron that introduces automatic connective selection in its rule antecedents. Using an order-invariant unimum-based aggregation, it can dynamically exhibit conjunctive (AND-like), disjunctive (OR-like) or compensatory behaviour, depending on the data. Unlike approaches that rely on fixed logical connectives, this mechanism allows the model to represent different types of relationships between input variables without requiring manual operator selection. The resulting rules retain an interpretable structure while providing flexibility in how input conditions are combined [1].

Although evolving neuro-fuzzy systems can adapt their rule structures as new data arrives, this structural adaptation does not necessarily address every type of concept drift. Rule antecedents describe regions of the input space, meaning that creating a new rule is primarily a response to changes in the input values. However, a real drift that changes only $P(y \mid x)$ does not necessarily require a new rule, since the input distribution may remain unchanged. Comparative studies of drift detectors [9] have investigated their detection performance across different learning settings, but how these detectors interact with evolving rule-based models remains less explored. In particular, it is still unclear whether external drift detectors provide additional benefits when the underlying classifier already adapts its structure over time. This is the research gap addressed in our work.

---

## III. Baseline and Research Design

### III-A. UnimNeuron Baseline

The experiments are based on the published UnimNeuron-EvolvingNF implementation [1], [2] (commit 668ab69), with the baseline left unchanged. Each rule ($r$) represents a region of the input space and is defined by a centre ($c_r$), a width ($\sigma_r$), a support count and feature weights ($w_r$), estimated from class separability. For an input ($x$), the rule computes Gaussian memberships ($a_j$) for each feature, which are combined with the corresponding feature weights to obtain contributions:

$h_j = w_{r,j}a_j + (1-w_{r,j})e,\quad e=0.5.$

These contributions are then combined using the *unineuron* aggregation. Depending on their values, the rule adopts a conjunctive (minimum), disjunctive (maximum) or compensatory (mean) behaviour [1].

As new observations arrive, the model updates its rule base by either adapting an existing rule or creating a new one. If the input falls outside the region covered by the current rules, as determined relative to the running global mean, a new rule is created with an initial support of 1. Newly created rules may then be merged with similar ones according to the `tau_merge` threshold. Additionally, when the number of rules exceeds `max_rules`, the rule with the lowest support is removed.

Two variants of the model are considered, Safe and PA, which share the same evolving rule structure but differ in how they produce predictions. 

- **Safe** maintains class histograms for each rule, applying exponential forgetting and updating them only when the rule is sufficiently activated and close to the incoming observation

- **PA** learns a Passive–Aggressive linear classifier on the rule activations.

The baseline evaluates both with a prequential loop (`prequential_nf_generic`).

### III-B. Motivation

The original UnimNeuron evaluation focuses on predictive performance and rule-base evolution, without investigating the role of external concept drift detectors. Although the model can adapt its rule structure as new observations arrive, it remains unclear whether this adaptation is sufficient to capture changes in the underlying data distribution. Furthermore, the use of different detection mechanisms may lead to different alarm patterns, even when monitoring the same prediction error stream. This study therefore investigates how DDM, EDDM and ADWIN compare when monitoring UnimNeuron, and whether their detection decisions provide useful information about changes in the data.

### III-C. Investigation

**The study is analysis-only: the model is unchanged and the detector is the only factor that varies.**

The investigation is divided into two parts: a controlled comparison of the three detectors and an analysis of the effect of resetting the model following detected drift. In the main comparison, the detectors operate independently and only monitor the model's prequential prediction errors. Consequently, all detectors receive the same 0/1 error stream, defined as $e_t = \mathbb{1}[\hat{y}_t \neq y_t]$, ensuring that differences in detection behaviour result from their detection mechanisms rather than changes in the model.

**Table I.** Elements of the investigation.

| Aspect | Description |
|---|---|
| Monitored signal | 0/1 prequential error stream $e_t = \mathbb{1}[\hat{y}_t \ne y_t]$ of the unmodified model |
| Detectors | DDM, EDDM, ADWIN (river 0.26.1, default parameters) |
| Main comparison | Detectors only monitor; the model, and therefore the error stream, is identical for all detectors |
| Structural log | Per update: rule births (new rule kept), rejected creations (rule created and removed at once), mean rule age |
| Reset analysis | On every counted alarm, model and detector restart from scratch at the next sample |
| Unchanged | Baseline code and hyperparameters, streams and order, preprocessing, prequential loop |


A *rejected creation* refers to an update in which no new rule is retained and no existing rule changes its support. Since adapting or merging into an existing rule increases its support, this situation indicates that a new rule was created but immediately removed because the maximum number of rules had been reached.

The experimental loop is instrumented to record structural changes while preserving the original model behaviour. Its predictions were verified to match those produced by the baseline's own evaluation loop across all runs.

---

## IV. Experimental Setup

### IV-A. Streams

**Table II.** Streams. The synthetic streams are generated with river [15]; concept $k$ uses seed $s + k$.

| Stream | Regime | Samples | Features | Classes | Ground truth |
|---|---|---:|---:|---:|---|
| SEA_Abrupt [12] | Abrupt | 12 000 | 3 | 2 | concepts 0→1→2→3 switch at 3000, 6000, 9000 |
| SEA_Gradual [12] | Gradual | 12 000 | 3 | 2 | same concepts, sigmoid transitions of width 1000 centred at 3000, 6000, 9000 |
| Sine_Recurring [6] | Recurring | 12 000 | 2 | 2 | functions F0→F1→F0→F1 switch at 3000, 6000, 9000 |
| Hyperplane [13] | Control | 12 000 | 6 | 2 | none (continuous slow rotation) |
| Elec2 [14] | Real | 45 312 | 8 | 2 | none |

SEA uses 10% label noise, and its four concepts differ only in the threshold applied to $x_1 + x_2$, meaning that abrupt and gradual drift involve transitions between the same concepts. Sine F1 reverses the labels of F0, producing a recurring drift that strongly affects the model. In both SEA and Sine only $P(y \mid x)$ changes. UnimNeuron stays close to chance on the rotating hyperplane (accuracy 0.50 with Safe, 0.54 with PA), so its error stream contains no detectable change. We therefore use it as a control on which every alarm is false. Elec2 [14] contains 45,312 half-hour observations from the New South Wales electricity market (May 1996 to December 1998), with eight features and a binary target indicating whether the electricity price increased relative to its 24-hour moving average. Following the baseline implementation, all streams are min-max scaled using the minimum and maximum values of the complete stream before the online evaluation.

### IV-B. Evaluation Protocol

At each time step, the model first predicts the label of the incoming observation $x_t$. The prediction is then compared with the true label $y_t$, producing a binary error signal $e_t = \mathbb{1}[\hat{y}_t \neq y_t]$. Finally, the model is updated using the labelled observation $(x_t,y_t)$. On its first sample the model predicts class 0. The first 1,000 samples of each stream are used as a burn-in period, allowing the model to stabilise before drift detection begins. Consequently, detectors only start processing the error stream from sample 1,001 onwards.

**Detection window.** The window of a drift at $d$ with transition width $w$ is $[d - w/2,\ d + w/2 + \tau]$, with $w = 0$ for abrupt and recurring drift, $w = 1000$ for gradual drift, and tolerance $\tau = 500$. Alarms are processed chronologically: the first alarm falling within a drift's detection window is counted as a true positive (TP), while all other alarms, including subsequent alarms for an already detected drift, are counted as false positives (FP). Any drift without a corresponding TP is considered missed.

**Reset analysis.** The run is repeated once per detector. In the reset analysis, each counted alarm triggers the replacement of both the model and the detector with fresh instances. The reset takes effect at the next sample, meaning that the new model starts learning from scratch and a new burn-in period of 1,000 samples begins. No limit is imposed on the number of resets during a stream.

**ADWIN on error increases only.** ADWIN tests for a change of the mean in both directions, whereas DDM and EDDM only react to an increase of the error. A drop of the error usually means that the model is recovering, not that a new drift has started. As a sensitivity check, ADWIN is therefore re-run keeping only the alarms raised while its error estimate rises, as in MOA's Hoeffding Adaptive Tree, both in the monitoring runs and in the reset runs. The main comparison uses ADWIN with all its alarms.

### IV-C. Reference

A passive UnimNeuron model, without an external drift detector or reset mechanism, is used as the reference. It is evaluated using the same prequential procedure and stream configuration as the other experiments. This provides a baseline against which the predictive performance of the reset strategies can be compared.

### IV-D. Metrics

- **Delay**: alarm position minus window start, averaged over TPs. It is counted from the start of the transition, so gradual delays include part of the transition.
- **Precision** = TP / alarms, **recall** = TP / drifts, **F1** = their harmonic mean (0 without TP).
- **False alarms per 1000 samples**, counted over the samples after burn-in.
- **Missed drifts**, out of 3.
- **Detector cost** per sample and relative to the model's update time.
- **Accuracy gain** of resets = $acc_{reset} - acc_{passive}$, over the whole stream and inside the detection windows.
- **Structural measures** from Table I, around true drifts and around alarms (500 samples before and after).

**Statistics.** One block is one (stream, seed, model) combination in which the three detectors watched the same error stream. Detectors are ranked per block, and the Friedman test checks whether the mean ranks differ, with Kendall's $W = \chi^2_F / (N(k-1))$ as the effect size [16]. When Friedman is significant (α = 0.05), the Nemenyi post-hoc test identifies which pairs differ [16]. The tests are run on all ground-truth streams together (30 blocks) and per regime (10 blocks). The accuracy gain is also tested over all 42 blocks. Delay is not tested because it only exists when a drift is detected. The Friedman p-values are corrected for multiple testing with the Holm method in two families: the three tests on all ground-truth streams, and the nine per-regime tests. The accuracy-gain test is a single test. With only 10 blocks each, the per-regime tests are exploratory.


### IV-E. Implementation and Reproducibility

**Table III.** Settings (identical for every run). - **Experimental parameters??????**

| Parameter | Value |
|---|---|
| UnimNeuron Safe | `max_rules` = 5, `tau_merge` = 0.62, other arguments as in the baseline `main()` |
| UnimNeuron PA | `max_rules` = 5, `tau_merge` = 0.68, C = 0.25 |
| DDM | warm start 30, warning 2.0, drift 3.0 |
| EDDM | warm start 30, α = 0.95, β = 0.90 |
| ADWIN | δ = 0.002 |
| Burn-in / tolerance / structural window | 1000 / 500 / 500 samples |
| Seeds | 42, 52, 62, 72, 82 (synthetic streams); Elec2 run once |
| Software | Python 3.13.5, river 0.26.1, NumPy 2.2.6, SciPy 1.18.1, scikit-posthocs 0.17.0 |

UnimNeuron is deterministic, making the stream the only source of randomness. All code, configurations, tests and results are available in the project repository, with the original baseline preserved in `baseline/`. A full run takes approximately 15–30 minutes, depending on the machine.

---

## V. Results

### V-A. Passive Performance and Error Increase at Drift

Without a detector, PA is more accurate than Safe on every stream: SEA 0.72 vs 0.61, Sine 0.75 vs 0.66, Elec2 0.81 vs 0.60. Table IV shows how much each drift raises the error, which is the only change a detector can see.

**Table IV.** Mean error in the 500 samples before the transition starts and after it ends (mean ± std over 3 drifts × 5 seeds).

| Stream | Model | Before | After | Increase |
|---|---|:---:|:---:|:---:|
| SEA_Abrupt | Safe | 0.361 | 0.396 | +0.035 ± 0.133 |
| SEA_Abrupt | PA | 0.259 | 0.264 | +0.005 ± 0.068 |
| SEA_Gradual | Safe | 0.362 | 0.401 | +0.039 ± 0.125 |
| SEA_Gradual | PA | 0.268 | 0.278 | +0.010 ± 0.064 |
| Sine_Recurring | Safe | 0.329 | 0.433 | +0.104 ± 0.046 |
| Sine_Recurring | PA | 0.147 | 0.814 | +0.667 ± 0.084 |

The SEA drifts barely change the error, while the Sine drifts raise it by 10 points (Safe) and 67 points (PA).

### V-B. Detection Quality

**Table V.** Detection quality per stream (mean over 5 seeds and both models; delay over runs with a detection).

| Stream | Detector | F1 | Precision | Recall | Delay | FA per run | Missed (of 3) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| SEA_Abrupt | DDM | 0.04 | 0.17 | 0.03 | 429 | 0.6 | 2.9 |
| | EDDM | 0.03 | 0.04 | 0.13 | 104 | 11.8 | 2.6 |
| | ADWIN | **0.23** | 0.23 | 0.23 | 261 | 2.0 | 2.3 |
| SEA_Gradual | DDM | 0.16 | 0.67 | 0.13 | 954 | 0.2 | 2.6 |
| | EDDM | 0.07 | 0.11 | 0.17 | 809 | 10.5 | 2.5 |
| | ADWIN | **0.42** | 0.53 | 0.37 | 1040 | 0.9 | 1.9 |
| Sine_Recurring | DDM | **0.81** | 0.87 | 0.80 | 75 | 0.4 | 0.6 |
| | EDDM | 0.48 | 0.49 | 0.67 | 139 | 4.4 | 1.0 |
| | ADWIN | 0.66 | 0.54 | 0.93 | 47 | 2.9 | 0.2 |
| **All** | DDM | 0.34 | **0.70** | 0.32 | – | **0.4** | 2.0 |
| | EDDM | 0.19 | 0.27 | 0.32 | – | 8.9 | 2.0 |
| | ADWIN | **0.44** | 0.44 | **0.51** | – | 1.9 | **1.5** |

Across the streams with known drifts:

- **DDM** has the highest precision (0.70) and the fewest false alarms (0.04 per 1000 samples), but a recall of only 0.32.
- **ADWIN** finds the most drifts (recall 0.51, 1.5 missed per run) and has the highest mean F1 (0.44).
- **EDDM** raises the most false alarms (0.81 per 1000 samples, more than 20 per run on SEA with Safe) and has the lowest F1 (0.19).

The best detector depends on the stream. ADWIN is best on both SEA streams, and DDM is best on Sine (F1 1.00 with PA). On SEA with PA, where the error rises by 1 point or less, no detector finds any abrupt drift in any seed. Where EDDM detects a gradual drift it is the earliest (809 vs 954 for DDM and 1040 for ADWIN), but it detects few of them. On Sine, ADWIN reacts fastest (47 samples). Fig. 1 shows a typical Sine run.

![Fig. 1. Rolling error (window 200) of UnimNeuron Safe and PA on Sine_Recurring (seed 42) with the warnings (thin) and alarms (thick) of each detector; red dashed lines are the true drifts.](../results/figures/timeline_Sine_Recurring.png)

**Streams without ground truth.** On the Hyperplane control, DDM raises no alarm, ADWIN almost none (0 and 0.02 per 1000 samples for Safe and PA) and EDDM 0.80–0.93 per 1000 samples. On Elec2, EDDM raises 6.1 (Safe) and 3.7 (PA) alarms per 1000 samples, against 1.3 and 0.18 for DDM and 0.83 and 0.09 for ADWIN.

**Cost.** Each detector costs about half a microsecond per sample or less (ADWIN 0.21, EDDM 0.43, DDM 0.53 µs), which is below 0.12% of the model's own update time.

### V-C. Statistical Comparison

**Table VI.** Friedman test (mean ranks, 1 = best). p is uncorrected and $p_{Holm}$ is Holm-corrected within its family; bold marks p < 0.05.

| Scope | Metric | Blocks | DDM | EDDM | ADWIN | p | $p_{Holm}$ | W |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| All GT streams | F1 | 30 | 1.97 | 2.32 | **1.72** | **0.020** | **0.020** | 0.13 |
| All GT streams | FA / 1000 | 30 | **1.40** | 2.23 | 2.37 | **0.0001** | **0.0002** | 0.33 |
| All GT streams | Missed | 30 | 2.17 | 2.23 | **1.60** | **0.0005** | **0.0011** | 0.25 |
| SEA_Abrupt | F1 / FA / Missed | 10 | – | – | – | 0.076 / 0.070 / 0.068 | 0.27 / 0.27 / 0.27 | 0.26–0.27 |
| SEA_Gradual | F1 / FA / Missed | 10 | – | – | – | **0.026** / **0.032** / 0.087 | 0.18 / 0.19 / 0.27 | 0.24–0.36 |
| Sine_Recurring | F1 / FA / Missed | 10 | – | – | – | **0.045** / **0.014** / **0.014** | 0.23 / 0.12 / 0.12 | 0.31–0.43 |
| All streams | Accuracy gain | 42 | 1.98 | 1.99 | 2.04 | 0.95 | 0.95 | 0.001 |

Over all ground-truth streams the detectors differ in all three detection metrics, with small to moderate effects (W = 0.13–0.33), and all three differences remain significant after Holm correction. In the Nemenyi post-hoc test (Fig. 2):

- DDM raises significantly fewer false alarms than EDDM (p = 0.004) and ADWIN (p = 0.0005).
- ADWIN misses significantly fewer drifts than EDDM (p = 0.038).
- No pair differs significantly in F1; the closest is EDDM vs ADWIN (p = 0.053).

Per regime, the uncorrected p-values are below 0.05 on gradual drift (F1 and false alarms) and on recurring drift (all three metrics), and above it on abrupt SEA drift, where all detectors perform poorly. However, no per-regime difference remains significant after Holm correction ($p_{Holm}$ ≥ 0.12). With 10 blocks per regime, these results only indicate a trend.

![Fig. 2. Critical-difference diagrams of the mean ranks over the 30 ground-truth blocks; detectors joined by a bar are not significantly different (Nemenyi, α = 0.05).](../results/figures/stats_cd_diagram.png)

### V-D. Structural Behaviour of the Rule Base

Both variants reach `max_rules` = 5 within the first samples and keep 5 rules. After burn-in no rule is born in any run, and the mean rule age at the end equals the stream length. Between 88% and 98% of the updates are rejected creations (883–983 per 1000 samples): the sample falls outside the region covered by the rules, a rule is created with support 1, and that rule is removed at once as the least supported. Because rule creation depends only on $x$, the log is identical for Safe and PA.

The rate of rejected creations does not change around drifts. It is 480 vs 481 per 500 samples before vs after the SEA abrupt drifts, and 438 vs 442 on Sine. Around the alarms of every detector it is about 450–470 per 500 samples, both before and after. The drift is therefore not visible in the rule base, only in the error stream.

### V-E. Usefulness of Alarms: Reset on Alarm

**Table VII.** Prequential accuracy without a detector and with a reset on every alarm (mean over seeds).

| Stream | Model | No detector | DDM | EDDM | ADWIN |
|---|---|:---:|:---:|:---:|:---:|
| SEA_Abrupt | Safe | 0.613 | 0.613 | 0.612 | 0.613 |
| SEA_Abrupt | PA | 0.719 | 0.719 | 0.722 | 0.696 |
| SEA_Gradual | Safe | 0.613 | 0.613 | 0.613 | 0.613 |
| SEA_Gradual | PA | 0.716 | 0.716 | 0.719 | 0.679 |
| Sine_Recurring | Safe | 0.659 | 0.639 | 0.626 | 0.655 |
| Sine_Recurring | PA | 0.746 | **0.814** | 0.777 | **0.818** |
| Hyperplane | Safe | 0.501 | 0.501 | 0.501 | 0.501 |
| Hyperplane | PA | 0.536 | 0.536 | 0.525 | 0.525 |
| Elec2 | Safe | 0.597 | 0.597 | 0.604 | 0.603 |
| Elec2 | PA | 0.810 | 0.809 | 0.809 | 0.810 |

Resets help clearly only on Sine with PA. Overall accuracy rises by 6.8 (DDM) and 7.2 (ADWIN) points, and accuracy inside the drift windows rises from 0.19 to 0.62 and 0.65. Elsewhere resets are neutral or harmful. They cost 0.4–3.3 points on Sine with Safe, and ADWIN's resets cost 2.3 and 3.7 points on SEA with PA, where most of its alarms are false. The accuracy gain does not differ between detectors (Friedman p = 0.95).

### V-F. Sensitivity Check: ADWIN on Error Increases Only

**Table VIII.** ADWIN with all alarms and with alarms on a rising error only (ground-truth streams, mean over 5 seeds and both models).

| ADWIN | F1 | Precision | Recall | FA per 1000 | Missed (of 3) |
|---|:---:|:---:|:---:|:---:|:---:|
| All alarms | 0.44 | 0.44 | 0.51 | 0.18 | 1.5 |
| Increase only | 0.50 | 0.71 | 0.44 | 0.03 | 1.7 |

Keeping only the alarms on a rising error removes 83% of ADWIN's false alarms and only a few true detections. Its precision then reaches DDM's level (0.71 vs 0.70) with a higher recall (0.44 vs 0.32), but this variant was not included in the statistical tests. The effect is largest on Sine with PA, where F1 rises from 0.57 to 1.00 and the 4.6 false alarms per run disappear: these alarms marked the drop of the error after the model had adapted to the new concept. On the Hyperplane control, the variant raises no alarm, and on Elec2 its alarms fall from 37 to 15 (Safe) and from 4 to 2 (PA). In the reset runs, it also removes most of ADWIN's losses on SEA with PA (−0.8 and −0.3 points instead of −2.3 and −3.7) and keeps the +7.2-point gain on Sine with PA.

---

## VI. Discussion

**Detector choice matters, but as a trade-off.** The three detectors take significantly different decisions on the same error stream, and no detector is best on every criterion. DDM is conservative: it fires rarely and is usually right when it does, but it misses most weak drifts. ADWIN finds more drifts at the cost of more false alarms than DDM. EDDM is dominated on these streams, with as many missed drifts as DDM and the most false alarms. In practice, ADWIN is preferable when missing a drift is costly and DDM when a false alarm is costly, for example when every alarm triggers an expensive retraining. Part of this trade-off comes from how the detectors are used rather than from their statistics. ADWIN also signals when the error falls, and when only its alarms on a rising error are kept, it is as precise as DDM while still finding more drifts (Section V-F).

**The size of the error increase matters more than the drift type.** On SEA the four concepts differ only slightly in their threshold, so few labels change and UnimNeuron's error rises by at most 4 points. Every detector struggles there, and with PA (error increase ≤ 1 point) no abrupt drift is ever detected. On Sine the concept is reversed and all detectors react within 38–173 samples on average. The poor results on SEA therefore reflect drifts that barely affect the model, not only weak detectors. Comparing detectors by drift type alone, without the effect of the drift on the monitored model, can be misleading.

**Hypotheses.**

- **H1** (ADWIN raises fewer false alarms) is *not supported*. DDM raises the fewest. ADWIN raises far fewer than EDDM in absolute numbers, but their ranks do not differ significantly (p = 0.86). Restricted to alarms on a rising error, ADWIN raises slightly fewer false alarms than DDM (0.03 vs 0.04 per 1000 samples), but this variant was not tested statistically.
- **H2** (EDDM reacts earlier to gradual drift but raises more false alarms) is *partly supported*. EDDM raises the most false alarms on every stream, consistent with its sensitivity to the spacing of errors [7]. Its earlier detection of gradual drift rests on few detected drifts and was not tested statistically.
- **H3** (DDM does well on abrupt drift but is slower on gradual drift) is *mixed*. DDM is the best detector on the abrupt reversals of Sine but almost never detects the abrupt SEA drifts (F1 0.04). It is slower on gradual drift (954 samples) than on Sine (75), but so are the other detectors.

**The rule base does not see real drift.** UnimNeuron creates rules from the position of $x$, and with `max_rules` = 5 every new rule has the lowest support and is removed immediately. The rule base is therefore frozen after the first samples, and only the consequents adapt. Since SEA and Sine change $P(y \mid x)$ and not $P(x)$, the antecedents have nothing to react to. This qualifies the common view that structural evolution handles drift [11]. Here, for real drift and a capped rule base, the error stream, and hence a detector, is the only place where the drift becomes visible.

**Well-timed alarms are not necessarily useful.** A reset helps only when the old consequents are actively wrong and slow to unlearn, as for PA on the reversed Sine concept. When the drift is weak, a reset throws away a model that still works, so false alarms (ADWIN on SEA with PA) and even true alarms (all detectors on Sine with Safe) reduce accuracy. Usefulness therefore depends on the model and on the adaptation strategy, not only on detection quality.

**Limitations.**

- The study uses five seeds per synthetic stream and a single Elec2 run. Per regime there are only 10 blocks, and the Safe and PA blocks of one seed share the same stream, so they are not fully independent.
- The detectors use river's default settings without tuning. The only variant tested is ADWIN restricted to error increases.
- The per-regime tests have only 10 blocks each and do not survive Holm correction.
- All tasks are binary, and SEA's drifts are weak for this model, which limits what the abrupt vs gradual comparison can show.
- Min–max scaling uses the range of the whole stream, inherited from the baseline, which leaks a little future information.
- The adaptation tested is a full reset; partial strategies such as resetting only the consequents were not evaluated.

---

## VII. Conclusion

The choice of drift detector changes the drift decisions taken on UnimNeuron's error stream. DDM, EDDM and ADWIN differ significantly in F1, false alarms and missed drifts, with small to moderate effects. DDM gives the fewest false alarms and highest precision, ADWIN the fewest missed drifts and highest F1, and EDDM the most false alarms. Most of ADWIN's false alarms come from decreases of the error, so restricting it to error increases gives a precise and sensitive detector. Which drifts can be detected depends mainly on how much they raise the model's error. UnimNeuron's capped rule base does not react to real drift, so a detector is the only signal of change. Resetting on alarms improves accuracy only when the drift reverses the concept, and the gain does not depend on the detector.

**Future work:** tune the detector thresholds on separate streams; use drifts with a controlled effect on the error; compare reset strategies that keep the antecedents and renew only the consequents; and allow rule replacement (a larger `max_rules` or forgetting of rule support) to see whether structural adaptation can complement a detector.

---

## Reproducibility and AI-Use Statement

All code, configuration (seeds, parameters, library versions), tests and outputs are in the project repository. The published baseline is kept unchanged, and the full experiment runs from a single notebook (`notebooks/complete.ipynb`). The only generative AI tool used was Claude Code (Anthropic), for coding assistance, debugging, documentation and auditing the repository. All generated code was run, tested and checked against the baseline's own evaluation loop. The authors reviewed all code and text and take responsibility for them.

---

## References

<!-- Verify every entry (authors, title, venue, year, pages, DOI) against the original source before submission. -->

[1] P. V. de Campos Souza, "UnimNeuron: Automatic connective selection for interpretable neuro-fuzzy rules," in *Proc. IEEE Int. Conf. Fuzzy Systems (FUZZ-IEEE)*, 2026, doi: 10.1109/FUZZ69877.2026.11626369.

[2] P. V. de Campos Souza, "UnimNeuron-EvolvingNF: Reproducible research codebase," GitHub repository, 2026. [Online]. Available: https://github.com/pdecampossouza/UnimNeuron-EvolvingNF

[3] J. Gama, "A survey on learning from data streams: Current and future trends," *Progress in Artificial Intelligence*, vol. 1, no. 1, pp. 45–55, 2012.

[4] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, Art. 44, 2014.

[5] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under concept drift: A review," *IEEE Trans. Knowledge and Data Engineering*, vol. 31, no. 12, pp. 2346–2363, 2019.

[6] J. Gama, P. Medas, G. Castillo, and P. Rodrigues, "Learning with drift detection," in *Advances in Artificial Intelligence – SBIA 2004*, LNCS vol. 3171. Springer, 2004, pp. 286–295.

[7] M. Baena-García, J. del Campo-Ávila, R. Fidalgo, A. Bifet, R. Gavaldà, and R. Morales-Bueno, "Early drift detection method," in *Proc. 4th Int. Workshop on Knowledge Discovery from Data Streams*, 2006.

[8] A. Bifet and R. Gavaldà, "Learning from time-changing data with adaptive windowing," in *Proc. SIAM Int. Conf. Data Mining (SDM)*, 2007, pp. 443–448.

[9] P. M. Gonçalves Jr., S. G. T. de Carvalho Santos, R. S. M. Barros, and D. C. L. Vieira, "A comparative study on concept drift detectors," *Expert Systems with Applications*, vol. 41, no. 18, pp. 8144–8156, 2014.

[10] P. P. Angelov and D. P. Filev, "An approach to online identification of Takagi-Sugeno fuzzy models," *IEEE Trans. Systems, Man, and Cybernetics, Part B*, vol. 34, no. 1, pp. 484–498, 2004.

[11] E. Lughofer and P. Angelov, "Handling drifts and shifts in on-line data streams with evolving fuzzy systems," *Applied Soft Computing*, vol. 11, no. 2, pp. 2057–2068, 2011.

[12] W. N. Street and Y. Kim, "A streaming ensemble algorithm (SEA) for large-scale classification," in *Proc. 7th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2001, pp. 377–382.

[13] G. Hulten, L. Spencer, and P. Domingos, "Mining time-changing data streams," in *Proc. 7th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2001, pp. 97–106.

[14] M. Harries, "SPLICE-2 comparative evaluation: Electricity pricing," Univ. of New South Wales, Tech. Rep., 1999.

[15] J. Montiel et al., "River: Machine learning for streaming data in Python," *Journal of Machine Learning Research*, vol. 22, no. 110, pp. 1–8, 2021.

[16] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *Journal of Machine Learning Research*, vol. 7, pp. 1–30, 2006.

[17] P. Domingos and G. Hulten, "Mining high-speed data streams," in *Proc. 6th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2000, pp. 71–80.

[18] J. Gama, R. Sebastião, and P. P. Rodrigues, "On evaluating stream learning algorithms," *Machine Learning*, vol. 90, no. 3, pp. 317–346, 2013.
