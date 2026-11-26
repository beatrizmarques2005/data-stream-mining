# [Paper Title: Concise Description of the Research Question]

**Authors:** [Student 1], [Student 2], [Student 3], [Student 4], [Student 5]
NOVA Information Management School (NOVA IMS), Universidade NOVA de Lisboa, Lisbon, Portugal

> **How to use this template:** it mirrors the official IEEE course template section by section. Replace every `[placeholder]` and delete the `<!-- ... -->` instructions once a section is written (they are invisible when rendered on GitHub). Do not change the section order. When the draft is stable, move the text into the official IEEE LaTeX template; do not alter margins, columns, fonts or spacing. Avoid "superior", "best" or "novel" in the title unless the evidence and literature support it. For groups of 4, delete Student 5.

---

## Abstract

<!-- Write LAST. Compactly: (1) problem/context, (2) gap or RQ, (3) investigation/method, (4) experimental setting, (5) principal result, (6) significance. Report central evidence; avoid vague phrases such as "excellent results". -->

[Self-contained abstract.]

**Keywords:** data streams, online learning, evolving neuro-fuzzy systems, UnimNeuron, [topic keyword], [topic keyword]

---

## I. Introduction

<!-- P1 broader context and why the problem matters. P2 concrete limitation/phenomenon. P3 research gap. P4 explicit research question + investigation. P5 contributions (+ optional one-sentence paper organization). Do not turn this into the literature review. Do not claim superiority before showing evidence. -->

[P1: Data streams require learning systems that process observations sequentially under resource constraints and changing distributions [refs]. Replace with your real motivation.]

[P2: Concrete limitation or phenomenon.]

[P3: Research gap and why it matters.]

[P4: Research question and summary of the investigation.]

**Research question (RQ):** [ ]

**Contributions:**

- We investigate [specific unanswered question].
- We propose / implement / analyse [specific intervention or characterization].
- We evaluate it under [protocol] using [streams / baselines / metrics].
- We provide evidence about [performance / compactness / stability / interpretability].

---

## II. Background and Related Work

<!-- Background = concepts needed to understand the paper. Related Work = what prior research attempted around your RQ. NOT a dissertation-scale review. End by stating what remains unresolved and why your RQ follows. -->

### II-A. Data Stream Mining and Online Learning

<!-- Keep/adapt/delete depending on topic. Define only needed concepts (one-pass learning, prequential evaluation, drift). -->

[Minimum stream-learning background. Foundational references: Domingos & Hulten; Gama et al.]

### II-B. Evolving Neuro-Fuzzy Systems and UnimNeuron

<!-- Only the parts of the baseline needed by your topic: what a rule/cloud is, how the baseline evolves, the relevant UnimNeuron mechanism. Cite the published baseline. Do not present your group's changes as part of the original paper. -->

[Relevant concepts, citing the published UnimNeuron baseline.]

### II-C. Topic-Specific Related Work

<!-- Start from the Expanded Research Topics Catalogue. Organize by mechanisms/ideas, not "Paper A..., Paper B...". Conclude with the unresolved question your project addresses. -->

[Synthesis of the literature on your topic (pruning, drift detection, adaptive aggregation, anomalies, imbalance, interpretability, ...) and the remaining gap.]

---

## III. Baseline and Proposed Approach

<!-- The reader must distinguish: (A) what the published baseline already does, (B) the limitation that motivates the project, (C) exactly what your group changed, added, measured or tested. -->

### III-A. Baseline Architecture

<!-- Only baseline components relevant to the RQ. Cite the original paper/repository. Equations, pseudocode or a diagram only if they improve understanding or reproducibility. -->

[Baseline mechanism your work builds on.]

### III-B. Research Motivation and Limitation

[What remains uncertain, limited, untested or improvable in the baseline.]

### III-C. Proposed Extension or Investigation

<!-- Define what state is stored, when adaptation is triggered, new parameters, what remains unchanged. For analysis-only projects, describe the new experimental characterization instead of inventing a modification. -->

| Aspect | Description |
|---|---|
| State stored | [ ] |
| Trigger | [ ] |
| New parameters | [ ] |
| Unchanged from baseline | [ ] |

[Description precise enough for another researcher to reproduce.]

---

## IV. Experimental Setup

<!-- Must make a FAIR comparison reproducible. Temporal order and evaluation protocol are part of the method. -->

### IV-A. Datasets and Streams

<!-- Source/provenance, sample count, features/classes, temporal order, preprocessing, live or replayed. -->

[Streams used and why they suit the RQ.]

**Table I.** [Dataset summary]

| Stream | Samples | Features | Classes |
|---|---:|---:|---:|
| [ ] | [ ] | [ ] | [ ] |

### IV-B. Evaluation Protocol

<!-- Test-then-train / prequential order. State warm-up, delayed labels, windowed metrics, drift markers if used. -->

[Exact observation-by-observation evaluation sequence.]

### IV-C. Baselines

<!-- At minimum the original baseline you modify/analyse. All methods see the same observations, same order, same metric definitions. -->

[Comparison methods and why each is relevant.]

### IV-D. Metrics

<!-- Metrics must answer the RQ: predictive, structural, drift, interpretability, runtime/memory. Give formulas for non-standard metrics. -->

[Metric definitions.]

### IV-E. Implementation and Reproducibility Details

<!-- Repository/version, packages, hyperparameters, seeds/repetitions, hardware if relevant. Do not hide parameter choices in source code only. -->

**Table II.** [Hyperparameters]

| Parameter | Value / Selection Rule |
|---|---|
| [ ] | [ ] |
| Random seeds | [ ] |

---

## V. Results and Discussion

<!-- RESULTS = what happened. DISCUSSION = why it may have happened. Every major figure/table answers an RQ, hypothesis or methodological claim. Negative results are valid if the experiment is rigorous. No causal language unless the design supports it. The subsections are a menu: combine/remove when justified. -->

### V-A. Predictive Performance

<!-- Report evidence that directly addresses the RQ. Don't describe every number; emphasize relevant patterns and uncertainty. -->

[Text]

**Table III.** [Caption: what is shown + experimental context]

| Method | [Metric 1] | [Metric 2] |
|---|:---:|:---:|
| Baseline | [ ] | [ ] |
| Proposed | [ ] | [ ] |

### V-B. Structural and Complexity Analysis

<!-- Rule count, active features, pruning/merge events, operator distribution, stability, memory/time. A performance-neutral result can matter if the model is smaller, more stable, faster or more interpretable. -->

[Text]

### V-C. Topic-Specific Analysis

<!-- Adapt to drift recovery, anomaly signals, interpretability, imbalance, operator behaviour, etc. -->

[Analysis unique to your topic.]

![Fig. 1. Caption stating what is shown and under which experimental context.](figures/fig1.png)

### V-D. Statistical Analysis

<!-- Only when justified by the design. Report effect sizes/uncertainty; a p-value is not practical importance. Otherwise justify why descriptive evidence is enough. -->

[Statistical comparisons or justification.]

### V-E. Discussion

<!-- Observation -> mechanism -> literature connection -> trade-off -> limitation. Discuss unexpected and negative results explicitly. -->

[Interpretation, trade-offs and limits of generalization.]

---

## VI. Conclusions and Future Work

<!-- Direct answer to RQ -> key evidence -> main limitation/trade-off -> realistic future work. No new experiments, datasets, citations or claims. -->

[Conclusion.]

**Future work:** [ ]

---

## References

<!-- Add topic-specific references from Subkit 2 and your literature search. Verify every reference manually (title, authors, venue, year, pages, DOI) against an authoritative source. Never trust LLM-generated references. In LaTeX these go in references.bib. -->

1. [Souza et al., UnimNeuron baseline]
2. [ ]
3. [ ]

---

## Pre-Submission Checklist

- [ ] Title, abstract, introduction, RQ, captions and conclusion tell the same story
- [ ] Every claim has evidence in a table, figure or reference
- [ ] All references verified and support the sentences they are attached to
- [ ] Baseline and variants compared under identical conditions
- [ ] Seeds, versions, hyperparameters and scripts recorded
- [ ] All `[placeholders]` and instructions removed
- [ ] Ported to the official IEEE template without changing layout
- [ ] Every member can explain all code, equations and figures
