---
marp: true
paginate: true
title: From Scratch to Foundation Models — Facial Emotion Recognition
---
<!-- Export: npx @marp-team/marp-cli report/slides.md --pdf  (or --pptx). Figures come from results/figures/. -->

# From Scratch to Foundation Models
## A Systematic Study of Facial Emotion Recognition

Team: [names] · Introduction to AI · [date]

---

## Why this is harder than it looks

- 48×48 grayscale faces scraped from the web (FER2013, 35,887 images)
- Labels are noisy: 10 annotators per image often **disagree** (FERPlus)
- Papers change model, pretraining and training recipe at the same time

**Our question:** not "what is the best accuracy?" but **why** models succeed and how they fail.

---

## Five research questions

1. **RQ1** Scratch CNN vs. ImageNet transfer vs. ViT vs. CLIP, under one protocol
2. **RQ2** How much does pretraining help with only 1–25% of the labels?
3. **RQ3** Do models confuse the same emotions as humans?
4. **RQ4** Where do models look: eyes, brows, nose, mouth?
5. **RQ5** Do they work on new data, including our own webcam?

---

## Setup: one protocol for every model

- FERPlus majority labels, 8 classes, official train/val/test split
- Same augmentation, AdamW + cosine LR, label smoothing, model selection on val
- 3 seeds per configuration, McNemar + bootstrap tests
- Nested, class-stratified subsets for RQ2

---

## RQ1: Which family wins?

[Table: accuracy / macro-F1 ± std and parameters — copy from results/tables/rq1.csv]
[Significance: results/tables/rq1_significance.csv]
**Takeaway:** [one sentence]

---

## RQ2: Pretraining matters most when labels are scarce

![w:650](../results/figures/rq2_data_efficiency.png)

**Takeaway:** [gap at 1% vs. 100%]

---

## RQ3: Models fail like humans?

![w:900](../results/figures/rq3_confusions.png)

Spearman ρ = [value] · **Takeaway:** [shared confusions]

---

## RQ4: Where do models look?

![w:900](../results/figures/rq4_mean_cams.png)

**Takeaway:** [mouth for happy/surprise? eyes/brows for anger/fear?]

---

## RQ5: Beyond the benchmark

[Table: accuracy on RAF-DB/JAFFE and our webcam set]

**Takeaway:** [size of the drop, best family]

---

## Live demo

- Webcam → face detection → same 48×48 preprocessing as training
- `m` switch scratch CNN ↔ best model · `g` Grad-CAM overlay

*(backup: recorded video)*

---

## Limitations & ethics

- Expressions ≠ inner emotions (Barrett et al., 2019)
- FER2013 is low-res, mostly frontal, demographically unbalanced
- Webcam data collected with consent, never released

---

## Conclusion

- RQ1 … RQ5: [one line each]
- Code, configs and per-image predictions are released

**Questions?**
