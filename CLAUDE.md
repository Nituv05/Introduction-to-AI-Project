# CLAUDE.md

Context for Claude Code (and for teammates) working in this repository.

## Project

- **Title:** Transfer Learning for Facial Expression Recognition
- **Course:** Introduction to AI (IT3160E), HUST. Group 8, instructor Dr. Đàm Quang Tuấn. Deadline 2026-12-15.
- **Team:** Vũ Thường Tín (lead), Đoàn Phương Khang (ran the shared-protocol GPU training), Lê Xuân Nhật Khôi, Bùi Nguyên Vũ.
- **Task:** 8-class expression recognition on FER2013 faces with FERPlus majority labels (neutral, happiness, surprise, sadness, anger, disgust, fear, contempt).
- **Language:** the team talks in Vietnamese; the report, slides and code are in English.

The source of truth for the framing and the numbers is `report/main.tex`, `slides/main.tex` and the generated tables in `report/tables/`. The team edits the documents on Overleaf: after a change there, copy the sources back into `report/` and `slides/` and rebuild `Group8_report.pdf` and `Group8_slide.pdf` at the repository root.

### Framing (decided; do not change without the lead)

Two axes of comparison under one training protocol:

1. **How much of the model is learned from the labels:** CLIP zero-shot → linear probe on frozen CLIP features → fine-tuning an ImageNet model → training from scratch. Repeated with 1, 5, 10, 25 and 100% of the training labels. The **same ResNet-18 from ImageNet and from random weights** isolates the effect of pretraining.
2. **Architecture family:** ResNet-18, ConvNeXt-T, ViT-S/16, all fine-tuned. Used to test whether findings hold across families, **not** to rank them. These models also differ in size, input size and pretraining data, so they are compared as complete configurations.

The report and slides frame the work as four practical problems (they do not use H1–H4 labels; the labels below are shorthand for the team):

- **H1, limited training data:** pretraining helps most when labels are scarce. This is the primary, controlled experiment.
- **H2, ambiguous and imbalanced labels:** model errors are associated with annotator disagreement.
- **H3, limited interpretability:** which face regions the models use, checked with Grad-CAM and occlusion.
- **H4, changing image conditions:** FERPlus accuracy does not carry over to image perturbations or to the FFER dataset.

H2–H4 are exploratory analyses. The one criterion fixed in advance is for the scratch control: the gain at 1% must exceed the gain at 100%, on average and in each seed pair.

The **real-time webcam demo was dropped.** Nothing in the report or slides mentions webcam, real-time use or speed.

The demo is `results/demo/demo.html`, built by `demo/export_html.py`. It is a static page that shows ViT-S/16 and CNN predictions and Grad-CAM on FERPlus test faces and FFER faces. It cannot take a new image. A `demo/predict.py` for arbitrary images was proposed but not written.

### FFER: what it is and what it is not

FFER is a set of Stable Diffusion faces (CC BY 4.0). Before evaluation, faces are cropped with the same Haar detector as the demo (`scripts/crop_faces.py`).

It is **not** the same distribution as FER2013:

- the faces are synthetic;
- the labels are prompt labels that no person has checked;
- the classes are balanced, while FERPlus is dominated by neutral;
- the images are 64 px colour portraits with a different framing;
- there is no contempt class.

Treat its absolute accuracy as a stress test, not as accuracy on new real faces. Comparing models on it is fair, because every model sees the same images.

## Key results (all from `report/tables/`, `results/tables/`)

All numbers are FERPlus test accuracy (%) unless noted.

| | Value |
|---|---|
| CLIP zero-shot / CLIP linear probe | 43.0 / 84.0 |
| Scratch CNN / ResNet-18 (scratch) | 86.2 / 85.7 |
| ResNet-18 / ConvNeXt-T / ViT-S/16 (fine-tuned) | 87.4 / 87.9 / 88.8 |
| At 1% of labels: CLIP probe / ResNet-18 / CNN / ResNet-18 (scratch) | 76.1 / 62.6 / 54.4 / 51.7 |
| ImageNet gain for ResNet-18 at 1 / 5 / 10 / 25 / 100% | +10.8 / +9.0 / +8.3 / +5.6 / +1.7 points |

- **ImageNet gain:**
  - Every seed pair has the same sign.
  - McNemar is significant in 14 of 15 pairs.
  - The H1 criterion is met in all 3 pairs.
- **Twice the training budget (seed 0):**
  - With 100% of labels, the gap shrinks from 2.0 to 1.0 points. Part of the gain is faster optimisation.
  - With 1% of labels, the gap stays (9.4 to 10.2 points).
- **Family comparison:**
  - Fine-tuned families are within about 1 point of each other, not consistently across seeds.
  - ViT-S/16 vs CNN: +2.7 points, significant in 9 of 9 seed pairs.
- **H2:**
  - Spearman ρ between model and human confusions: 0.71–0.85.
  - ViT-S/16 accuracy rises from 63% to 98.5% with annotator agreement.
- **H3:** covering the mouth cuts happiness recall to 5–27%.
- **H4, perturbations:** large drops under blur, noise and low resolution. ViT-S/16 is the most robust in 7 of 9 conditions.
- **H4, scratch vs pretrained ResNet-18 under perturbations:** pretraining helps under dim light and tilt, but the scratch model is better under blur, noise and low resolution.
- **H4, FFER accuracy:**
  - CNN 46.3, ResNet-18 44.9, ResNet-18 (scratch) 44.8, ConvNeXt-T 49.3, ViT-S/16 45.3.
  - The FERPlus ranking is not kept, and the pretraining gain disappears.

**Never invent or round numbers by hand.** Regenerate the tables and quote them.

## Repository layout

```
src/fer/            library: data/ (FERPlus loading, subsets, folders), models/factory.py,
                    train.py, evaluate.py (external sets), clip_eval.py, explain.py (Grad-CAM),
                    robustness.py (perturbations), metrics.py, results.py (loads runs; model_key)
configs/fair/       the fair-protocol configs actually used (configs/*.yaml are older pilot recipes)
scripts/            run_fair.py (sweep/select/final/subsets, --assemble), analyze.py (all tables/figures),
                    rq5.py (robustness, occlusion, tables), crop_faces.py, export_overleaf.py,
                    build_figures.sh (TikZ), run_extra_gpu.sh (scratch control + budget check)
demo/               export_html.py (the demo page), gallery.py (browse folders), app.py (shared model loader;
                    its webcam loop is no longer used)
report/             main.tex (HUST template), refs.bib, tables/*.tex (generated except models.tex), figures/
slides/             main.tex (HUST beamer theme)
results/            tables/*.csv, figures/*.pdf|png, rq5/*.csv (committed; small)
tests/              pytest, CPU only, no data needed
```

Git-ignored, local only:

- `data/`: FER2013 CSV, FERPlus votes, caches, external sets.
- Run directories:
  - `runs/`: pilot runs.
  - `runs_fair/`: main fair-protocol runs.
  - `runs_fair_scratch/`: ResNet-18 from random weights.
  - `runs_fair_long/`: the twice-the-budget check.
  - `runs_paper/`: symlinks assembled for the paper.
- `logs/` and `results/demo/`.

The run directories come from Khang's zips (`runs_fair.zip`, `runs_extra.zip`). Ask the lead for them; they are not on GitHub.

## Setup and common commands

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # use Python 3.12
pip install -r requirements.txt && pip install -e .
python -m pytest -v                                      # 44 tests, CPU, no data needed
```

Rebuild the analysis from existing runs (no training):

```bash
# 1. link main + scratch-control runs into runs_paper/ (model key: resnet18_scratch)
python scripts/run_fair.py --assemble runs_paper --main-runs runs --extra-fair-dirs runs_fair_scratch
# 2. FFER evaluation of trained checkpoints (writes external_ffer.json into each run)
python scripts/crop_faces.py data/external/ffer data/external/ffer_faces
python -m fer.evaluate --runs runs_paper/*_frac1_seed* --external ffer=data/external/ffer_faces
# 3. perturbations, then every table and figure
python scripts/rq5.py robustness --runs runs_paper     # --models X to redo only some models
python scripts/rq5.py tables
python scripts/analyze.py --runs runs_paper
```


Build the documents with XeLaTeX via latexmk (TinyTeX works):

```bash
bash scripts/build_figures.sh                            # TikZ diagrams in report/figures (pdflatex)
(cd report && latexmk -xelatex main.tex)                 # about 40 pages
(cd slides && latexmk -xelatex main.tex)                 # about 39 pages
python scripts/export_overleaf.py ~/Desktop/FER_Overleaf # self-contained folders for Overleaf
```

After any edit, check `main.log` for `undefined` references and `Overfull` boxes.

## Fair training protocol (what the numbers mean)

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.05 |
| Batch | 64 |
| Schedule | 5% warmup, then cosine |
| Label smoothing | 0.1 |
| Dropout | 0.1 |
| Precision | Mixed |
| Learning rate | Grid {3e-5, 1e-4, 3e-4, 1e-3}, chosen on **validation** accuracy (test is never used for a choice) |
| Seeds | 3 |
| Epochs | 30 |
| Early stopping | Patience 8, counted in validation checks |

Subset runs:

- They are scheduled for at least 1,500 updates. 10 of the 36 subset runs still stopped earlier.
- Subsets are class-stratified and nested.
- They depend only on the seed, so a pretrained run and a scratch run with the same seed use the same images.

Learning rates and their caveats:

- Selected learning rates: CNN 3e-4, ResNet-18 1e-3 (both initialisations), ConvNeXt-T 1e-3, ViT-S/16 1e-4.
- Three of these configurations picked the edge of the grid.

## Rules

- **Do not start training runs** or GPU jobs unless the lead asks. Teammates run experiments; the analysis uses existing runs.
- **Never fabricate results.** Every number in the report and slides must trace to a generated table or CSV.
- **Never commit faces or data:**
  - nothing from `data/`;
  - no FER2013 or FFER images, no `results/figures/faces_*`, no `*_gallery.png`, no `results/demo/`;
  - no checkpoints, no zips of runs, no credentials.
- The Overleaf export and the demo page contain faces. Keep them private.
- **Commits:**
  - Short imperative summaries, for example "Add the ResNet-18 scratch control to the analysis".
  - No `Co-Authored-By: Claude` or any other AI attribution.
  - Commit or push only when asked.
- **Slides style:**
  - Concise.
  - No "RQ"/"H1" labels on slides.
  - Math only where needed.
  - Plain hanging-indent references.
  - Title page lists one member per line as "Name -- MSSV".
- **Keep the report and slides in sync:** when a number changes in one, change it in the other.
- Wording of the claims:
  - Say "is associated with", "for the evaluated configurations" or "under the evaluated recipe".
  - Avoid "proves".
  - Do not claim that FFER accuracy equals accuracy on new real faces.
  - Do not rank ConvNeXt-T against ViT-S/16.

## Open items (as of 2026-12-15)

- Recompile on Overleaf after the last fixes (slide 34 "9/9 pairs", no hardware name, demo wording), or upload the zips from `scripts/export_overleaf.py`.
- Optional: `demo/predict.py` for arbitrary images.
- Optional: a domain classifier between FER and FFER crops, to measure how different the two sources are.
- Prepare answers for likely questions:
  - why these three families;
  - why FFER;
  - what the scratch control shows;
  - what is still a limitation (the control covers only ResNet-18; the budget check uses one seed).
