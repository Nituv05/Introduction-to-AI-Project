# Transfer Learning for Facial Expression Recognition

Course project, Introduction to AI (IT3160E), HUST, Group 8. We classify a face
into one of eight FERPlus expressions (neutral, happiness, surprise, sadness,
anger, disgust, fear, contempt) on FER2013 images and compare ways of
transferring a pretrained model: CLIP zero-shot, a linear probe on frozen CLIP
features, training from scratch and full fine-tuning.

- **Report:** [`report/Group8_report.pdf`](report/Group8_report.pdf) (source `report/main.tex`)
- **Slides:** [`slides/Group8_slide.pdf`](slides/Group8_slide.pdf) (source `slides/main.tex`)

## Team

Group 8, IT3160E Introduction to Artificial Intelligence, semester 2026.1.
Instructor: Dr. Đàm Quang Tuấn.

| Member | Student ID | Contribution |
|---|---|---|
| Vũ Thường Tín (lead) | 20230091 | Coordination, system and demo, analysis pipeline, perturbation and second-dataset experiments |
| Đoàn Phương Khang | 20235510 | Shared-protocol training, including the same-architecture control and the budget check; report and slides |
| Lê Xuân Nhật Khôi | 202416711 | Pilot training on Kaggle, CLIP baselines, learning-approach, label-fraction and Grad-CAM analyses |
| Bùi Nguyên Vũ | 202416768 | Pilot training on Kaggle, aggregation and statistical analysis of the error, perturbation and second-dataset results |

## Main results

FERPlus test accuracy (%), mean of three seeds unless noted.

| Approach | Model | Accuracy |
|---|---|---|
| Zero-shot | CLIP ViT-B/32 | 43.0 |
| Linear probe | CLIP ViT-B/32 | 84.0 |
| From scratch | VGG-style CNN / ResNet-18 | 86.2 / 85.7 |
| Fine-tuned (ImageNet) | ResNet-18 / ConvNeXt-T / ViT-S/16 | 87.4 / 87.9 / 88.8 |

- **Controlled experiment:** the same ResNet-18 trained from ImageNet and from
  random weights. ImageNet weights add 10.8, 9.0, 8.3, 5.6 and 1.7 points with
  1, 5, 10, 25 and 100% of the training labels. Every matched seed pair favours
  the pretrained model.
- **CLIP probe with few labels:** it is the most accurate approach at every
  reduced fraction (76.1% with 1% of the labels).
- **Annotator agreement:** errors are associated with disagreement between
  annotators. ViT-S/16 reaches 63.0% on faces with less than 60% agreement and
  98.5% on faces with at least 90%.
- **Occlusion:** covering the mouth cuts happiness recall to 5–27%.
- **Perturbations:** accuracy drops sharply under blur, noise and low
  resolution.
- **Synthetic faces (FFER):** accuracy is 44.8–49.3%, and the FERPlus ranking
  of the models is not kept.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -v                       # CPU tests, no data needed
bash scripts/download_data.sh             # FER2013 + FERPlus votes (needs a Kaggle API token)
```

`data/fer2013.csv` must be the original, unshuffled file (35,887 rows), because
the FERPlus votes (`data/fer2013new.csv`) are matched to it by row. Datasets and
face images are never committed (`data/` is git-ignored).

## Reproducing the study

Training uses one shared recipe (`configs/fair/base.yaml`):

- AdamW with 5% warmup, then cosine decay.
- Label smoothing 0.1.
- Learning rate chosen from {3e-5, 1e-4, 3e-4, 1e-3} on validation accuracy.
- Three seeds.

```bash
python scripts/run_fair.py --models vgg_cnn resnet18 --rq2        # CNN, ResNet-18 and the label subsets
python scripts/run_fair.py --models convnext_tiny vit_small
bash scripts/run_extra_gpu.sh                                     # ResNet-18 from random weights + budget check
python -m fer.clip_eval --config configs/clip.yaml                # CLIP zero-shot and linear probe
```

Rebuild every table and figure from the saved runs (no training):

```bash
python scripts/run_fair.py --assemble runs_paper --main-runs runs --extra-fair-dirs runs_fair_scratch
python scripts/crop_faces.py data/external/ffer data/external/ffer_faces        # FFER, doi:10.17632/f7rs6bzkbc.2
python -m fer.evaluate --runs runs_paper/*_frac1_seed* --external ffer=data/external/ffer_faces
python -m fer.explain --run runs_paper/vit_small_frac1_seed0 --regions landmarks  # Grad-CAM regions
python scripts/rq5.py robustness --runs runs_paper
python scripts/rq5.py tables
python scripts/analyze.py --runs runs_paper
```

Each run directory stores `metrics.json`, `meta.json`, `history.csv` and the
predictions of every split, so each number in the report can be recomputed.
The first grid with hand-picked recipes (`configs/*.yaml`,
`notebooks/kaggle_train.ipynb`, `scripts/run_grid.py`) is kept as the pilot
behind the recipe-sensitivity table.

Build the documents (XeLaTeX):

```bash
bash scripts/build_figures.sh                     # TikZ diagrams
(cd report && latexmk -xelatex main.tex)
(cd slides && latexmk -xelatex main.tex)
python scripts/export_overleaf.py ~/Desktop/FER_Overleaf   # self-contained folders for Overleaf
```

## Demo

The demo is a self-contained HTML page. It shows held-out FERPlus test faces and
FFER faces, each with the reference label, the predictions of ViT-S/16 and the
CNN, the softmax scores and Grad-CAM.

```bash
python demo/export_html.py --ferplus-test 5 --images data/external/ffer_faces --per-class 8 \
    --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt runs_fair/final/vgg_cnn_frac1_seed1/best.pt
open results/demo/demo.html
```

The page embeds face images, so it stays in `results/demo/` (git-ignored).
`demo/gallery.py` shows the same faces in an OpenCV window.

## Repository layout

```
configs/fair/       shared training recipe used for the report (configs/*.yaml: pilot recipes)
src/fer/            data loading, models, training, CLIP, evaluation, Grad-CAM, perturbations, metrics
scripts/            training runners, analysis (analyze.py, rq5.py), face crops, figures, Overleaf export
demo/               demo page (export_html.py), image browser (gallery.py), shared model loader (app.py)
notebooks/          Kaggle notebooks for the pilot and shared-recipe training
report/             report source, bibliography, generated tables, TikZ figures
slides/             slide source and HUST beamer theme
results/            generated tables (CSV), figures, Grad-CAM and error statistics
tests/              pytest suite
```

## Ethics

Facial expressions are not a reliable readout of inner emotional states
(Barrett et al., 2019). This project recognises expressions as labelled by
annotators. FER2013 is web-scraped, low-resolution and demographically
unbalanced, so errors may differ across groups. The demo uses dataset images
only, is for education, and must not be used to assess people.
