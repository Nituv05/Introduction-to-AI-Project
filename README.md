# From Scratch to Foundation Models: A Systematic Study of Facial Emotion Recognition

Course project, Introduction to AI. We classify a face image into one of 8
emotions (FERPlus: neutral, happiness, surprise, sadness, anger, disgust,
fear, contempt) and study **how** different model families succeed and fail.

| | Research question | Output |
|---|---|---|
| RQ1 | Under one shared protocol, how do a scratch CNN, ImageNet transfer (ResNet-18, ConvNeXt-T), a ViT and CLIP (zero-shot / linear probe) compare? | `report/tables/rq1*.tex` |
| RQ2 | How much does pretraining help with 1–25% of the training data? | `results/figures/rq2_data_efficiency.pdf` |
| RQ3 | Do models confuse the same emotions that human annotators disagree on? | `rq3_confusions.pdf`, `rq3.tex` |
| RQ4 | Where do models look (eyes, brows, nose, mouth), and does it match FACS? | `rq4_region_density.pdf`, `rq4_mean_cams.pdf` |
| RQ5 | How well do they transfer to unseen data (RAF-DB/JAFFE, our webcam set)? | `rq5.tex` |

Plus a **real-time webcam demo** that switches models live and shows Grad-CAM.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # PyTorch has no wheels for 3.15 yet
pip install -r requirements.txt && pip install -e .
python -m pytest -v                                      # unit + CPU smoke tests, no data needed
```

## Data

```bash
bash scripts/download_data.sh   # FERPlus labels + FER2013 (needs a Kaggle API token)
```

`data/fer2013.csv` must be the **original, unshuffled** file (35,887 rows):
FERPlus votes (`data/fer2013new.csv`) are matched by row. We use the official
FERPlus majority rule and drop `unknown`/not-a-face images (`fer/data/ferplus.py`).

External test sets (RQ5): request RAF-DB from its authors early, and JAFFE from
its Zenodo page, then run `scripts/prepare_external.py`. Collect the webcam set
with the demo's capture mode (consent from every teammate; **never commit faces**:
`data/` and `webcam_set/` are git-ignored).

## Reproducing the study

Training runs on free Kaggle GPUs: open `notebooks/kaggle_train.ipynb`, set your
worker number, and run all cells. The grid is split round-robin between teammates
and resumes if interrupted. Locally the same commands are:

```bash
python -m fer.train --config configs/resnet18.yaml --set seed=0          # one run
python scripts/run_grid.py --quick --worker 0 --n-workers 4              # a shard of RQ1+RQ2 (32 runs; 36 without --quick)
python -m fer.clip_eval --config configs/clip.yaml                       # CLIP zero-shot + probes (RQ1/RQ2)
python -m fer.explain --run runs/resnet18_frac1_seed0 --regions landmarks  # Grad-CAM regions (RQ4; --layer last for the coarse last layer)
python scripts/error_gallery.py --runs runs/vit_small_frac1_seed0 runs/vgg_cnn_frac1_seed0  # error analysis
python scripts/rq5.py speed && python scripts/rq5.py robustness       # RQ5: speed, webcam-like conditions
python scripts/rq5.py tables                                             # RQ5 tables + figure
bash scripts/finish_rq5.sh                                               # RQ5 on the webcam set, once captured
python scripts/analyze.py                                                # all tables + figures
```

**Fair protocol (the runs the report uses).** The first grid (`configs/*.yaml`) used a
hand-picked recipe per model and is kept as a pilot. The reported models are retrained
with one shared recipe (`configs/fair/base.yaml`); only the learning rate differs, chosen
from the same grid on validation accuracy, then 3 seeds at the chosen value
(`notebooks/kaggle_fair.ipynb`, sessions A/B/C):

```bash
python scripts/run_fair.py --models vgg_cnn resnet18 --rq2                # session A (+ RQ2 subsets)
python scripts/run_fair.py --models convnext_tiny                         # session B
python scripts/run_fair.py --models vit_small                             # session C
python scripts/run_fair.py --assemble runs_paper --main-runs runs         # fair runs + CLIP
python scripts/analyze.py --runs runs_paper
```

Every run writes `runs/<model>_frac<f>_seed<s>/` with `metrics.json`,
`meta.json`, `history.csv` and per-split `predictions_*.npz`, so every number in
the report can be recomputed from saved predictions.

**Protocol (configs/base.yaml).** Same splits (FERPlus train/val/test), same
augmentation, AdamW + warmup/cosine, label smoothing 0.1, model selection on
validation accuracy, 3 seeds. Subsets for RQ2 are class-stratified and nested
(1% ⊂ 5% ⊂ …) and get at least 1,500 optimisation steps.

## Demo

```bash
python demo/app.py --checkpoints runs/vgg_cnn_frac1_seed0/best.pt runs/resnet18_frac1_seed0/best.pt
```

`m` switch model · `g` Grad-CAM overlay · `c` capture mode (`0`–`7` saves a
labelled crop) · `s` screenshot · `q` quit. `--video file.mp4` replays a
recording as a backup for the live presentation. On macOS, allow camera access
for your terminal app.

**Without a camera** (presentation backup): build one self-contained HTML page
showing held-out FERPlus test faces and synthetic FFER faces, each with the
correct answer, the model's answer, its probabilities and Grad-CAM.

```bash
# optional: synthetic faces, Mendeley Data doi:10.17632/f7rs6bzkbc.2 (CC BY 4.0), unzipped to data/external/ffer
python scripts/crop_faces.py data/external/ffer data/external/ffer_faces   # same face crop as the webcam demo
python demo/export_html.py --ferplus-test 5 --images data/external/ffer_faces --per-class 8 \
    --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt runs_fair/final/vgg_cnn_frac1_seed1/best.pt
open results/demo/demo.html
```

The page embeds face images: it stays in `results/demo/` (git-ignored); do not
publish it. `demo/gallery.py` shows the same faces in an OpenCV window.
To evaluate all checkpoints on the synthetic faces (RQ5, new faces):
`PYTHONPATH=src python -m fer.evaluate --runs runs_paper/*_frac1_seed? --external ffer=data/external/ffer_faces`,
then `python scripts/analyze.py --runs runs_paper && python scripts/rq5.py tables`.

## Repository layout

```
configs/            shared protocol (base.yaml) + per-model overrides
src/fer/
  data/             FERPlus loading, stratified subsets, shared transforms, image folders
  models/factory.py scratch CNN + timm backbones, checkpoint save/load
  train.py          training entry point
  clip_eval.py      CLIP zero-shot and linear probe
  evaluate.py       external datasets (RQ5)
  explain.py        Grad-CAM + face-region statistics (RQ4)
  metrics.py        accuracy/F1, McNemar, bootstrap, model-vs-human confusion
  results.py        run directory format and loaders
scripts/            data download, grid runner, external-set preparation, analysis
notebooks/          Kaggle training notebook
demo/app.py         webcam demo; gallery.py / export_html.py: demo on images
report/figures/     TikZ architecture diagrams (bash scripts/build_figures.sh)
scripts/face_figures.py  slide figures with faces (git-ignored: results/figures/faces_*)
report/             paper (LaTeX), slides, generated tables
docs/PLAN.md        plan and scope; docs/TASKS.md: per-member tasks
```

## Limitations and ethics

Facial expressions are not a reliable readout of inner emotional states
(Barrett et al., 2019); this project recognises *posed or displayed
expressions* as labelled by annotators. FER2013 is web-scraped, low-resolution
and demographically unbalanced, so errors are unlikely to be uniform across
groups. The demo is for education only and must not be used to judge people.
