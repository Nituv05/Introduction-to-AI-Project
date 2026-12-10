# data/

Not committed (licences and privacy). Expected layout:

```
data/
  fer2013.csv            original FER2013, 35,887 rows (Kaggle)
  fer2013new.csv         FERPlus votes (github.com/microsoft/FERPlus)
  ferplus_majority.npz   parse cache, created automatically
  clip_features/         cached CLIP embeddings, created by fer.clip_eval
  external/
    rafdb/<emotion>/*.jpg    from scripts/prepare_external.py rafdb
    jaffe/<emotion>/*.png    from scripts/prepare_external.py jaffe
```

Run `bash scripts/download_data.sh` to fetch the first two files.
