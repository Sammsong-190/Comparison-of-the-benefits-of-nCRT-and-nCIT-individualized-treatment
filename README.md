# ESCC nCRT/nCIT individualized-benefit project

This repository contains the reproducible first-stage image-only training code for the Zhejiang nCIT cohort. It is deliberately separate from patient-level data and is intended to be pulled onto an approved GPU node when compute is available.

The locked first-pass protocol is:

- treatment-start cutoff `2021-12-31` for development versus temporal validation;
- patient-level split, with the historical `group` retained only as provenance;
- 2.5D input formed from the previous, central, and next axial slices;
- fixed `3 mm` in-plane physical expansion of the segmentation mask;
- patient-level attention MIL over tumor-containing slices;
- primary `ypT0N0` head with `ypT0` and `ypN0` auxiliary heads;
- non-R0 cases remain in the primary endpoint analysis.
- optional four-pattern supervised contrastive ablation with a capped loss weight;
- explicit `layer4` feature maps for Grad-CAM quality control;
- an image-only `ct_embedding_preclinical` interface reserved for later clinical fusion.

The code does not create a treatment-effect claim from the Zhejiang nCIT arm. It produces a frozen CT representation that can later be evaluated in a dual-treatment cohort. The time-validation cohort is evaluated once after model selection and never determines epochs, thresholds, or hyperparameters.

## Preparation

Export the first worksheet of the deidentified workbook to UTF-8 CSV as `labels.csv`. Keep that file outside the repository. Then run:

```bash
python scripts/build_manifest.py \
  --labels-csv labels.csv \
  --image-dir /path/to/nICT_zjcc_已脱敏 \
  --cache-dir /path/to/cache \
  --output /path/to/manifest.csv

python scripts/qc_nrrd.py \
  --manifest /path/to/manifest.csv \
  --output-csv /path/to/qc.csv \
  --output-summary /path/to/qc_summary.json

python scripts/prepare_cache.py \
  --manifest /path/to/manifest.csv \
  --output-manifest /path/to/manifest_cached.csv

python scripts/train_2p5d.py \
  --manifest /path/to/manifest_cached.csv \
  --output-dir /path/to/runs/zjcc_2p5d_seed20261202 \
  --epochs 20 \
  --batch-size 4 \
  --workers 4 \
  --smoke
```

The smoke run uses one epoch and must complete before the full run. The first full run should use one GPU. Scaling beyond one GPU is deferred until the cache, loss, patient-level batching, and temporal validation outputs are checked. Add `--supcon` only for the pre-registered ablation, with the default `--supcon-lambda 0.05` and a maximum of `0.10`.

The manifest builder preserves `BE`, `BI`, `BL`, CAP-versus-`ypT0`, `ypT0N+`, `cM1`, R0, and historical group fields for audit. It does not silently resolve conflicts. Rows with missing endpoint labels stop dataset construction rather than entering training with inferred labels.

No patient data, NRRD files, manifests, caches, checkpoints, or predictions belong in this repository. The `.gitignore` is intentionally strict because the training code is intended to be shared while the data remain under institutional access control.
