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
  --adjudications /protected/pathology_signed.csv \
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
  --backbone-weights /path/to/resnet18-f37072fd.pth \
  --workers 4 \
  --smoke
```

Both smoke and full training consume development cases only. Run smoke on a small development manifest, then run the full command without `--smoke` in a different empty output directory. Use one GPU. Add `--supcon` only for the prespecified ablation. By default training preserves the development train/selection split and saves a checkpoint. To use an independent development calibration subset, specify the prespecified `--calibration-fraction` (for example `0.15`). This reserves a stratified holdout before model selection, applies intercept-only calibration, and saves the operating point. The decision rule is `p >= threshold`. Ties count toward the 10% empirical false-positive cap on development negatives. Smoke runs produce no frozen calibration or temporal release.

Supply the official torchvision ResNet-18 state dict locally for offline training, or select `--pretrained-backbone` for torchvision-managed weights. A random baseline requires `--no-freeze-early-stages`. Grad-CAM maps follow `layer4_patient_slice_indices` in valid-slice order. Rebuild v3 caches in a fresh cache directory. All central slices in a patient share one square field covering the axial projection of the expanded lesion. `audit.lesion_slice_count` and `audit.selected_z` record slice retention.

The default `wide` window maps −1000 to +1000 HU to [−1, 1]. The optional `prepare_cache.py --window soft` maps −160 to +240 HU to the same range. For a prespecified development comparison use a separate cache directory and output manifest per window, with the same split and seed. Training and frozen evaluation check the actual cache settings. The default learning rates for pretrained runs are `5e-5` for the trainable backbone and `2e-4` for the heads. Retain batch size 4 and the 16-slice cap for the first GPU memory check.

For the local labels export, use `baseline_ct_date` and `surgery_date` for the optional date checks. Missing dates are marked `incomplete` and require source review before a real run. Same-day baseline CT requires separate time-of-day adjudication. File-pair existence is checked before manifest creation. QC stratifies by NRRD image type and reports tumor ROI HU; the global sampled lower tail is not an airway measurement. Review the organ references and final clinical QC separately.

After selecting one final run and recording the checksums of its `best.pt` and `frozen.json`, the evaluation operator invokes `python scripts/evaluate_frozen.py --run-dir /path/to/selected_full_run --manifest /protected/temporal_cached.csv`. Keep the temporal manifest and caches separately permissioned when possible. Multiple seeds and ablations are selected entirely within development. Evaluation writes one new result per run directory. Store the selection and release log centrally to prevent repeated unblinding across run directories.

The signed local CSV has four columns: `patient_id,final_ypT_stage,final_ypN_stage,pathology_review_id`. Use deidentified review references and final numeric T/N stages. Without a signed table the manifest can be prepared for review. Training lists and blocks unresolved eligible patients in the requested split. In the Zhejiang worksheet BE is `术后总病理评估`, BI is `ypT_stage`, and BL is `ypN_stage`. The consistency check compares BE with `(BI == 0 and BL == 0)` and preserves pre-adjudication conflicts. Non-R0 is not an exclusion criterion.

CNN input is CT inside the shared square crop with a default minimum side of 64 mm. The optional manifest fields `anatomy_exclusion_file` and `anatomy_protocol` identify a reviewed binary NRRD (1 = excluded anatomy, including air/lung/vessel/bone under the frozen protocol) on the native CT grid and its provenance/version. For an unevaluable anatomy ring, leave the file blank. The payload holds `x`, QC-only core/ring tensors on the input grid and complete physical grid masks (`qc_grid_masks_packbits`, NumPy big-bit order on the last axis, unpack to recorded X width for Dice). `geometry_audit` in the local CSV records ordered slices, the shared box (normalized XY pixel indices, end exclusive), shape, dtype, CT tensor SHA-256, ring status and retention. Same-grid checks include origin and direction. Prepare external CT and all masks on the approved axial 5 mm grid upstream. The cache builder does not certify slice thickness or contrast phase from voxel spacing. Replace old caches with newly generated ones in a fresh directory. Clinical seven-step QC and pathology sign-off precede real training.

No patient data, NRRD files, manifests, caches, checkpoints, or predictions belong in this repository. The `.gitignore` is intentionally strict because the training code is intended to be shared while the data remain under institutional access control.
