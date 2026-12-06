# DermAI Training Data Preparation Plan

**Plan date:** 13 November 2026  
**Status:** Planning only. No exclusion manifest, derived metadata, split file, code, checkpoint, metric, or experiment output was created or changed.

## 1. Executive summary

This plan defines an exploratory three-model experiment that excludes both records in each of the 12 exact-content duplicate pairs with conflicting diagnostic labels. It keeps the original 2,298-row `dataset/metadata.csv` and image tree unchanged. The proposed derived training index has **2,274 rows** (2,298 minus the 24 explicitly identified rows), retains all six diagnostic classes, and is stored with its exclusion ledger and provenance in a new experiment directory.

The current pipeline has the necessary building blocks to read a selected metadata CSV, hash/validate matched images, create patient/content-grouped splits, train one architecture, and evaluate a saved checkpoint. It does not apply an exclusion manifest, does not accept precomputed shared split files, and its current grouped splitting is not class-stratified. The planned integration is to prepare and validate a derived experiment metadata file, generate one fixed grouped/stratified split set, then have each architecture consume those same split files.

No fresh splits or model metrics are available yet. Expected split counts below are proportional planning targets only; exact grouped split sizes and class supports must be calculated from the generated split artifacts after approval. The NVIDIA RTX 2050 has 4 GB VRAM. Batch size 2 is the proposed starting point because it was used in historical CNN runs; it remains subject to ordinary runtime memory failure and is not a guarantee.

## 2. Current pipeline inspection

### Dataset implementation: `backend/ml/dataset.py`

- `build_class_mapping(labels)` sorts observed labels and assigns zero-based indices. For the current data this is `ACK=0`, `BCC=1`, `MEL=2`, `NEV=3`, `SCC=4`, `SEK=5`.
- `build_records(metadata_path, image_dir, ...)` reads the supplied CSV, requires `img_id`, `diagnostic`, and `patient_id`, maps `img_id` to a supported file by case-insensitive basename, rejects duplicate supported basenames and unmatched IDs, checks image decoding, and computes each file’s SHA-256 as `image_content_hash`.
- The current metadata has 2,298 rows. A fresh read-only hash of the CSV bytes during this planning task was:

  ```text
  SHA-256(dataset/metadata.csv) = 14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527
  ```

  This hash is a snapshot identifier; implementation must recalculate it immediately before deriving the experiment data and stop if it differs from the approved source snapshot.
- `build_leakage_groups(records)` joins records sharing a patient ID or image-content hash, including transitive connections.
- `make_split_manifests(...)` uses `GroupShuffleSplit` twice to create train/validation/test splits. Although it passes `diagnostic` as `y`, `GroupShuffleSplit` does not stratify by `y`; current class distribution is not part of split selection. It writes three split CSVs and a JSON summary, checks group overlap, and ensures every observed class is present in training.

### Training implementation: `backend/ml/train.py`

- `LesionDataset` consumes rows from a split DataFrame, opens each `image_path`, applies shared image preparation and train-only augmentation, and maps `diagnostic` through `class_to_idx`.
- `run(args)` first rejects a non-empty output directory. It then calls `build_records(args.metadata, args.images, ...)`, validates that image decoding did not remove the only row for a class, calls `make_split_manifests`, builds the class map, and trains on those generated DataFrames.
- The exact exclusion integration point is **after `build_records` and its invalid-image/class-presence check, but before `make_split_manifests` and `build_class_mapping`**. At that point each record has its verified `img_id`, diagnosis, patient, path, and computed SHA-256. The exclusion ledger can be validated against those fields; only then should the in-memory records be filtered and passed to splitting. Persist a filtered row index and provenance in the experiment output, never back to the source CSV.
- Current CLI arguments are `--metadata`, `--images`, `--output`, `--architecture`, `--seed`, `--epochs`, `--patience`, `--batch-size`, `--learning-rate`, `--test-fraction`, `--validation-fraction`, `--cpu`, and `--no-pretrained`. The defaults include seed 42, 20 epochs, patience 4, batch size 16, learning rate `1e-4`, and 15% test / 15% validation. `baseline_cnn` forces `pretrained=False`; other models default to pretrained.
- Training writes `best_model.pt`, `training_config.json`, `training_history.json`, `class_mapping.json`, `preprocessing_config.json`, invalid-sample report, and split files under the selected output path. The checkpoint selected each epoch is the best validation macro-F1; ties use lower validation loss. Balanced class weights are computed on train rows only.

### Evaluation and comparison

- `backend/ml/evaluate.py` reads an explicit checkpoint and `--test-manifest`, creates a non-augmented `LesionDataset`, evaluates the held-out rows, and writes `evaluation.json`, confusion-matrix CSV/PNG, and (when present) training-curves PNG under `--output`. The evaluation JSON already includes a SHA-256 of the test-manifest bytes, accuracy, macro/weighted precision, recall and F1, per-class report/support, and confusion matrix.
- `backend/ml/compare_models.py` requires all evaluation reports to have the same test-manifest hash and orders models by validation macro-F1 (then validation loss). Test metrics are reported but do not determine the selected model. The planned experiment must preserve this separation and should also record the shared experiment dataset and train/validation/test manifest hashes in each run’s provenance.

### Existing artifact layout

The inspected `backend/models/` tree contains historical run folders `baseline_cnn/`, `resnet18/`, `resnet18_run1/`, `resnet18_run2/`, `efficientnet_b0_run1/`, and `comparison/`. Completed checkpoints/evaluations are present in the baseline CNN, ResNet18 run 2, and EfficientNet-B0 run 1 directories; other directories contain partial preprocessing/split artifacts. The historical comparison is under `backend/models/comparison/`. Root `.gitignore` ignores all of `backend/models/` and `backend/.torch-cache/`.

Do not reuse any existing folder. New experiment outputs must go under a distinct new path. Because `backend/models/` is ignored by Git, preserve the experiment’s metadata, exclusions, split files, and final summary in the experiment output and arrange any desired backup separately after approval.

## 3. Original dataset preservation strategy

The canonical inputs remain:

- `dataset/metadata.csv` (2,298 original rows; snapshot SHA-256 above).
- `dataset/images/` (the existing image tree).

Do not edit these inputs. The future preparation step should read them, compute and record the original metadata file hash, map all 2,298 IDs to their matched image paths, and compute the raw-byte SHA-256 per image as `build_records` already does. The run must stop if the metadata hash differs from the hash approved for the plan, a filename mapping is ambiguous, an ID is missing, an image is unreadable, or the exclusion checks fail.

The derived dataset fingerprint should be computed from a canonical, sorted row index containing at minimum `img_id`, `diagnostic`, `patient_id`, `lesion_id`, and `image_sha256`. Record the serialization format/column order and hash the resulting bytes. Also record the raw original metadata hash, exclusion-manifest hash, and all split-file hashes. This distinguishes the unchanged source from the experiment’s derived record set.

## 4. Exact 24-row exclusion strategy

The following is the proposed content of a future exclusion ledger; it is **not** a created manifest. Each pair has one content hash shared by its two IDs. The complete ledger would contain one row per image ID (24 rows), with fields such as `pair_id`, `img_id`, `image_sha256`, `diagnostic_at_source`, `patient_id`, `lesion_id`, and `reason`.

| Pair | Image IDs to exclude | Shared image SHA-256 |
|---:|---|---|
| 1 | `PAT_202_307_424.png`; `PAT_202_308_721.png` | `64eb82d804e7bdf3940184fcd6126d65f2a0590805cdd9e94c843b01e805d038` |
| 2 | `PAT_302_650_477.png`; `PAT_302_651_529.png` | `ecb934c6885cb210cf61ac6fb91ea09a99b9d8e6ffe9cd66dbc49bfabfa2f6d4` |
| 3 | `PAT_311_666_191.png`; `PAT_311_667_416.png` | `5e0296e7e90afeb717dd1f86d0d9ae6fb75b78e162f1bd79b2eacfc62ce8abd0` |
| 4 | `PAT_38_1002_34.png`; `PAT_38_1003_68.png` | `68f38859eb5a32caffdb7f38f23b21301dfc811b22ecad038b9fadb629594eb0` |
| 5 | `PAT_38_1002_668.png`; `PAT_38_1003_226.png` | `d409bcc6321c69a4b7a301a37ccd4a360230f3dc0d1f528f110b766b75c12b50` |
| 6 | `PAT_419_2767_323.png`; `PAT_419_833_148.png` | `1ae85988730faf697776cf8d238f6faa302e16a96e4e7966ff18d67900b89f4e` |
| 7 | `PAT_56_86_479.png`; `PAT_56_88_274.png` | `f0d611660cc66dfe30dd8e06b7412bb88d5837543d4d9c2e1e6e3bf7d3af97a2` |
| 8 | `PAT_570_1084_637.png`; `PAT_570_1085_344.png` | `57be8229622151442e4b1be12a2b173241980e0fc58757ed9315f8858b3eb22e` |
| 9 | `PAT_570_1084_939.png`; `PAT_570_1085_429.png` | `ee72376f4f1aaacec409191fcb1e9d3aef35708ddbe1d216a039a1a0924a0742` |
| 10 | `PAT_691_1311_2.png`; `PAT_691_3994_671.png` | `41fcc309522efdb7d6b1d81b44bfc995f22352eb361c62a718389d54fdcf99cc` |
| 11 | `PAT_691_1311_890.png`; `PAT_691_3994_791.png` | `0a8d541f072a4694923b0f286fa43e47c7c083ee66d847ae1af917e27b42fa50` |
| 12 | `PAT_759_1433_914.png`; `PAT_759_1538_566.png` | `8148753acbbfd6921b5d03283ecd53aad435bad72f85c9e9796a2a4513eeeab2` |

The approved filter must remove **both** IDs in every pair. It must not choose a diagnosis, retain one side, or remove any additional same-label duplicate pair. Validation should prove:

1. The ledger has exactly 24 distinct IDs and 12 pair IDs, exactly two rows per pair.
2. Each ID exists exactly once in the source metadata and maps to exactly one supported image file.
3. Each listed ID’s recomputed SHA-256 equals its ledger value; the two records within each pair have identical hashes, differing diagnostic labels, the expected same patient, and distinct lesion IDs.
4. The ledger ID set equals exactly the union of the 12 approved conflicting pairs above; no same-label duplicate pair is included.
5. `source_ids = included_ids ∪ excluded_ids`, the two sets are disjoint, and `included_ids` has exactly 2,274 entries. Thus no other row was excluded or duplicated.
6. The derived dataset retains exactly the existing six labels and has these expected row counts: ACK 724, BCC 834, MEL 52, NEV 243, SCC 186, SEK 235. These counts were derived in memory from the current CSV and exclusion set for planning only; no filtered CSV was written.

## 5. Proposed experiment directory structure

Use a new, unique directory, never a historical model output. Proposed shape:

```text
backend/models/experiments/no_conflicting_duplicates_<date>_s42/
  provenance/
    source_metadata.sha256
    exclusion_manifest.csv                 # future artifact; not created now
    exclusion_manifest.sha256
    preparation_config.json
  data/
    experiment_records.csv                 # 2,274 included rows; future artifact
    experiment_dataset_manifest.json        # counts, source/hash provenance
  splits/
    train.csv
    validation.csv
    test.csv
    split_manifest.json
  baseline_cnn/
    best_model.pt
    training_config.json
    training_history.json
    evaluation/...
  resnet18/
    best_model.pt
    training_config.json
    training_history.json
    evaluation/...
  efficientnet_b0/
    best_model.pt
    training_config.json
    training_history.json
    evaluation/...
  comparison/
    model_comparison.json
    model_comparison.csv
```

Only new outputs belong here. The historical `backend/models/comparison/` must not be used as the destination. Before training, ensure the experiment root is new/empty; the trainer rejects non-empty per-run output directories, but the future preparation step should also reject a reused experiment root to preserve an auditable run.

## 6. Fresh split-generation design

### Groups and stratification

After filtering, recompute hashes for included image files and form connected groups using both `patient_id` and exact `image_sha256` as in `build_leakage_groups`. Assign each connected component wholly to one split.

The existing `GroupShuffleSplit` path is reproducible but not stratified. Scikit-learn’s installed environment exposes `StratifiedGroupKFold`, but group sizes and patients with multiple diagnoses can still prevent exact class balancing. The proposed implementation uses deterministic group-aware candidate selection targeting 70% train, 15% validation, 15% test:

1. From the 2,274 filtered rows and their connected group IDs, generate 1,000 test candidates with `GroupShuffleSplit(n_splits=1000, test_size=0.15, random_state=42)`. Reject any candidate whose train+validation or test subset lacks one of the six labels. For the remaining candidates, score `abs(test_rows/N - 0.15) + sum_c abs(test_class_rows_c/class_total_c - 0.15)`. Choose the lowest score; ties go to the first candidate generated.
2. Freeze that test group set. On the remaining rows, generate 1,000 validation candidates with `GroupShuffleSplit(n_splits=1000, test_size=0.15/0.85, random_state=43)`. Reject candidates missing a label from train or validation. Score `abs(val_rows/N - 0.15) + abs(train_rows/N - 0.70) + sum_c(abs(val_class_rows_c/class_total_c - 0.15) + abs(train_class_rows_c/class_total_c - 0.70))`. Choose the lowest score; ties go to the first candidate.
3. Score only group membership, row counts, and diagnostic counts against predeclared target proportions. Do not use predictions, model scores, or test metrics in split selection. Record the fixed candidate counts, seeds, scikit-learn version, formula, and tie-break.
4. If no candidate satisfies class-presence checks, stop for review rather than breaking patient/content groups. Report achieved supports; do not change the rule after seeing model results.
5. Save a single canonical set of train/validation/test CSVs and freeze it before training. All three architectures must read these same files; do not regenerate model-specific splits.

This grouped candidate-search design gives stratification where feasible while keeping related rows together. Exact 70/15/15 sizes are not guaranteed because patient groups have different sizes. Report the achieved row counts and per-class counts in each split; do not describe target values as actual split results.

### Planning targets (not generated split counts)

If rows were divided exactly 70/15/15 without group constraints, the approximate class-count targets would be:

| Class | 2,274-row dataset | Train target (~70%) | Validation target (~15%) | Test target (~15%) |
|---|---:|---:|---:|---:|
| ACK | 724 | 507 | 109 | 109 |
| BCC | 834 | 584 | 125 | 125 |
| MEL | 52 | 36 | 8 | 8 |
| NEV | 243 | 170 | 36 | 36 |
| SCC | 186 | 130 | 28 | 28 |
| SEK | 235 | 165 | 35 | 35 |
| **Total** | **2,274** | **1,592** | **341** | **341** |

These are rounded proportional benchmarks, not output from a split generator. The group-aware split report must provide actual counts. MEL remains low-support: 52 rows across 36 unique patient IDs after the planned exclusions; SCC has 186 rows across 129 patient IDs. Validation/test MEL support may be only a handful of independent patients, so per-class metrics will be unstable. If any split omits a class, do not train or evaluate until the split plan is reviewed.

### Required split checks and provenance

- All three split ID sets are pairwise disjoint and their union is exactly the 2,274 included IDs.
- Patient-ID sets are pairwise disjoint.
- SHA-256 image-hash sets are pairwise disjoint.
- All six labels are present in train, validation, and test; print row and distinct-patient support by label for each split.
- Persist seed, group construction rule, algorithm, software version, target proportions, achieved counts, class mapping, and SHA-256 for each split CSV.
- Persist source metadata hash, exclusion ledger hash, and experiment-record dataset hash in the split summary.

No split files or class-count results have been generated for this plan.

## 7. Model training configurations

Use the same approved 2,274-row dataset and frozen split files for each model. Proposed starting values are not guaranteed optimal:

| Model | Pretraining | Batch size | Learning rate | Epoch cap | Patience | Seed |
|---|---|---:|---:|---:|---:|---:|
| Baseline CNN | None (current code forces this) | 2 | 0.0001 | 20 | 4 | 42 |
| ResNet18 | ImageNet pretrained | 2 | 0.0001 | 20 | 4 | 42 |
| EfficientNet-B0 | ImageNet pretrained | 2 | 0.0001 | 20 | 4 | 42 |

The current training script uses shared EXIF/RGB/letterbox preprocessing, 224×224 model inputs, train-only flips/affine augmentation, weighted cross-entropy, AdamW, and validation macro-F1 checkpoint selection. Preserve these common settings for comparability. Record all actual settings in each `training_config.json`. The future experiment should pass `TORCH_HOME` pointing at the project-local `backend/.torch-cache` for the cached ResNet18/EfficientNet pretrained weights.

ViT-B/16 is excluded from this first round. Its GPU training feasibility and pretrained-weight availability have not been established.

## 8. Evaluation and reproducibility protocol

### Selection and held-out test discipline

- Select each model’s checkpoint using validation macro-F1 only; use lower validation loss as the existing tie-break.
- Do not calculate or inspect test metrics to tune epochs, hyperparameters, thresholds, preprocessing, or model choice.
- Freeze the dataset, split manifests, model configurations, and checkpoint-selection procedure before test evaluation.
- Evaluate each final selected checkpoint once against the same frozen test CSV. Test results are final descriptive metrics, not another selection signal.
- The existing comparison utility ranks on validation macro-F1 and requires a shared test-manifest hash. Retain this behavior; do not select a model based on its test accuracy/F1.

### Metrics and support

For each architecture, report:

- Test accuracy, macro-F1, and weighted-F1.
- Per-class precision, recall, F1, and support for ACK, BCC, MEL, NEV, SCC, and SEK.
- Confusion matrix with ordered labels and raw counts.
- Achieved train/validation/test class counts and distinct-patient support, especially MEL (52 total rows before splitting) and SCC (186 total rows after the planned exclusion).
- State that low support limits interpretation; the experiment is exploratory and does not establish clinical performance.

The current evaluation JSON already records accuracy, macro/weighted precision, recall and F1, per-class classification report/support, confusion matrix, and test-manifest SHA-256. The implementation plan should extend per-run provenance to include the source metadata hash, exclusion-ledger hash, derived dataset hash, common split hashes, seed, software versions, and actual model configuration. The test-manifest hash must be identical across all three evaluation reports before comparison.

## 9. GPU resource considerations

The machine has an NVIDIA GeForce RTX 2050 with 4 GB VRAM. Historical one-epoch runs used batch size 2 on CUDA for the baseline CNN, ResNet18, and EfficientNet-B0. This supports batch size 2 as a conservative starting point, not a guarantee: desktop GPU use, allocator state, and run settings can affect free memory. The current training code does not use mixed precision or gradient accumulation; batch size 16 (the CLI default) should not be used for this plan without separate memory validation. Run models sequentially and retain each in its own output folder. Stop cleanly on an out-of-memory error; do not overwrite or resume into another model’s directory.

## 10. Risks and unresolved decisions

1. The original metadata hash must be checked again at implementation; the recorded hash applies to the audit snapshot only.
2. The proposed exclusion set removes both records for each conflict without choosing a diagnosis. It removes 6 ACK, 11 BCC, 1 NEV, and 6 SCC rows; MEL and SEK counts are unchanged.
3. Group-aware class stratification may not achieve exact 70/15/15 sizes or ideal class balance. The algorithm, candidate count, objective weights, support acceptance criteria, and deterministic tie-break must be fixed before generating the held-out test split.
4. Even after exclusion, MEL has only 52 rows / 36 unique patient IDs and SCC 186 rows / 129 patient IDs. Small split support yields high uncertainty.
5. `backend/models/` is ignored by Git. Experiment artifacts need an explicit preservation/backup decision; no repository tracking changes are included in this plan.
6. Cached pretrained weights reside in `backend/.torch-cache`; future runs must set the Torch cache environment consistently to avoid unintended downloads.
7. No experiment artifacts or metrics can be promised until the preparation phase is approved, validated, and the training phase is separately approved.

## 11. Step-by-step implementation sequence

1. **Approval checkpoint — data policy and scope.** Approve excluding both records in all 12 listed conflicting pairs for this exploratory experiment only; confirm original dataset remains canonical and unchanged.
2. **Preparation implementation.** Add a new preparation utility (proposed `backend/ml/prepare_experiment.py`) and any needed dataset helpers. It should hash source metadata, validate the approved 24-row ledger against image bytes and metadata, derive the 2,274-row experiment record index, preserve provenance, and fail closed on mismatch. Do not edit source data.
3. **Approval checkpoint — derived data review.** Before training, review the generated exclusion ledger, source/dataset hashes, six-class counts, included/excluded ID set equality, and row count. Stop if any check differs from this plan.
4. **Split implementation.** Update `backend/ml/dataset.py` to create deterministic grouped/stratified splits and record provenance. Add a trainer option in `backend/ml/train.py` to consume a frozen split directory (or an equivalent explicit split manifest), instead of generating different copies for each architecture. Validate patient and hash disjointness.
5. **Approval checkpoint — frozen split review.** Review actual row counts, all six class counts and patient supports, and hashes. Confirm test membership is frozen before training.
6. **Training implementation/configuration.** Add or adapt run commands to use the derived experiment metadata and exact shared split files; allocate unique output folders under the new experiment root. Verify each destination is new/empty before training.
7. **Approval checkpoint — start training.** Obtain explicit approval before executing any of the three training runs. Run sequentially, starting at batch size 2; stop if memory or validation behavior requires a revised plan.
8. **Evaluation after training approval.** Evaluate the selected checkpoint for each architecture against the single frozen test file only after configurations/checkpoints are fixed. Save outputs inside each experiment’s evaluation folder.
9. **Comparison and final provenance.** Confirm matching dataset and split hashes; compare using validation macro-F1. Report test metrics descriptively and preserve the complete config, history, hashes, and class supports. Do not alter historical artifacts.

## 12. Explicit approval checkpoints

This document grants no approval to implement the preparation utility, create the exclusion manifest or derived metadata, generate splits, or start training. The next approvals should be separate:

- Approve the experiment-only exclusion policy and preparation implementation.
- Review and approve the generated 24-row ledger and 2,274-row derived dataset before split creation/training.
- Review and approve actual fresh grouped/stratified split artifacts before training.
- Explicitly approve training runs after the prepared inputs and output paths are reviewed.

Until those approvals, this remains a plan. No source, data, split, checkpoint, metric, database, or existing report was changed by this planning task.
