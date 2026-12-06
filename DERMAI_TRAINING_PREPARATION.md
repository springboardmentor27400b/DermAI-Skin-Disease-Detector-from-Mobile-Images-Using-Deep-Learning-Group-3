# DermAI ML Training Pipeline Preparation

**Audit date:** 13 November 2026  
**Scope:** Read-only preparation audit. No training was started and no dataset, checkpoint, metric, comparison, account, or database state was changed.

## Executive summary

- The active classification dataset contains 2,298 metadata rows, all matched one-to-one by image basename to 2,298 supported image files. All matched files decoded successfully.
- The six-class mapping is `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, and `SEK`, sorted alphabetically by `build_class_mapping`.
- The saved manifests in the baseline CNN, ResNet18, and EfficientNet-B0 runs each contain 1,595 train, 346 validation, and 357 test rows. Their split memberships are identical.
- Direct checks of patient IDs and SHA-256 image hashes found no patient or byte-identical-image overlap between train, validation, and test.
- There are 15 pairs of byte-identical images within the dataset; each pair belongs to the same patient, but 12 pairs have conflicting diagnostic labels. This does not cross the grouped split boundary, but presents a data-quality concern for training and interpretation. No labels were changed or excluded.
- The machine has an RTX 2050 with 4 GB VRAM and CUDA-enabled PyTorch. CNN training is technically possible at the already demonstrated batch size of 2. ViT-B/16 training is unproven and resource-constrained.
- Three saved classifier checkpoints load through the current inference loader and produce six logits on a CPU forward pass. No ViT or segmentation checkpoint is present.
- The training script refuses to use a non-empty output directory. The commands below use separate, new experiment paths under the ignored `backend/models/` tree. This isolation was verified by code inspection; no training write probe was performed.

## Dataset audit

### Metadata and image files

`dataset/metadata.csv` has 2,298 rows and includes the required `img_id`, `diagnostic`, and `patient_id` fields. There are no blank values in those fields and no duplicate `img_id` values. The `dataset/images/` directory contains:

- 2,298 supported image files (`.jpg`, `.jpeg`, `.png`, `.webp`), all with unique basenames matching metadata IDs.
- 3 ZIP archives (`imgs_part_1.zip`, `imgs_part_2.zip`, `imgs_part_3.zip`). These are source/archive files, not three additional image samples. Counting every file in the directory yields 2,301 files; counting image samples yields 2,298.
- No unmatched supported image files, duplicate supported-image basenames, or corrupt matched images were found. All 2,298 matched images passed Pillow decode verification.

### Six-class mapping and distribution

The current mapping is exactly:

```text
ACK=0, BCC=1, MEL=2, NEV=3, SCC=4, SEK=5
```

| Label | Rows |
|---|---:|
| ACK | 730 |
| BCC | 845 |
| MEL | 52 |
| NEV | 244 |
| SCC | 192 |
| SEK | 235 |
| **Total** | **2,298** |

MEL is comparatively sparse (52 rows). The model pipeline uses balanced class weights computed from the training split, but weighting does not replace adequate class support or external validation.

### Exact-content duplicates and label conflicts

SHA-256 was computed for every supported image file. The audit found 15 groups of byte-identical images, each consisting of two metadata rows (30 rows total). Every duplicate group belongs to one patient, so these are not cross-patient duplicates. Twelve groups have different diagnostic labels between the byte-identical copies; all 15 have different lesion IDs. The duplicate rows are retained in the present dataset and manifests. Do not silently relabel, remove, or merge them. Before drawing stronger conclusions from a new experiment, decide on a documented treatment for these rows; any filtering policy requires review and explicit authorization.

## Split and leakage verification

The manifests and split CSVs were read from:

- `backend/models/baseline_cnn/splits/`
- `backend/models/resnet18_run2/splits/`
- `backend/models/efficientnet_b0_run1/splits/`

Each run reports the same split sizes and patient counts:

| Split | Rows | Patients |
|---|---:|---:|
| Train | 1,595 | 961 |
| Validation | 346 | 206 |
| Test | 357 | 206 |
| **Total** | **2,298** | **1,373** |

Every split CSV path resolved to one of the audited image files. Split membership by `img_id` is identical across all three runs. For each pair of splits (train/validation, train/test, validation/test), both patient-ID overlap and exact-content-hash overlap are zero. The split generator in `backend/ml/dataset.py` builds connected groups joining shared patient IDs and byte-identical image hashes, then applies deterministic `GroupShuffleSplit` with seed 42. The generated split artifacts record the same strategy and row counts.

This confirms leakage separation for the current saved manifests. It does not resolve the conflicting labels among duplicated copies within a single patient/split.

## Existing training configurations and artifacts

Saved classifier runs all used seed 42, batch size 2, learning rate `0.0001`, and one requested/completed epoch with patience 1. The saved run times include setup, training, and validation for one epoch:

| Architecture | Pretrained | Device | Epochs | Saved checkpoint | Saved evaluation |
|---|---|---|---:|---|---|
| Baseline CNN | No | CUDA | 1 | Present (`baseline_cnn/best_model.pt`) | Present |
| ResNet18 | Yes | CUDA | 1 | Present (`resnet18_run2/best_model.pt`) | Present |
| EfficientNet-B0 | Yes | CUDA | 1 | Present (`efficientnet_b0_run1/best_model.pt`) | Present |
| ViT-B/16 | Intended path supports pretrained | Not run | 0 | Absent | Absent |

The ResNet18 and EfficientNet-B0 pretrained weight files exist under `backend/.torch-cache/hub/checkpoints/`. The current PyTorch environment’s `torch.hub.get_dir()` points to the user-level `.cache/torch/hub`, not that project-local cache. Set `TORCH_HOME` to the project-local cache when launching future pretrained experiments. The local cache contains no ViT-B/16 pretrained weights; a pretrained ViT run therefore needs the weights staged or fetched before training. No dependency installation is required by this audit.

### Checkpoint compatibility

Using `backend/ml/inference.py::load_classifier` on CPU:

- `baseline_cnn/best_model.pt`: loaded successfully; ordered six-class mapping matched; forward output shape `(1, 6)`.
- `resnet18_run2/best_model.pt`: loaded successfully; ordered six-class mapping matched; forward output shape `(1, 6)`.
- `efficientnet_b0_run1/best_model.pt`: loaded successfully; ordered six-class mapping matched; forward output shape `(1, 6)`.
- ViT-B/16: no checkpoint exists. The architecture itself produced a `(1, 6)` output on a CPU forward pass, which does not verify checkpoint compatibility or GPU training feasibility.
- Segmentation: no segmentation checkpoint exists.

The inference loader checks architecture, input size, normalization, class list, mapping, and state-dict compatibility. Checkpoint loads were performed on CPU to avoid allocating GPU memory. No historical checkpoints or metrics were modified.

## GPU and resource assessment

The local environment reports:

- GPU: NVIDIA GeForce RTX 2050, 4,294,443,008 bytes (4 GiB) total VRAM.
- Driver: NVIDIA 577.05; `nvidia-smi` reports CUDA 12.9 support.
- Python environment: Python 3.14.1, PyTorch 2.10.0+cu126, CUDA available, one device.
- At the audit snapshot, PyTorch reported about 3.46 GB free VRAM and zero bytes allocated by the audit process. Available memory can vary with desktop use.
- The three historical CNN-family runs each completed on CUDA with batch size 2.

The training script does not enable automatic mixed precision or gradient accumulation and sets data-loader workers to zero. Its default batch size of 16 is not appropriate for this 4 GB GPU without a memory trial. Based on the existing completed runs, batch size 2 is the conservative choice for the three CNN-family models. ViT-B/16 has no training result here; even batch size 1 may run out of memory because the code uses full-precision training without accumulation. Treat ViT as conditional and do not assume it will fit.

Approximate elapsed times extrapolated from existing one-epoch records (not a benchmark or guarantee):

- Baseline CNN: 142 seconds per epoch, about 47 minutes for 20 epochs.
- ResNet18: 258 seconds per epoch, about 86 minutes for 20 epochs.
- EfficientNet-B0: 246 seconds per epoch, about 82 minutes for 20 epochs.

Early stopping may shorten runs. ViT duration and peak memory are unknown. The small MEL support and the 12 conflicting-label duplicate pairs are data limitations independent of GPU capacity.

## Output isolation and preservation

`backend/ml/train.py` checks the target output path before dataset processing. If the directory exists and is non-empty, it raises `FileExistsError` and instructs the caller to choose a new directory. Training then writes checkpoints, split manifests, configuration, and history under that target. `backend/.gitignore` ignores `backend/models/` and the Torch cache. The historical run folders and saved `comparison/model_comparison.json` are separate from the proposed `backend/models/experiments/` paths below.

This is a code-path and filesystem-layout verification, not a completed training write test. Use a unique output name for every run. Do not pass any existing run folder or `backend/models/comparison` as an output path. Evaluation and comparison commands below likewise direct outputs to new experiment subdirectories.

## Proposed configurations

These are preparation recommendations only; no experiment has been started.

| Architecture | Proposed configuration | Rationale / caveat |
|---|---|---|
| Baseline CNN | Batch 2; LR `1e-4`; 20 epochs maximum; patience 4; seed 42; no pretrained weights | Batch 2 is demonstrated on this GPU. A 20-epoch cap gives a longer run while preserving validation-based early stopping. |
| ResNet18 | Batch 2; LR `1e-4`; 20 epochs maximum; patience 4; seed 42; pretrained | Matches the existing one-epoch setup and local weights. Set `TORCH_HOME` so Torch finds the project-local cache. |
| EfficientNet-B0 | Batch 2; LR `1e-4`; 20 epochs maximum; patience 4; seed 42; pretrained | Matches the existing one-epoch setup and local weights. Set `TORCH_HOME` as above. |
| ViT-B/16 | Conditional: batch 1; LR `1e-5`; 5 epochs maximum; patience 2; seed 42; pretrained weights required | No checkpoint or pretrained weights are cached, and training memory has not been measured. Stage weights and confirm the model fits before committing to an experiment. `--no-pretrained` would avoid fetching weights but would create a from-scratch experiment that is not comparable to the pretrained CNN runs. |

The training script uses the shared deterministic 512×512 letterbox → 224×224 ImageNet-normalized pipeline, training-only flips and affine augmentation, class-weighted cross-entropy, AdamW, and highest validation macro-F1 checkpoint selection (validation loss breaks ties). It does not use the test split for checkpoint selection. For each new experiment, keep the output folder unique and use the matching generated `splits/test.csv` for evaluation.

## Commands for a later approved experiment

Run these from the repository root in PowerShell **only after approval to start training**. The commands are examples with unique dated destinations; confirm the destination does not already exist before using them.

```powershell
$env:TORCH_HOME = (Join-Path (Get-Location) 'backend\.torch-cache')
$python = '.\backend\.venv-ml\Scripts\python.exe'

& $python -m backend.ml.train --architecture baseline_cnn --seed 42 --epochs 20 --patience 4 --batch-size 2 --learning-rate 0.0001 --output backend/models/experiments/20261113_baseline_cnn_s42
& $python -m backend.ml.train --architecture resnet18 --seed 42 --epochs 20 --patience 4 --batch-size 2 --learning-rate 0.0001 --output backend/models/experiments/20261113_resnet18_s42
& $python -m backend.ml.train --architecture efficientnet_b0 --seed 42 --epochs 20 --patience 4 --batch-size 2 --learning-rate 0.0001 --output backend/models/experiments/20261113_efficientnet_b0_s42
```

The conditional ViT command, after its pretrained weights are available in the configured cache and batch-1 training feasibility is established, is:

```powershell
& $python -m backend.ml.train --architecture vit_b_16 --seed 42 --epochs 5 --patience 2 --batch-size 1 --learning-rate 0.00001 --output backend/models/experiments/20261113_vit_b_16_s42
```

For each completed run, evaluate its held-out split into a new subdirectory. Example for ResNet18:

```powershell
& $python -m backend.ml.evaluate --checkpoint backend/models/experiments/20261113_resnet18_s42/best_model.pt --test-manifest backend/models/experiments/20261113_resnet18_s42/splits/test.csv --output backend/models/experiments/20261113_resnet18_s42/evaluation
```

Only after all intended runs have their own evaluation reports, create a new comparison file rather than writing into the historical comparison directory:

```powershell
& $python -m backend.ml.compare_models --evaluations backend/models/experiments/20261113_baseline_cnn_s42/evaluation/evaluation.json backend/models/experiments/20261113_resnet18_s42/evaluation/evaluation.json backend/models/experiments/20261113_efficientnet_b0_s42/evaluation/evaluation.json --output backend/models/experiments/20261113_comparison
```

All classifiers must use the same recorded held-out test manifest for comparison. The commands above generate deterministic splits with seed 42 and the current default fractions, but comparison should still be gated on confirming matching test-manifest hashes in the evaluation outputs. Do not replace the historical `backend/models/comparison/model_comparison.json`.

## Blockers and decisions before training

1. **Conflicting labels on exact duplicates:** 12 byte-identical image pairs have different diagnostic labels. The rows are retained as-is. A documented treatment is needed before treating metrics as robust; no label edits or exclusions are authorized by this report.
2. **ViT pretrained weights:** no ViT weights or checkpoint are cached. A pretrained run needs the weights made available. Batch-1 GPU training is not verified and may exceed 4 GB VRAM.
3. **Pretrained cache environment:** ResNet18/EfficientNet weights are in `backend/.torch-cache`, while the current environment’s default Torch cache is elsewhere. Set `TORCH_HOME` as shown before using `pretrained=True` to use the existing local weights without a download attempt.
4. **Experiment comparison:** historical metrics are one epoch and the dataset is class-imbalanced. Report any fresh result with its configuration and exact manifest hash; do not characterize it as clinical validation.

No training has been started. Awaiting approval before starting any experiment.
