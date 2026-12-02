# DermAI — Model Training & Experiment Documentation

## 1. Dataset & Patient-Level Splits (PAD-UFES-20)

- **Source:** PAD-UFES-20 (Mendeley Data `zr7vgbcyr2-1`, DOI `10.17632/zr7vgbcyr2.1`, CC BY 4.0) — `2,298` smartphone lesion images from `1,373` patients across `6` classes (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`).
- **Patient-Disjoint Splits (Verified Zero Leakage via [`check_patient_overlap.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/check_patient_overlap.py)):**
  - **Train:** `1,640` images (`978` unique patients)
  - **Validation:** `329` images (`198` unique patients)
  - **Test (Held-Out):** `329` images (`197` unique patients)
  - Overlap across Train/Val, Train/Test, and Val/Test: `0` patients, `0` images.

---

## 2. Trained Architectures & Configurations

### A. EfficientNet-B0 Baseline ([`training/train.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train.py)) — Active Production Model
- **Pretraining:** `EfficientNet_B0_Weights.DEFAULT` (ImageNet transfer learning)
- **Classifier Head:** `nn.Linear(1280, 6)` (`4,015,234` total parameters)
- **Loss & Imbalance Handling:** Inverse-frequency weighted `CrossEntropyLoss`
- **Optimizer & Hyperparameters:** `Adam(lr=1e-4)`, `batch_size=16`, `epochs=10`, `seed=42`
- **Augmentation:** `Resize(224,224)`, `RandomHorizontalFlip`, `RandomRotation(10)`
- **Checkpoint:** [`training/outputs/efficientnet_b0_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/efficientnet_b0_best.pth) (`16,359,301` bytes, SHA-256 `9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe`), selected at **Epoch 7** (`val_macro_f1 = 0.658643`).

### B. EfficientNet-B0 Tuning Experiments (Prior Milestone 2 Exploration)
- `Experiment 1` ([`train_experiment1.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_experiment1.py)): AdamW, `label_smoothing=0.05`, `ReduceLROnPlateau`, `RandomResizedCrop` (`val_macro_f1=0.6019`, test `macro_f1=0.6026`).
- `Experiment 2` & `Experiment 3`: Staged/partial backbone fine-tuning (`val_macro_f1` `0.5212` and `0.4305`, respectively). Retained for record-keeping; did not surpass Baseline.

### C. MobileNet-V3-Large Clean 5-Epoch Experiment ([`training/train_mobilenet_v3.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_mobilenet_v3.py))
- **Pretraining:** `MobileNet_V3_Large_Weights.DEFAULT` (ImageNet transfer learning)
- **Classifier Head:** Final layer `classifier[-1]` replaced with `nn.Linear(1280, 6)` (`4,209,718` total parameters)
- **Loss & Imbalance Handling:** Inverse-frequency class weights + `label_smoothing=0.05`
- **Optimizer & Scheduler:** `AdamW(lr=1e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)`
- **Budget & Resumability:** `MAX_EPOCHS=5`, `EARLY_STOPPING_PATIENCE=3`, `batch_size=16`, `torch_threads=4`, line-buffered persistent log, and per-epoch resumable state checkpoint (`--resume`)
- **Augmentation:** `Resize(256,256)`, `RandomResizedCrop(224, scale=(0.85,1.0))`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.2)`, `RandomRotation(15)`, mild `ColorJitter`
- **Training Duration:** `3,599.11 s` (`59.99 min`) on CPU
- **Best Checkpoint:** [`training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth) (`17,045,933` bytes, SHA-256 `ed9cf9ca06d7e61816026a9839ea980c3a6d00b5eeee8f4ed10cdc0c1b310473`), selected at **Epoch 3** (`val_macro_f1 = 0.598861`, `val_accuracy = 67.78%`).

| Epoch | Train Loss | Train Acc | Train Macro F1 | Val Loss | Val Acc | Val Macro F1 | Val Weighted F1 | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.6952 | 40.18% | 0.3381 | 1.4052 | 63.83% | 0.5207 | 0.6155 | 795.56 |
| 2 | 1.2755 | 58.96% | 0.5424 | 1.3729 | 61.40% | 0.5692 | 0.6406 | 676.87 |
| **3 (Best)** | **1.1091** | **65.67%** | **0.6357** | **1.2739** | **67.78%** | **0.5989** | **0.6788** | **816.54** |
| 4 | 1.0420 | 70.00% | 0.6637 | 1.3649 | 69.30% | 0.5840 | 0.6997 | 602.65 |
| 5 | 0.9684 | 74.76% | 0.7382 | 1.3822 | 63.53% | 0.5589 | 0.6520 | 671.86 |

### D. ResNet-50 — Deferred
- Script preserved at [`training/train_resnet50.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_resnet50.py) (`23,520,326` parameters). Deferred due to 4-vCPU local compute constraints (~4–5+ hours estimated for 10 epochs). Zero metrics fabricated.
