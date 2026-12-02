# DermAI — Milestone 3 Technical Completion Report

> **Medical Safety Disclaimer:** DermAI is a research, screening, and clinical decision-support **prototype**. It is **not** a medical diagnostic system.

---

## 1. Scope & Strategy

Milestone 3 expands DermAI across three model families on the patient-disjoint PAD-UFES-20 dataset (`1,640` train / `329` val / `329` test; `6` classes: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`):
1. **Convolutional Networks:** Existing `EfficientNet-B0` Baseline (with hyperparameter optimization comparison across `baseline`, `experiment1`, `experiment2`, `experiment3`), `MobileNet-V3-Large`, and `ResNet-50` (**Deferred** due to CPU constraints).
2. **Vision Transformer:** Genuine `torchvision.models.swin_t` (`27,523,968` total parameters, `4,614` trainable linear head parameters, ImageNet-1K pretrained frozen backbone + class-weighted `Linear(768, 6)` head).
3. **Ensemble Modeling:** Validation-weighted soft voting (`EffNet-B0` `0.3676` + `MV3` `0.3342` + `Swin-T` `0.2982`, computed strictly from validation macro-F1 on `val.csv`).

---

## 2. Swin-T Vision Transformer & Ensemble Results

- **Script:** `training/train_swin_transformer.py` (1,043.52 s total on 4 CPU threads: 1,037.3s feature extraction + 21 linear head epochs with early stopping patience 5; best epoch 16).
- **Evaluation Script:** `training/evaluate_milestone3.py` -> outputs saved to `training/outputs/model_comparison/milestone3_evaluation.json`, `model_comparison_summary.json`, confusion matrices, and OvR ROC curves.
- **Swin-T Test Performance (329 images):** Accuracy `61.09%`, Balanced Acc `60.88%`, Macro F1 `0.5430`, Weighted F1 `0.6272`, OvR Macro AUC `0.8731`, CPU latency `425.05 ms/img`.
- **Soft-Voting Ensemble Test Performance (329 images):** Accuracy **`72.34%`**, Balanced Acc **`69.15%`**, Macro Precision **`68.08%`**, Macro Recall **`69.15%`**, Macro F1 **`0.6844`** (`+0.0238` over active single baseline), Weighted F1 **`0.7201`**, OvR Macro AUC **`0.9303`**.

---

## 3. Production Inference, Explainability & Registry Upgrades

- **`backend/app/ai_model.py`:** Preserves `training/outputs/efficientnet_b0_best.pth` as the active single-model baseline (`MODEL_VERSION = "1.0.0-efficientnet_b0_best"`), adds `top_predictions` (top-3 sorted classes), per-call `inference_ms`, and `get_inference_telemetry()`.
- **`backend/app/gradcam.py`:** Adds `top_predictions`, `model_version`, and explicit `target_layer: "features[-1]"` to Grad-CAM responses.
- **`backend/app/main.py` & `MLEngineerDashboard.jsx`:** Exposes `swin_t` and `ensemble` in `/ml/experiments` and `/ml/artifacts/{name}` (`swin_t_confusion_matrix`, `swin_t_roc_curves`, `swin_t_training_curves`, `ensemble_confusion_matrix`, `ensemble_roc_curves`).

---

## 4. Known Limitations

1. Swin-T used a **frozen ImageNet backbone + linear head** due to CPU training constraints; end-to-end transformer fine-tuning would require GPU compute.
2. Soft-voting ensemble improves held-out test Macro F1 (`0.6844`) and AUC (`0.9303`) at the cost of `3x` combined CPU latency (`919.37 ms/img`), so `EfficientNet-B0` remains the real-time API model.
3. `ResNet-50` remains **Deferred** (`training/train_resnet50.py` preserved).
