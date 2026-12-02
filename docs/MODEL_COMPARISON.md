# DermAI — Multi-Architecture Model Comparison

All evaluations below were executed after training completed on the identical held-out PAD-UFES-20 splits (`val.csv` = `329` images, `test.csv` = `329` images) under standardized preprocessing (`EXIF transpose -> RGB -> Resize(224,224) -> ImageNet normalization`) and uniform CPU settings (`4` threads, `batch_size=16`, `5` warm-up batches).

**Scripts & Data:** [`training/compare_models.py`](../training/compare_models.py), [`training/evaluate_phase4.py`](../training/evaluate_phase4.py), [`training/evaluate_milestone3.py`](../training/evaluate_milestone3.py), [`model_comparison_summary.json`](../training/outputs/model_comparison/model_comparison_summary.json), [`phase4_detailed_evaluation.json`](../training/outputs/model_comparison/phase4_detailed_evaluation.json), [`milestone3_evaluation.json`](../training/outputs/model_comparison/milestone3_evaluation.json).

---

## 1. Overall Comparison Table

| Metric | EfficientNet-B0 Baseline *(Active Baseline)* | MobileNet-V3-Large (5-Epoch) | Swin-T Vision Transformer (Frozen) | Validation-Weighted Soft Ensemble | ResNet-50 |
|---|---:|---:|---:|---:|---:|
| **Status** | **Evaluated (Recommended)** | **Evaluated** | **Evaluated** | **Evaluated** | **Deferred** |
| **Epochs (Best / Max)** | `7 / 10` | `3 / 5` | `16 / 25` *(early stop 21)* | Ensemble `[0.3676, 0.3342, 0.2982]` | — |
| **Parameters** | `4,015,234` | `4,209,718` | `27,523,968` (`4,614` head) | `35,748,920` (combined) | `23,520,326` |
| **Checkpoint Size** | `15.60 MB` | `16.26 MB` | `105.28 MB` | `137.14 MB` (combined) | — |
| **Validation Accuracy** | **71.12%** | 67.78% | 58.66% | **71.43%** | — |
| **Validation Macro F1** | **0.6586** | 0.5989 | 0.5343 | 0.6403 | — |
| **Test Accuracy** | 72.04% | 69.91% | 61.09% | **72.34%** | — |
| **Balanced Accuracy** | 66.51% | 65.16% | 60.88% | **69.15%** | — |
| **Macro Precision** | 66.18% | 62.19% | 53.39% | **68.08%** | — |
| **Macro Recall** | 66.51% | 65.16% | 60.88% | **69.15%** | — |
| **Test Macro F1** | 0.6606 | 0.6193 | 0.5430 | **0.6844** | — |
| **Test Weighted F1** | 0.7197 | 0.6884 | 0.6272 | **0.7201** | — |
| **Matthews Correlation Coefficient (MCC)** | **0.6252** | 0.5924 | 0.5010 | 0.6250 | — |
| **Multiclass ROC-AUC (OvR Macro)** | 0.9034 | 0.9179 | 0.8731 | **0.9303** | — |
| **Multiclass ROC-AUC (OvR Weighted)** | 0.9077 | 0.9065 | 0.8742 | **0.9240** | — |
| **Batch-16 CPU Latency (ms/img)** | `297.96 ms` | **`196.37 ms`** | `425.05 ms` | `919.37 ms` | — |
| **Training Duration** | M1 baseline | `3,599.11 s` (`59.99 min`) | `1,043.52 s` (`17.39 min`) | Derived on `val.csv` | Deferred (CPU limits) |

> **Baseline Selection Justification:** Single-model production selection follows **validation macro F1** (`0.6586` vs `0.5989` MobileNet-V3 and `0.5343` Swin-T). **EfficientNet-B0 Baseline** remains the active single-model deployment backbone for lower latency (`297.96 ms/img` vs `919.37 ms/img` ensemble), while the **Validation-Weighted Soft Ensemble** (`EffNet-B0 + MV3 + Swin-T`) demonstrates higher held-out test macro F1 (**0.6844**) and OvR macro ROC-AUC (**0.9303**).

---

## 2. Class-Wise Performance (329 Held-Out Test Images)

### EfficientNet-B0 Baseline
| Class | Support | Precision | Recall / Sensitivity | Specificity | F1-Score | OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **ACK** | 104 | 0.7478 | 0.8269 | 0.8711 | **0.7854** | 0.9192 |
| **BCC** | 121 | 0.8155 | 0.6942 | 0.9087 | 0.7500 | 0.9074 |
| **MEL** | 7 | 0.6667 | 0.5714 | 0.9938 | 0.6154 | 0.9326 |
| **NEV** | 35 | 0.6905 | 0.8286 | 0.9558 | **0.7532** | 0.9515 |
| **SCC** | 28 | 0.3929 | 0.3929 | 0.9435 | **0.3929** | 0.7870 |
| **SEK** | 34 | 0.6571 | 0.6765 | 0.9593 | **0.6667** | 0.9230 |

### MobileNet-V3-Large (5-Epoch)
| Class | Support | Precision | Recall / Sensitivity | Specificity | F1-Score | OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **ACK** | 104 | 0.8235 | 0.6731 | 0.9333 | 0.7407 | 0.9147 |
| **BCC** | 121 | 0.7083 | 0.8430 | 0.7981 | **0.7698** | 0.8943 |
| **MEL** | 7 | 0.5455 | 0.8571 | 0.9845 | **0.6667** | 0.9987 |
| **NEV** | 35 | 0.5918 | 0.8286 | 0.9320 | 0.6905 | 0.9652 |
| **SCC** | 28 | 0.3125 | 0.1786 | 0.9635 | 0.2273 | 0.8094 |
| **SEK** | 34 | 0.7500 | 0.5294 | 0.9797 | 0.6207 | 0.9251 |

### Swin-T Vision Transformer (Frozen Backbone + Linear Head)
| Class | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **ACK** | 104 | 0.7732 | 0.7212 | 0.7463 |
| **BCC** | 121 | 0.7386 | 0.5372 | 0.6220 |
| **MEL** | 7 | 0.2500 | 0.7143 | 0.3704 |
| **NEV** | 35 | 0.5714 | 0.8000 | 0.6667 |
| **SCC** | 28 | 0.1915 | 0.3214 | 0.2400 |
| **SEK** | 34 | 0.6786 | 0.5588 | 0.6129 |

### Validation-Weighted Soft Ensemble (`EffNet-B0 + MV3 + Swin-T`)
| Class | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **ACK** | 104 | 0.7925 | 0.8077 | **0.8000** |
| **BCC** | 121 | 0.7607 | 0.7355 | 0.7479 |
| **MEL** | 7 | 0.8571 | 0.8571 | **0.8571** |
| **NEV** | 35 | 0.6744 | 0.8286 | 0.7436 |
| **SCC** | 28 | 0.2500 | 0.2143 | 0.2308 |
| **SEK** | 34 | 0.7500 | 0.7059 | **0.7273** |

---

## 3. Limitations & Interpretation Notes

1. **Unequal Epoch Budgets:** EfficientNet-B0 was trained for up to 10 epochs (best epoch 7) whereas MobileNet-V3-Large was constrained to 5 epochs on CPU (best epoch 3).
2. **Rare-Class Variance:** Only `7` MEL and `28` SCC images exist in `test.csv`; single-sample changes swing MEL recall by `14.3%`. `SCC` shows high visual confusion with `BCC` and `ACK` (`15/28` SCC misclassified into ACK/BCC under EfficientNet-B0).
3. **Speed vs. Accuracy Tradeoff:** MobileNet-V3-Large is **34.1% faster** in CPU batch inference (`196.37 ms/img` vs `297.96 ms/img`) and achieves higher OvR macro ROC-AUC (`0.9179` vs `0.9034`), making it a strong candidate for extended GPU fine-tuning in Milestone 3+.
