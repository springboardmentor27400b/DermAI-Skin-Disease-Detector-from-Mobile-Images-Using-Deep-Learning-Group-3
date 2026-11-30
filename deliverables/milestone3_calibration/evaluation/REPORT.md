# PAD-UFES-20 classification evaluation

The soft-voting ensemble averages probabilities from validation-best checkpoints, one per architecture. Validation macro-F1 selects an equal-weight subset; the held-out test split is reserved for final reporting.

| Model | Validation accuracy | Validation macro-F1 | Validation ROC-AUC | Test accuracy | Test balanced accuracy | Test macro-F1 | Test ROC-AUC | Test MCC | Test NLL | Test Brier | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation_selected_ensemble | 0.6913 | 0.5997 | 0.8922 | 0.6674 | 0.5176 | 0.5294 | 0.8796 | 0.5370 | 0.9064 | 0.4626 | 0.0507 |
| soft_voting_all_members | 0.6913 | 0.5997 | 0.8927 | 0.6674 | 0.5176 | 0.5294 | 0.8788 | 0.5370 | 0.9233 | 0.4704 | 0.0915 |
| resnet50_extended | 0.6674 | 0.5863 | 0.8833 | 0.6391 | 0.5123 | 0.5124 | 0.8584 | 0.5052 | 0.9818 | 0.4887 | 0.0722 |
| mobilenet_v3_large | 0.6478 | 0.5673 | 0.8718 | 0.6370 | 0.4868 | 0.5003 | 0.8504 | 0.4942 | 0.9995 | 0.5023 | 0.0468 |
| efficientnet_b0_extended | 0.6413 | 0.5524 | 0.8556 | 0.6130 | 0.4348 | 0.4515 | 0.8480 | 0.4544 | 1.0538 | 0.5389 | 0.0776 |

Selected ensemble members (equal weights): efficientnet_b0_extended, mobilenet_v3_large, resnet50_extended.
Validation ensemble NLL: 0.8983 → 0.8724; ECE: 0.1179 → 0.0625.
Ensemble validation metrics: `C:\Users\laxmi\OneDrive\Music\ドキュメント\Desktop\dermai\dermai-project\dermai\deliverables\milestone3_calibration\evaluation\validation\metrics.json`.
Held-out test metrics: `C:\Users\laxmi\OneDrive\Music\ドキュメント\Desktop\dermai\dermai-project\dermai\deliverables\milestone3_calibration\evaluation\test\metrics.json`.

PAD-UFES-20 has only 10 MEL examples in this test split. Metrics for rare classes are unstable. This internal benchmark is not external validation and must not be interpreted as clinical performance.
