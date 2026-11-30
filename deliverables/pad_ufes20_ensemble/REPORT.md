# PAD-UFES-20 classification evaluation

The soft-voting ensemble averages probabilities from validation-best checkpoints, one per architecture. Validation macro-F1 selects an equal-weight subset; the held-out test split is reserved for final reporting.

| Model | Validation accuracy | Validation macro-F1 | Validation ROC-AUC | Test accuracy | Test balanced accuracy | Test macro-F1 | Test ROC-AUC | Test MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation_selected_ensemble | 0.6913 | 0.5997 | 0.8927 | 0.6674 | 0.5176 | 0.5294 | 0.8788 | 0.5370 |
| resnet50_extended | 0.6674 | 0.5863 | 0.8833 | 0.6391 | 0.5123 | 0.5124 | 0.8584 | 0.5052 |
| soft_voting_all_members | 0.6848 | 0.5802 | 0.8858 | 0.6587 | 0.4547 | 0.4554 | 0.8742 | 0.5223 |
| mobilenet_v3_large | 0.6478 | 0.5673 | 0.8718 | 0.6370 | 0.4868 | 0.5003 | 0.8504 | 0.4942 |
| efficientnet_b0_extended | 0.6413 | 0.5524 | 0.8555 | 0.6130 | 0.4348 | 0.4515 | 0.8480 | 0.4544 |
| densenet121 | 0.5587 | 0.4107 | 0.8100 | 0.5761 | 0.3809 | 0.3735 | 0.8143 | 0.4185 |

Selected ensemble members (equal weights): efficientnet_b0_extended, mobilenet_v3_large, resnet50_extended.
Validation metrics and class-wise results: `deliverables\pad_ufes20_ensemble\validation\metrics.json`.
Held-out test metrics and class-wise results: `deliverables\pad_ufes20_ensemble\test\metrics.json`.

PAD-UFES-20 has only 10 MEL examples in this test split. Metrics for rare classes are unstable. This internal benchmark is not external validation and must not be interpreted as clinical performance.
