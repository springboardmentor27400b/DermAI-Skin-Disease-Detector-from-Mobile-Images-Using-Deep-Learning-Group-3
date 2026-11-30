# DermAI model comparison

Best available candidate by shared validation macro-F1: **resnet50** (validation macro-F1 0.2117; held-out test macro-F1 0.2196).
The highest held-out test macro-F1 was densenet121 (0.2229); test scores are descriptive and did not select the candidate.
The saved runs share dataset, split, software, and class fingerprints, but some training settings differ. This ranks trained model configurations and does not isolate architecture effects.
Review per-class support and metrics; these results are not clinical validation or a diagnosis.

See comparison.csv, comparison.xlsx, comparison.png, and each run directory for reports, confusion matrices, ROC/PR plots, and learning curves.
