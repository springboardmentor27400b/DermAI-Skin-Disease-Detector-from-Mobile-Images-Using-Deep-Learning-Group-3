# Swin-T and soft-voting ensemble

Swin-T is supported as a PAD-UFES-20 classifier and is included in the default
model comparison. The training script uses torchvision ImageNet weights unless
`--scratch` is supplied. The ensemble evaluator checks dataset fingerprints,
patient-separated split identity, class order, and input size; it uses validation
macro-F1 to select an equal-weight member subset and does not use test results for
selection.

From the `dermai` repository directory, train the default CNN plus Swin-T cohort
and then evaluate/update the deployable ensemble configuration:

```powershell
.\.ml-venv\Scripts\python.exe ml/training/train_pad_ufes20.py --epochs 8 --patience 3
.\.ml-venv\Scripts\python.exe ml/evaluate_pad_ufes20_ensemble.py --temperature-scale --require-members swin_t
```

To train just Swin-T against the same PAD-UFES-20 split:

```powershell
.\.ml-venv\Scripts\python.exe ml/training/train_pad_ufes20.py --models swin_t --epochs 8 --patience 3
.\.ml-venv\Scripts\python.exe ml/evaluate_pad_ufes20_ensemble.py --temperature-scale --require-members swin_t
```

The evaluator writes `backend/models/pad_ufes20_ensemble.ensemble.json`, which
the runtime loads as a soft-voting probability ensemble. The explicit
`--require-members swin_t` option ensures that a compatible Swin-T checkpoint
is part of the selected ensemble. The report records that constraint and shows
validation/test performance before the configuration is activated.

This repository currently contains no Swin-T checkpoint or cached Swin-T
ImageNet weights. Training with pretrained initialization therefore requires
the official torchvision weights to be available in the local weights cache.
`--scratch` avoids the download but trains a 27.5M-parameter model from random
initialization and should be treated as an experiment, not a substitute for the
pretrained run. PAD-UFES-20 results are internal research metrics, not clinical
validation.
