# PAD-UFES-20 four-model training report

All models started from ImageNet weights and fine-tuned the final backbone stage and classifier. Training used AdamW, inverse-square-root class sampling, 224 px inputs, batch size 16, seed 42, and a four-epoch cap on CPU.

All models used the same patient-grouped 60/20/20 train/validation/test split (1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; test metrics below are held-out reporting results. The split assignments are in [`split_assignments.csv`](split_assignments.csv). Each model folder also contains its training history, test predictions, per-class report, and confusion matrix.

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | MEL test support |
|---|---:|---:|---:|---:|---:|---:|
| mobilenet_v3_large | 4 | 0.5673 | 0.6370 | 0.4868 | 0.5003 | 10.0 |
| resnet50 | 4 | 0.5632 | 0.6304 | 0.5018 | 0.4997 | 10.0 |
| efficientnet_b0 | 4 | 0.4168 | 0.6065 | 0.3988 | 0.3999 | 10.0 |
| densenet121 | 4 | 0.4107 | 0.5761 | 0.3809 | 0.3735 | 10.0 |

PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, not external validation, and must not be interpreted as diagnostic performance.
