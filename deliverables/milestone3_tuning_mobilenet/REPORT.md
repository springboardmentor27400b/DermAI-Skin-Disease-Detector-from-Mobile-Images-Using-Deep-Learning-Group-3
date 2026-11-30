# PAD-UFES-20 training report

Models started from ImageNet weights and fine-tuned the final backbone stage and classifier. Training used AdamW, cross_entropy loss, inverse-square-root class sampling, 224 px inputs, batch size 16, seed 42, up to 4 epochs with patience 2 on CPU. Tunable learning rates: backbone=1e-05, head=0.0001; weight decay=0.0001; label smoothing=0.

All models used the same patient-grouped 60/20/20 train/validation/test split (1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; test metrics below are held-out reporting results. Split assignments are in `split_assignments.csv`.

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | MEL test support |
|---|---:|---:|---:|---:|---:|---:|
| mobilenet_v3_large | 4 | 0.5728 | 0.6348 | 0.4860 | 0.4996 | 10.0 |

PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, not external validation, and must not be interpreted as diagnostic performance.
