# PAD-UFES-20 training report

Model initialization and trainable stages are recorded per model in `summary.json`. Training used AdamW, cross_entropy loss, inverse-square-root class sampling, 112 px inputs, batch size 16, seed 42, up to 12 epochs with patience 4 on CPU. Tunable learning rates: backbone=0.0001, head=0.001; weight decay=0.0001; label smoothing=0.04.

All models used the same patient-grouped 60/20/20 train/validation/test split (1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; test metrics below are held-out reporting results. Split assignments are in `split_assignments.csv`.

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | MEL test support |
|---|---:|---:|---:|---:|---:|---:|
| vit_tiny | 12 | 0.2986 | 0.4783 | 0.3026 | 0.3007 | 10.0 |

PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, not external validation, and must not be interpreted as diagnostic performance.
