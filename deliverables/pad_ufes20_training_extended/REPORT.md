# PAD-UFES-20 training report

Both models started from ImageNet weights and fine-tuned the final backbone stage and classifier. Training used AdamW, inverse-square-root class sampling, 224 px inputs, batch size 16, seed 42, up to eight epochs with patience 3 on CPU.

All models used the same patient-grouped 60/20/20 train/validation/test split (1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; test metrics below are held-out reporting results. Split assignments are in `split_assignments.csv`.

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | MEL test support |
|---|---:|---:|---:|---:|---:|---:|
| resnet50 | 7 | 0.5863 | 0.6391 | 0.5123 | 0.5124 | 10.0 |
| mobilenet_v3_large | 4 | 0.5673 | 0.6370 | 0.4868 | 0.5003 | 10.0 |

PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, not external validation, and must not be interpreted as diagnostic performance.

## Comparison with the four-epoch baseline

The baseline and extended runs used the same patient-grouped split and seed. Selection used validation macro-F1; test results are reported after selection.

| Model | Baseline validation macro-F1 | Extended validation macro-F1 | Baseline test accuracy | Extended test accuracy | Baseline test macro-F1 | Extended test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | 0.5632 | 0.5863 | 0.6304 | 0.6391 | 0.4997 | 0.5124 |
| MobileNetV3-Large | 0.5673 | 0.5673 | 0.6370 | 0.6370 | 0.5003 | 0.5003 |

The extended ResNet50 candidate improved both validation and held-out metrics in this split. The MEL test support remains 10 images.

The candidate checkpoint is available at [`backend/models/resnet50_extended.pt`](../../backend/models/resnet50_extended.pt); the original checkpoints remain intact. Per-model histories and predictions are in this run directory.

## Reproduce

Run from the `dermai` project directory with the Python 3.12 ML environment:

```powershell
.\.ml-venv\Scripts\python.exe ml\train_pad_ufes20.py --models mobilenet_v3_large resnet50 --epochs 8 --patience 3 --batch-size 16 --model-dir deliverables\pad_ufes20_training_extended\checkpoints --out deliverables\pad_ufes20_training_extended --cache-dir deliverables\pad_ufes20_training\pretrained_cache
```
