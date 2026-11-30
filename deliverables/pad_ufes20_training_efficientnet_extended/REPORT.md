# PAD-UFES-20 training report

The model started from ImageNet weights and fine-tuned the final backbone stage and classifier. Training used AdamW, inverse-square-root class sampling, 224 px inputs, batch size 16, seed 42, up to 8 epochs with patience 3 on CPU.

The run used the same patient-grouped 60/20/20 train/validation/test split (1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; test metrics below are held-out reporting results. Split assignments are in `split_assignments.csv`.

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | MEL test support |
|---|---:|---:|---:|---:|---:|---:|
| efficientnet_b0 | 8 | 0.5524 | 0.6130 | 0.4348 | 0.4515 | 10.0 |

PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, not external validation, and must not be interpreted as diagnostic performance.

## Comparison with the four-epoch baseline

| Metric | Baseline EfficientNet-B0 | Extended EfficientNet-B0 |
|---|---:|---:|
| Validation macro-F1 | 0.4168 | 0.5524 |
| Test accuracy | 0.6065 | 0.6130 |
| Test balanced accuracy | 0.3988 | 0.4348 |
| Test macro-F1 | 0.3999 | 0.4515 |

The extended checkpoint is saved as [`efficientnet_b0_extended.pt`](../../backend/models/efficientnet_b0_extended.pt); the original remains intact. The MEL test support is 10 images.

## Reproduce

Run from the `dermai` project directory:

```powershell
.\.ml-venv\Scripts\python.exe ml\train_pad_ufes20.py --models efficientnet_b0 --epochs 8 --patience 3 --batch-size 16 --model-dir deliverables\pad_ufes20_training_efficientnet_extended\checkpoints --out deliverables\pad_ufes20_training_efficientnet_extended --cache-dir deliverables\pad_ufes20_training\pretrained_cache
```
