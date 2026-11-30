# DermAI model training and evaluation report

## Dataset and classifier

The classification dataset combines PAD-UFES-20 and DERM12345: 14,643 validated image records, 41 leaf labels, and a patient-group-aware split with 10,039 training, 1,769 validation, and 2,814 test records. The local audit recorded zero patient overlap between partitions. Dataset and split audit artifacts are under deliverables/dataset_audit/ and deliverables/model_training/.

Five 41-class checkpoints have training and held-out evaluation artifacts:

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Test balanced accuracy |
|---|---:|---:|---:|---:|
| ResNet50 | 0.2117 | 0.3269 | 0.2196 | 0.3067 |
| EfficientNet-B0 | 0.1835 | 0.3312 | 0.2067 | 0.2946 |
| DenseNet121 | 0.1926 | 0.3056 | 0.2229 | 0.3260 |
| MobileNetV2 | 0.0837 | 0.1141 | 0.0846 | 0.1813 |
| ConvNeXt Tiny | 0.1042 | 0.0984 | 0.1281 | 0.1837 |

ResNet50 is the available validation-selected candidate because it has the highest saved validation macro-F1 (0.2117). DenseNet121 has the highest held-out test macro-F1 (0.2229); that descriptive test result did not select the candidate. These runs share the data, split, software, and label vocabulary but use differing loss and sampling settings. They rank model configurations and do not isolate architecture effects. Test accuracy is well below 80%, and these scores are not clinical validation.

The evaluation code calculates accuracy, macro/weighted precision, recall/sensitivity, F1, balanced accuracy, one-vs-rest AUC, specificity, MCC, per-class metrics, and confusion matrices. The comparison script selects by validation macro-F1 and uses test scores only for reporting.

## Training controls

The classifier pipeline implements dataset loading and validation, patient-group-aware train/validation/test splitting, augmentation, class weighting or weighted sampling, checkpoint selection on validation macro-F1, early stopping, AdamW, cosine learning-rate scheduling, and configurable named experiments through the training dashboard and CLI. Dashboard comparisons rank only compatible dataset/split/class cohorts. A controlled architecture-only comparison still requires matched non-architecture settings and preferably multiple seeds.

## ISIC lesion segmentation baseline

A separate four-level U-Net was trained from scratch at 128-pixel input resolution with 720 training pairs, 180 validation pairs, AdamW, binary cross entropy plus soft Dice loss, flips/90-degree rotation, and a maximum of 14 epochs. Seed 42 selected epoch 13 by validation mean per-image Dice 0.8785. The official 379-image test set was not used for model selection. The archive has no patient identifiers, so the train/validation split is image-level; only the official test partition is separately held out.

Held-out ISIC 2016 test metrics at probability threshold 0.5:

| Metric | Mean per image | Median per image |
|---|---:|---:|
| Dice | 0.8840 | 0.9210 |
| IoU | 0.8090 | 0.8535 |
| Sensitivity | 0.9133 | 0.9695 |
| Specificity | 0.9594 | 0.9861 |
| Pixel accuracy | 0.9424 | 0.9658 |

Pooled-pixel Dice is 0.8974. Metrics, training history, split IDs, checkpoint, and twelve test overlays are saved under deliverables/model_training/segmentation/isic2016_unet/. All four official archives passed CRC checks and contained the expected 900 train and 379 test image/mask files. Provenance, CC0 license metadata, and citation are in deliverables/model_training/segmentation/ISIC2016_SOURCE.md.

This is a dermoscopy benchmark only. It is not validated for mobile phone photos, is not connected to the production API, and does not feed the image-level classifier. The dataset has no normal-skin diagnosis or occlusion labels.

## Image quality, report, and access control

The upload workflow implements blur, low-light, overexposure, underexposure, contrast, and resolution checks with Good, Acceptable, and Poor outcomes. Candidate lesion visibility, framing/background, and edge cutoff are untrained heuristics. Occlusion is a required user visual review because no labeled examples support an automatic detector. The current ROI proposal does not change classifier input.

PDF, JSON, and CSV analysis reports include case and image details, date, quality findings, prediction/confidence/top predictions, available risk category, explainability visualization, model version, and summary. They state that the output is AI-assisted and not a standalone diagnosis. Administrator and ML-engineer access to registry activation and model switching is implemented.

## Data-dependent open checkpoints

The classifier labels contain no Normal class, so normal/abnormal classification needs a labeled normal-skin dataset. Automatic occlusion detection needs representative labeled obstruction examples. ISIC 2016 supplies dermoscopy masks only; it does not close either gap or validate a mobile-photo lesion detector.
