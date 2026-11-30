# DermAI training, model comparison, and segmentation

## Classification

The current experiment has five trained 41-class checkpoints: ResNet50, EfficientNet-B0, DenseNet121, MobileNetV2, and ConvNeXt Tiny. Each run folder under deliverables/model_training/runs contains its checkpoint and evaluation artifacts.

Run the comparison with:

    .ml-venv\Scripts\python.exe ml\compare_four.py

The legacy script name is retained; it now compares all five models. It selects by validation macro-F1 and reports test metrics descriptively. ResNet50 is the current validation-selected candidate (0.2117 validation macro-F1). DenseNet121 has the highest held-out test macro-F1 (0.2229); test data did not select the candidate. Some runs use different loss/sampler settings, so this compares trained configurations rather than isolating architecture effects. Accuracy ranges from 9.8% to 33.1%; current results do not support an 80% accuracy claim or clinical use.

To train a new run:

    .ml-venv\Scripts\python.exe ml\train.py --data data\combined_datasets --arch resnet50 --epochs 3 --size 224 --out deliverables\model_training\runs\resnet50_repro
    .ml-venv\Scripts\python.exe ml\compare.py

The training pipeline includes dataset validation, patient-group-aware splitting, augmentation, weighted loss or class sampling, early stopping, checkpoint management, AdamW, and cosine learning-rate scheduling. The Streamlit dashboard supports named experiments with tunable settings and groups comparison candidates by compatible data/split/classes.

## Dermoscopy segmentation baseline

A binary U-Net was trained on official ISIC 2016 dermoscopy masks. The official challenge test set was held out until checkpoint selection. The saved test result is in deliverables/model_training/segmentation/isic2016_unet/test_metrics.json; provenance and archive checks are in deliverables/model_training/segmentation/ISIC2016_SOURCE.md.

Training and evaluation command:

    .ml-venv\Scripts\python.exe ml\train_segmentation.py --data-root data\segmentation\isic2016 --out deliverables\model_training\segmentation\isic2016_unet --size 128 --epochs 14 --batch-size 16

The training command evaluates the official test partition after validation-based checkpoint selection. If training used --defer-test while the test archives were unavailable, run this evaluator afterward:

    .ml-venv\Scripts\python.exe ml\evaluate_segmentation.py --data-root data\segmentation\isic2016 --checkpoint deliverables\model_training\segmentation\isic2016_unet\best.pt --out deliverables\model_training\segmentation\isic2016_unet

Run single-image inference and create a mask/overlay with:

    .ml-venv\Scripts\python.exe ml\predict_segmentation.py path\to\dermoscopy.jpg --checkpoint deliverables\model_training\segmentation\isic2016_unet\best.pt --mask work\mask.png --overlay work\overlay.png

The test set has 379 image/mask pairs. Mean per-image Dice is 0.8840 and mean IoU is 0.8090. This result is dermoscopy-only, not validated for mobile-phone photos, and is not wired into the production API or the image classifier.

## Safety and scope

The classifier uses image-level disease labels and has no Normal class. Normal/abnormal classification needs labeled normal-skin examples. The quality flow requires user visual review for occlusion because there are no labeled examples for a trained occlusion detector. Mobile lesion localization still needs representative expert masks and validation. All predictions are AI-assisted screening information, not a standalone medical diagnosis.
