# ISIC 2016 dermoscopy segmentation dataset provenance

## Source and scope

This baseline uses the ISIC 2016 ISBI Challenge Part 1 dermoscopic images and expert binary lesion masks. The official ISIC challenge data page lists 900 labeled training images and 379 held-out test images with binary masks; the listed license is CC0 1.0: https://challenge.isic-archive.com/data/

The archive sources used are the official ISIC S3 challenge files:

- https://isic-archive.s3.amazonaws.com/challenges/2016/ISBI2016_ISIC_Part1_Training_Data.zip
- https://isic-archive.s3.amazonaws.com/challenges/2016/ISBI2016_ISIC_Part1_Training_GroundTruth.zip
- https://isic-archive.s3.amazonaws.com/challenges/2016/ISBI2016_ISIC_Part1_Test_Data.zip
- https://isic-archive.s3.amazonaws.com/challenges/2016/ISBI2016_ISIC_Part1_Test_GroundTruth.zip

All four downloaded ZIP archives passed Python ZipFile CRC verification. Each training archive contains 900 files; each test archive contains 379 files. The extraction folders are ignored by Git under data/:

- train/images and train/masks
- test/images and test/masks

The paired-file loader confirms 900 train image/mask pairs and 379 test image/mask pairs. The training split is deterministic with seed 42: 720 training pairs and 180 validation pairs. Validation selects the model by mean per-image Dice; the official 379-image test partition is reserved for final reporting. The archive has no patient identifiers, so train/validation separation is image-level rather than verified patient-level; the official test partition remains separate.

## Citation

Codella, N. C. F. et al. "Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI)." arXiv:1605.01397. The ISIC challenge dataset page is the source of the specific ISIC 2016 Part 1 archive and license metadata.

## Domain and limitations

The inputs are dermoscopic images. The resulting U-Net is a binary lesion-mask baseline and is not trained or validated on mobile phone photographs. It is separate from the 41-class mobile-photo classifier and is not connected to the production API. This dataset has no normal-skin classification labels or occlusion labels; it does not satisfy those independent data requirements.
