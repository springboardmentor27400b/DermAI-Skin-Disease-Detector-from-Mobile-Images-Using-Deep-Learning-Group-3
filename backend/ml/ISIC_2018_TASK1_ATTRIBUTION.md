# ISIC 2018 Task 1 segmentation data

The segmentation training pipeline uses only the paired Task 1 dermoscopic
images and binary lesion masks. It does not use Task 3 diagnosis labels.

- Official task description: <https://challenge.isic-archive.com/landing/2018/45/>
- Official data and license table: <https://challenge.isic-archive.com/data/>
- Training images: `ISIC2018_Task1-2_Training_Input.zip`
- Ground-truth masks: `ISIC2018_Task1_Training_GroundTruth.zip`
- Expected pair names: `ISIC_<7-digit-id>.jpg` and
  `ISIC_<7-digit-id>_segmentation.png`
- The task page defines masks as single-channel binary PNGs, with 0 for
  background and 255 for lesion, and states that ground truths were reviewed
  and curated by dermatologists experienced in dermoscopy.
- The official ISIC data table lists the 2018 Task 1 segmentation data under
  CC-0. The challenge organizers recommend citing Codella et al. (2018),
  “Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by
  the International Skin Imaging Collaboration (ISIC),” arXiv:1902.03368.

Keep the upstream `LICENSE.txt` and `ATTRIBUTION.txt` files with downloaded
archives. Do not commit the archives or extracted images/masks to Git. The
dataset is for research use; model results are experimental and are not a
clinical diagnosis or validated medical device.
