# Dataset source and limitations

This project uses **PAD-UFES-20 only**, stored locally at `data/PAD-UFES-20/`. The expected layout is `metadata.csv` and the extracted clinical images in `images/`. Keep the source archive's license and attribution requirements when working with the data; source images are not redistributed by this project.

- Dataset record: [Mendeley Data, PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1)
- Paper: [A smartphone app for the risk assessment of pigmented skin lesions based on clinical images and metadata](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/)
- Labels: ACK, BCC, MEL, NEV, SCC, and SEK. NEV is the dataset's broad nevus label; it does not specify a nevus subtype.

PAD-UFES-20 contains clinical smartphone images from one Brazilian center and has class imbalance, including relatively few melanoma examples. It has no lesion masks. Four six-class transfer-learning models have been trained from this dataset using patient-grouped splits. See [`pad_ufes20_training/REPORT.md`](pad_ufes20_training/REPORT.md) for held-out results and split details. These limits constrain generalization and do not support diagnosis or clinical use.
