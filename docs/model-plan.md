# DermAI — Deep Learning Model Architecture & Training Plan

**Model Architecture**: MobileNetV3-Small / EfficientNet-B0 (Transfer Learning)  
**Input Shape**: $(3, 224, 224)$ normalized tensor (ImageNet standard)  
**Output**: 7 logits mapped to Softmax probabilities across HAM10000 classes  
**Target Milestone**: Milestone 2 Training & Inference Verification  

---

## 1. Model Architecture Selection Rationale

For mobile and clinical screening environments, **MobileNetV3-Small** and **EfficientNet-B0** were chosen over monolithic backbones (e.g., ResNet-152, DenseNet-201):
1. **Inference Latency & Efficiency**: MobileNetV3 utilizes depthwise separable convolutions, hard-swish activation functions, and Squeeze-and-Excitation (SE) attention blocks, requiring only ~2.5 million parameters (~9 MB storage footprint).
2. **Mobile Deployment Readiness**: Lightweight architectures can be quantized to INT8 (ONNX/TFLite) for low-latency client-side or edge execution on mobile devices.
3. **Inductive Transfer Bias**: Pretrained ImageNet features capture essential low-level edge, texture, and boundary primitives, drastically speeding convergence on dermatological patterns.

---

## 2. Loss Function & Class Imbalance Mitigation

Due to the extreme class imbalance identified in our EDA (where benign nevi represent 66.95% of records while dermatofibroma represents only 1.15%), unweighted Cross-Entropy will fail.

### Balanced Class Weighting:
We apply inverse-frequency class weights:
$$w_c = \frac{N_{\text{total}}}{K \cdot N_c}$$
Where:
- $K = 7$ (classes)
- $N_{\text{total}} = 6,981$ (train images)

Computed Training Weights:
- `nv`: $0.213$
- `mel`: $1.290$ (Malignant Melanoma)
- `bkl`: $1.292$
- `bcc`: $2.763$ (Basal Cell Carcinoma)
- `akiec`: $4.492$ (Pre-cancerous)
- `vasc`: $10.074$
- `df`: $14.046$

---

## 3. Data Augmentation Strategy (Training Set Only)

To prevent overfitting on dermatoscopic artifacts (e.g., dermatoscope ring vignetting, skin hair shadows), augmentations are strictly restricted to the **training partition**:
- **Random Horizontal & Vertical Flips** ($p = 0.5$)
- **Random Affine Rotation** ($\pm 180^{\circ}$)
- **Color Jitter** (Brightness $\pm 0.1$, Contrast $\pm 0.1$, Saturation $\pm 0.1$)
- **No Augmentation on Validation/Test Sets**: Ensures honest, unperturbed generalization benchmarking.

---

## 4. Evaluation Protocol

Performance will be evaluated on the held-out test split ($N = 1,502$ images, $0\%$ patient overlap):
- **Primary Metric**: **Macro-averaged F1-Score** (treats all 7 disease categories with equal weight regardless of sample size).
- **Secondary Metric**: **Balanced Multi-Class Accuracy** and per-class Sensitivity (Recall) for malignant conditions (`mel` and `bcc`).
- **Confusion Matrix**: Visualizes misclassifications between benign keratoses (`bkl`) and melanomas (`mel`).

---

## 5. Current Implementation Status

- [x] Grouped lesion-stratified split manifests generated with zero patient leakage.
- [x] Input tensor preprocessing ($224 \times 224$ Lanczos resize and ImageNet normalization) verified.
- [x] Training pipeline configuration and loss weights implemented in `backend/app/ml/train.py`.
- [x] Multi-class metric calculation and confusion matrix verified in `backend/app/ml/evaluate.py`.
- [ ] PyTorch training execution scheduled for Milestone 2 upon PyTorch package installation.
