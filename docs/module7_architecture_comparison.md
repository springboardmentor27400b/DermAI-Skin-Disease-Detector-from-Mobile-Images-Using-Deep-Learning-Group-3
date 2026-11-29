# Module 7: Advanced Deep Learning Intelligence Engine
## Architectural Investigation, Loss Optimization, Attention Mechanisms & Model Comparison

**Authoritative Specification:** Infosys Springboard DermAI Project — Module 7  
**Project:** DermAI – Skin Disease Detector from Mobile Images Using Deep Learning  
**Dataset:** PAD-UFES-20 (Dermatological Smartphone Images; 6 Diagnostic Classes; $N=2,298$)  
**Status:** Completed (Research Prototype Phase); Subject to Supervisor Acceptance  

---

## 1. Overview & Purpose

Module 7 investigates deep learning architectures, loss re-weighting strategies, and attention mechanisms for multi-class dermatological lesion classification across six diagnostic categories:
- **ACK** (Actinic Keratosis) — Pre-cancerous lesion
- **BCC** (Basal Cell Carcinoma) — Common malignant skin cancer
- **MEL** (Melanoma) — Highly aggressive skin malignancy
- **NEV** (Melanocytic Nevus) — Benign pigmented mole
- **SCC** (Squamous Cell Carcinoma) — Invasive malignant skin cancer
- **SEK** (Seborrheic Keratosis) — Benign keratosis

### 1.1 Scope of the Completed Experimental Comparison
While the centralized factory provides architectural definitions for multiple neural network families, **the completed quantitative experimental comparison is conducted specifically across three ResNet-18 variants**:
1. **Standard ResNet-18 Baseline** (`best_model.pth`): Transfer learning with standard Cross-Entropy loss.
2. **Class-Weighted ResNet-18** (`resnet18_weighted.pth` / `resnet18_expA_baseline.pth`): Transfer learning with inverse-frequency class-weighted loss.
3. **ResNet-18 with CBAM Attention** (`resnet18_cbam.pth`): Transfer learning augmented with Convolutional Block Attention Modules (channel and spatial attention).

**Academic Supervisor Approval & Scope Restrictions**:
- The academic supervisor approved proceeding with the existing ResNet-18 model experiments subject to their performance being adequate.
- The empirical architecture comparison is strictly restricted to the ResNet-18 family.
- Other CNN architectures (ResNet-50, MobileNetV2, EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny) and Vision Transformers (Swin-T, ViT-B/16, DeiT) were defined in `model_factory.py` but **were not trained, fine-tuned, or benchmarked**.
- It is explicitly acknowledged that cross-architecture empirical requirements were not fully completed.

---

## 2. Model Architecture Categorization & Factory Registry

All model instantiation across DermAI is routed through `backend/model_factory.py`. To reflect actual implementation status accurately, architectures are separated into three distinct tiers:

### 2.1 Tier 1: Trained and Evaluated Models (Empirical Comparison)

These models possess verified local checkpoints, training histories, and audited quantitative metrics:

| Architecture ID | Model Name | Checkpoint File Path | Checkpoint SHA-256 | Parameters | Evaluated Splits | Status |
|---|---|---|---|:---:|---|---|
| `resnet18` | Standard ResNet-18 Baseline | `backend/models/best_model.pth` | `650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb` | 11.2M | Historical Test ($N=367$) | **Trained & Deployed (Champion)** |
| `resnet18` | Weighted ResNet-18 (Exp A) | `backend/models/resnet18_weighted.pth`<br>*(Exp A: `phase7_2c/resnet18_expA_baseline.pth`)* | `f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d`<br>*(Exp A: `005cb53d1dbd623d0832a2371351add9eb1be92a56e02daab6d58fc9f46fdcbc`)* | 11.2M | Validation ($N=327$);<br>Historical Test ($N=367$) | **Trained (Rollback Candidate / Exp A)** |
| `resnet18_cbam` | ResNet-18 + CBAM Attention | `backend/experiments/phase7_8/resnet18_cbam.pth` | `ea3071a38a959f49bcaa3618236ac3507232af45840802b6f5782db5685f4f3e` | 11.2M | Validation ($N=327$) | **Trained (Research Candidate)** |

### 2.2 Tier 2: Factory-Implemented Models (Not Trained / Not Evaluated)

These architectures are structurally implemented in `backend/model_factory.py` (with customized classification heads, layer freezing policies, and parameter group separation), but **have not undergone training, fine-tuning, or evaluation** in the current environment:

| Architecture ID | Model Name | Backbone Architecture | Feature Channels | Parameters | Grad-CAM Hook Layer | Training / Evaluation Status |
|---|---|---|:---:|:---:|---|---|
| `resnet50` | ResNet-50 | CNN (Bottleneck Residual) | 2048 | 25.6M | `model.layer4` | **Factory Supported (Not Trained / Not Evaluated)** |
| `mobilenet_v2` | MobileNetV2 | CNN (Inverted Residual) | 1280 | 3.5M | `model.features[-1]` | **Factory Supported (Not Trained / Not Evaluated)** |
| `efficientnet_b0` | EfficientNet-B0 | CNN (Compound MBConv) | 1280 | 5.3M | `model.features[-1]` | **Factory Supported (Not Trained / Not Evaluated)** |
| `densenet121` | DenseNet-121 | CNN (Dense Block) | 1024 | 8.0M | `model.features.norm5` | **Factory Supported (Not Trained / Not Evaluated)** |
| `convnext_tiny` | ConvNeXt-Tiny | Modernized Pure CNN | 768 | 28.6M | `model.features[7]` | **Factory Supported (Not Trained / Not Evaluated)** |
| `resnet18_multiscale`| ResNet-18 Multi-Scale | Multi-Scale CNN | 512 | 11.7M | `model.layer4` | **Research Prototype (Not Benchmarked)** |
| `fusion_resnet_mobilenet`| ResNet-18 + MobileNetV2 | Dual-Branch CNN Fusion | 512 | 13.4M | `model.branch_resnet.layer4` | **Research Prototype (Not Benchmarked)** |

### 2.3 Tier 3: Partially Implemented or Unsupported Models

| Architecture ID | Model Name | Type | Grad-CAM Status | Limitation Rationale |
|---|---|---|---|---|
| `swin_t` | Swin-T | Hierarchical Vision Transformer (28.3M params) | **UNSUPPORTED** (Raises `NotImplementedError`) | Structural wiring present in factory; visual attribution requires transformer-specific rollout rather than convolutional Grad-CAM; not trained or evaluated. |
| `vit_b_16` | ViT-B/16 | Standard Vision Transformer (86.6M params) | **UNSUPPORTED** (Raises `NotImplementedError`) | Operates with mock weights (`weights=None`) to avoid automatic 330 MB download; Grad-CAM unsupported due to 1D patch tokens; not trained or evaluated. |
| `deit` | DeiT | Data-efficient Image Transformer | **NOT IMPLEMENTED** (Raises `ValueError`) | Omitted by policy: requires third-party `timm` package (PyTorch Image Models), which is excluded to prevent unverified runtime dependencies. |

---

## 3. Explainability Scope: Grad-CAM Applicability

Grad-CAM (Gradient-weighted Class Activation Mapping) requires 2D spatial convolutional feature maps $(B, C, H, W)$ to calculate gradient-weighted activation heatmaps:
- **Supported & Verified**: Grad-CAM operates natively on the CNN architectures via their final convolutional stages (`layer4` for ResNet variants, `features[-1]` for MobileNetV2/EfficientNet-B0, `norm5` for DenseNet-121, `features[7]` for ConvNeXt-Tiny).
- **Explicitly Not Supported for Transformers**: `get_target_gradcam_layer()` in `backend/model_factory.py` explicitly raises `NotImplementedError` for `swin_t` and `vit_b_16`. Vision Transformers utilize 1D patch tokens or shifted window self-attention layouts $(B, H, W, C)$ rather than standard 2D feature maps, requiring specialized attention-rollout algorithms that are not implemented.

---

## 4. Transparent Rationale for Missing Cross-Architecture Evaluations

The official Module 7 curriculum proposed evaluating candidate architectures across different model families (e.g., ResNet-50, MobileNetV2, EfficientNet-B0, Swin Transformer, and DeiT/ViT). The completed experimental evaluation is focused on ResNet-18 variants due to four objective technical boundaries:

1. **Pretrained Weight Availability in Offline Environment (Phase 7.3B Audit)**:
   - The workstation cache directory (`C:\Users\boyid\.cache\torch\hub\checkpoints\`) contains only one pretrained checkpoint: `resnet18-f37072fd.pth`.
   - Pretrained weights for ResNet-50, MobileNetV2, EfficientNet-B0, Swin-T, and ViT-B/16 are absent locally.
   - Under DermAI offline safety guardrails (Phase 7.3B.1), automatic HTTP downloads are strictly blocked to prevent unvetted network access.
2. **Hardware & Host RAM Safety Constraints**:
   - The workstation operates strictly on **CPU** (`torch.cuda.is_available() == False`) with **3.79 GB available RAM**, leaving a narrow **1.79 GB safety buffer** above the mandatory `2.0 GB` emergency RAM abort threshold (`min_safe_ram_gb = 2.0`).
   - Backpropagation and optimizer states for large models (ResNet-50: 25.6M params; ViT-B/16: 86.6M params) require 2.5–4.5+ GB RAM, which would trip the memory guard or cause severe CPU thrashing.
3. **Dataset Sample Size vs. Training from Scratch**:
   - The training set contains only $N = 1,604$ images.
   - While the model factory supports initializing architectures with `pretrained=False`, training deep CNNs or Vision Transformers from random initialization on 1,604 samples leads to catastrophic overfitting and optimization failure. Random initialization cannot substitute for ImageNet transfer learning.
4. **Third-Party Dependency Policy**:
   - DeiT requires the external library `timm`, which was excluded by design to maintain a minimal, dependency-isolated codebase.

---

## 5. The Class-Imbalance Problem & Loss Re-Weighting

### 5.1 Dataset Distribution Analysis
The PAD-UFES-20 dataset comprises $N = 2,298$ smartphone clinical images. The diagnostic class distribution exhibits marked real-world epidemiological skew:

| Diagnostic Class | Full Dataset ($N=2298$) | Training Split ($N=1604$) | Validation Split ($N=327$) | Test Split ($N=367$) | Clinical Nature |
|---|---|---|---|---|---|
| **ACK** (Actinic Keratosis) | 730 (31.77%) | 519 (32.36%) | 104 (31.80%) | 107 (29.16%) | Pre-malignant |
| **BCC** (Basal Cell Carcinoma) | 845 (36.77%) | 586 (36.53%) | 124 (37.92%) | 135 (36.78%) | Malignant (Common) |
| **NEV** (Melanocytic Nevus) | 244 (10.62%) | 164 (10.22%) | 33 (10.09%) | 47 (12.81%) | Benign mole |
| **SEK** (Seborrheic Keratosis) | 257 (11.18%) | 185 (11.53%) | 33 (10.09%) | 39 (10.63%) | Benign keratosis |
| **SCC** (Squamous Cell Carcinoma) | 192 (8.36%) | 135 (8.42%) | 26 (7.95%) | 31 (8.45%) | Malignant (Invasive) |
| **MEL** (Melanoma) | **52 (2.26%)** | **37 (2.31%)** | **7 (2.14%)** | **8 (2.18%)** | **Malignant (Aggressive)** |

Dominant classes (**BCC** and **ACK**) account for **68.5%** of all samples, while **Melanoma (MEL)** represents only **2.26%** (an imbalance ratio of **16.25 : 1** relative to BCC).

### 5.2 Failure Mode of Standard Unweighted Cross-Entropy
When optimizing standard Cross-Entropy loss:
$$\mathcal{L}_{CE} = -\sum_{c=1}^K y_c \log(\hat{y}_c)$$
The optimizer minimizes average empirical loss across training batches. Because ACK and BCC dominate gradient updates, the network achieves ~60–65% overall accuracy by predicting only majority classes, completely missing minority classes.

**Empirical Evidence from DermAI Baseline Evaluation (`evaluation_report.txt`)**:
- Overall Accuracy: **61.85%**
- Melanoma (MEL) Recall: **0.00%** ($0 / 8$ test cases detected)
- Squamous Cell Carcinoma (SCC) Recall: **0.00%** ($0 / 31$ test cases detected)
- Macro F1-Score: **42.87%**

In an investigational screening context, this represents severe minority-class failure: the model achieves acceptable overall accuracy while remaining completely insensitive to rare malignant conditions.

### 5.3 Class-Weighting Formulation
To counteract class dominance, balanced inverse-frequency class weights were computed strictly from the training partition ($N = 1,604$):
$$w_c = \frac{N_{\text{total}}}{K \cdot N_c}$$
Where $N_{\text{total}} = 1,604$, $K = 6$, and $N_c$ is the training sample count for class $c$:
- $w_{\text{ACK}} = 0.5151$
- $w_{\text{BCC}} = 0.4562$
- $w_{\text{MEL}} = \mathbf{7.2252}$ ($\approx 15.8\times$ higher penalty than BCC)
- $w_{\text{NEV}} = 1.6301$
- $w_{\text{SCC}} = 1.9802$
- $w_{\text{SEK}} = 1.6401$

Under Weighted Cross-Entropy Loss:
$$\mathcal{L}_{WCE} = -\sum_{c=1}^K w_c y_c \log(\hat{y}_c)$$
Misclassifications on Melanoma generate a gradient penalty $15.8\times$ larger than errors on BCC, discouraging the optimizer from converging to majority-class shortcuts.

---

## 6. Architectural Innovation: CBAM Attention

The **Convolutional Block Attention Module (CBAM)** was integrated into the ResNet-18 backbone (`backend/attention.py`, Phase 7.5A/7.8) to evaluate whether dual attention improves feature representation for dermatological lesions.

```mermaid
flowchart LR
    Input["Feature Map F\n(C × H × W)"] --> CAM["Channel Attention\nModule (Mc)"]
    CAM --> FPrime["F' = Mc(F) ⊗ F\n(Feature Relevance)"]
    FPrime --> SAM["Spatial Attention\nModule (Ms)"]
    SAM --> Output["F'' = Ms(F') ⊗ F'\n(Spatial Localization)"]
```

### 6.1 Channel Attention Module (CAM)
CAM pools spatial dimensions using Average Pooling and Max Pooling in parallel, passing both vectors through a shared multi-layer perceptron (MLP) with reduction ratio $r = 16$:
$$\mathbf{M}_c(\mathbf{F}) = \sigma\left(\mathbf{W}_1\left(\mathbf{W}_0(\mathbf{F}_{\text{avg}}^c)\right) + \mathbf{W}_1\left(\mathbf{W}_0(\mathbf{F}_{\text{max}}^c)\right)\right)$$
- **Role in Mobile Dermatology**: Selectively scales feature channels corresponding to pigment patterns and erythema while attenuating channels sensitive to uniform lighting and background skin tone.

### 6.2 Spatial Attention Module (SAM)
SAM applies average and max pooling across channels, concatenates the resulting 2D spatial maps, and applies a $7\times 7$ convolution:
$$\mathbf{M}_s(\mathbf{F}') = \sigma\left(f^{7\times 7}\left(\left[\text{AvgPool}(\mathbf{F}'); \text{MaxPool}(\mathbf{F}')\right]\right)\right)$$
- **Role in Mobile Dermatology**: Mobile images frequently contain non-lesional artifacts (healthy skin, hair, camera shadows, skin folds). SAM produces a spatial mask focusing representation on lesion borders and structural asymmetries.

### 6.3 Efficiency & Model Complexity
- **Parameter Overhead**: ResNet-18 + CBAM contains $11,212,456$ parameters, an addition of only $+22,944$ parameters ($+0.20\%$ overhead) over standard ResNet-18 ($11,189,512$ params).
- **Explainability**: CBAM preserves native Grad-CAM functionality on `model.layer4`.

---

## 7. Experimental Results & Performance Comparison

In accordance with strict scientific reporting, metrics are reported separately by evaluation split. Metrics from different dataset partitions are never merged.

### 7.1 Validation Split Head-to-Head Comparison ($N = 327$, Patient-Isolated)

Both **Weighted ResNet-18 (Exp A)** and **ResNet-18 + CBAM** were evaluated under identical conditions on the patient-isolated validation split (`val.csv`, $N = 327$ images, random seed 42):

| Metric | Weighted ResNet-18 (Exp A) | ResNet-18 + CBAM Attention | Delta / Comparison | Research Observation |
|---|:---:|:---:|:---:|---|
| **Overall Accuracy** | 65.75% | **67.28%** | **+1.53 pp (CBAM)** | Attention mechanism improves overall multi-class classification |
| **Balanced Accuracy** | 64.55% | **65.07%** | **+0.52 pp (CBAM)** | Modest increase in unweighted mean sensitivity |
| **Macro Precision** | **61.11%** | 57.74% | **+3.37 pp (Weighted)** | Weighted baseline produces fewer false alarms on benign lesions |
| **Macro Recall** | 64.55% | **65.07%** | **+0.52 pp (CBAM)** | Slightly higher aggregate disease sensitivity |
| **Macro F1-Score** | **62.20%** | 60.19% | **+2.01 pp (Weighted)** | Driven by higher SCC recall (30.77% vs. 19.23%) |
| **Weighted F1-Score** | **67.14%** | 66.99% | +0.15 pp (Weighted) | Equivalent overall sample-weighted F1 performance |
| **Matthews Correlation (MCC)**| 0.5430 | **0.5531** | **+0.0101 (CBAM)** | Modest improvement in overall correlation quality |
| **Macro ROC-AUC** | **0.8972** | 0.8965 | ~0.897 (Tie) | Both models exhibit strong ranking discrimination |
| **Macro Average Precision** | **0.6643** | 0.6208 | +0.0435 (Weighted) | Weighted precision curve is slightly superior |
| **MEL Class Recall** | 85.71% ($6/7$) | **100.0% ($7/7$)** | **+14.29 pp (CBAM)** | **Zero missed Melanomas in validation cohort** |
| **MEL Class Precision / F1** | **66.67% / 0.7500** | 53.85% / 0.7000 | +0.0500 (Weighted) | Weighted model had fewer false positives ($FP=3$ vs. $FP=6$) |
| **SCC Class Recall** | **30.77% ($8/26$)** | 19.23% ($5/26$) | **+11.54 pp (Weighted)**| Weighted baseline detected more Squamous Cell Carcinomas |
| **Grad-CAM Support** | Fully Supported | Fully Supported | Both Supported | Native layer-4 attribution hook verified |
| **Source Record** | `individual_evaluations.json` | `evaluation_resnet18_cbam.json` | **Audited Records** | Both evaluations originate from verified JSON artifacts |

#### Per-Class Detailed Breakdown ($N = 327$, Validation Split)

```text
Class       Weighted ResNet-18 (Exp A)                   ResNet-18 + CBAM Attention
         Prec.   Recall    F1    Support (TP/FN)       Prec.   Recall    F1    Support (TP/FN)
---------------------------------------------------------------------------------------------
ACK      84.3%   67.3%   0.7487    104  (70/34)        79.0%   76.0%   0.7745    104  (79/25)
BCC      71.3%   70.2%   0.7073    124  (87/37)        71.0%   71.0%   0.7097    124  (88/36)
MEL      66.7%   85.7%   0.7500      7   (6/1)         53.8%  100.0%   0.7000      7   (7/0)  <-- 7/7 DETECTED
NEV      65.7%   69.7%   0.6765     33  (23/10)        58.8%   60.6%   0.5970     33  (20/13)
SCC      18.6%   30.8%   0.2319     26   (8/18)        23.8%   19.2%   0.2128     26   (5/21)
SEK      60.0%   63.6%   0.6176     33  (21/12)        60.0%   63.6%   0.6176     33  (21/12)
```

#### Confusion Matrices ($N = 327$, Validation Split)

```text
Weighted ResNet-18 (Exp A):                      ResNet-18 + CBAM Attention:
Predicted ->   ACK  BCC  MEL  NEV  SCC  SEK     Predicted ->   ACK  BCC  MEL  NEV  SCC  SEK
Actual ACK:  [  70,  16,   0,   1,  12,   5 ]   Actual ACK:  [  79,  15,   0,   0,   7,   3 ]
Actual BCC:  [  11,  87,   0,   4,  21,   1 ]   Actual BCC:  [  16,  88,   1,  10,   7,   2 ]
Actual MEL:  [   0,   0,   6,   1,   0,   0 ]   Actual MEL:  [   0,   0,   7,   0,   0,   0 ]  <-- 7/7
Actual NEV:  [   0,   1,   1,  23,   0,   8 ]   Actual NEV:  [   0,   1,   3,  20,   1,   8 ]
Actual SCC:  [   0,  18,   0,   0,   8,   0 ]   Actual SCC:  [   1,  19,   0,   0,   5,   1 ]
Actual SEK:  [   2,   0,   2,   6,   2,  21 ]   Actual SEK:  [   4,   1,   2,   4,   1,  21 ]
```

---

### 7.2 Historical Test Split Comparison ($N = 367$, Held-Out)

Both the **Standard ResNet-18 Baseline** and **Weighted ResNet-18** were evaluated on the held-out test split (`test.csv`, $N = 367$ images):

| Metric | Standard ResNet-18 Baseline | Weighted ResNet-18 | Impact of Class-Weighting |
|---|:---:|:---:|---|
| **Overall Accuracy** | 61.85% (227 / 367) | 61.85% (227 / 367) | Overall accuracy maintained exactly |
| **Macro Precision** | 45.50% | **57.55%** | **+12.05 pp improvement** |
| **Macro Recall** | 43.00% | **58.96%** | **+15.96 pp improvement** |
| **Macro F1-Score** | 42.87% | **57.30%** | **+14.43 pp improvement** |
| **Weighted F1-Score** | 58.00% | **63.20%** | **+5.20 pp improvement** |
| **Balanced Accuracy** | 43.00% | **58.96%** | **+15.96 pp improvement** |
| **MEL Class Recall** | **0.00% ($0/8$)** | **50.00% ($4/8$)** | **Minority cancer sensitivity restored** |
| **SCC Class Recall** | **0.00% ($0/31$)** | **41.94% ($13/31$)** | **Invasive carcinoma sensitivity restored** |
| **Source Record** | `backend/models/evaluation_report.txt` | `backend/models/evaluation_report_weighted.txt` | Audited historical test reports |

*Note on Held-Out Test Split Access & CBAM Absence*:
- The held-out test split (`dataset/processed/test.csv`, $N = 367$) was accessed during historical Module 7.2 evaluation to establish benchmark metrics for the baseline and weighted ResNet-18 models.
- The test split was strictly **not accessed, evaluated, opened, or modified** during subsequent verification audits or Phase 5.
- CBAM was never evaluated on `test.csv` ($N = 367$) because the test split was isolated to prevent premature test data exposure.
- In adherence to strict evaluation integrity, `test.csv` remains strictly isolated on disk ($51,271$ bytes) and must not be opened, read, evaluated, or modified during documentation corrections or routine maintenance.

---

### 7.3 Cryptographic Checkpoint Provenance

| Checkpoint Identifier | Local File Path | Checkpoint SHA-256 Hash | Model Registry Version | Provenance Status |
|---|---|---|---|---|
| **Production Baseline** | `backend/models/best_model.pth` | `650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb` | `1.0.0-resnet18-baseline` | Active Production Champion |
| **Rollback Candidate** | `backend/models/resnet18_weighted.pth` | `f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d` | `0.9.0-weighted-resnet18` | Rollback Candidate Checkpoint |
| **Exp A Baseline** | `backend/experiments/phase7_2c/resnet18_expA_baseline.pth` | `005cb53d1dbd623d0832a2371351add9eb1be92a56e02daab6d58fc9f46fdcbc` | Reference Exp A Artifact | Verified Experiment Artifact |
| **CBAM Candidate** | `backend/experiments/phase7_8/resnet18_cbam.pth` | `ea3071a38a959f49bcaa3618236ac3507232af45840802b6f5782db5685f4f3e` | `1.1.0-resnet18-cbam` | Research Candidate Checkpoint |

---

## 8. Research Observations & Trade-Off Analysis

1. **Loss Re-Weighting Resolves Majority-Class Bias**:
   - Re-weighting the loss function using training inverse frequencies addresses minority-class collapse, improving test Macro F1 by **+14.43 percentage points** and lifting Melanoma recall from 0% to 50% (test) / 85.7% (val).
2. **CBAM Attention Enhances Minority Sensitivity in the Validation Cohort**:
   - CBAM achieved **100.0% Melanoma recall** ($7/7$ cases detected) in the validation cohort.
   - Spatial and channel attention mechanisms appear to aid in distinguishing pigmented atypical patterns from background cutaneous noise.
3. **Macro-F1 vs. Sensitivity Trade-Off**:
   - Weighted ResNet-18 achieved a higher Macro F1 (62.20% vs. 60.19%) due to superior sensitivity on Squamous Cell Carcinoma (SCC recall: 30.77% vs. 19.23%) and higher precision on Melanoma (66.67% vs. 53.85%, with only 3 false alarms vs. 6 in CBAM).
   - This reflects a documented trade-off between broader multi-class precision (**Weighted ResNet-18**) and higher sensitivity for high-risk lesions (**ResNet-18 + CBAM**).

---

## 9. Research Prototype Limitations & Threats to Validity

1. **Small Melanoma Validation Support ($N_{\text{MEL}} = 7$)**:
   - The validation split contains only 7 Melanoma cases out of 327 images (2.14% prevalence).
   - While CBAM's 100.0% sensitivity ($7/7$) is verified from `evaluation_resnet18_cbam.json`, each sample represents **14.28 percentage points** of recall.
   - The 95% Wilson Score Confidence Interval for $7/7$ is $[64.6\%, 100.0\%]$. A single misclassification in an alternate split would drop recall to 85.7%. Findings must be interpreted as proof-of-concept evidence within a constrained sample.
2. **Persistent Challenge on Squamous Cell Carcinoma (SCC)**:
   - Both models achieve low-to-moderate recall on SCC (Weighted: 30.77%, CBAM: 19.23%).
   - Cutaneous SCC frequently shares clinical, morphological, and color characteristics with Actinic Keratosis (ACK), causing mutual misclassification.
3. **Single-Center Mobile Dataset**:
   - PAD-UFES-20 was collected at a single university dermatology clinic in Brazil using specific smartphone cameras.
   - Generalization across diverse populations, varying camera optics, and broader Fitzpatrick skin phototypes (I–VI) requires external multi-center validation before any clinical conclusions can be drawn.
4. **Scope Constraint**:
   - As documented in Section 4, cross-architecture comparative training across Vision Transformers and deeper CNN backbones was not executed due to offline weight limitations and workstation RAM constraints.

---

## 10. Module 7 Rubric Assessment & Project Status

| Rubric Dimension | Completion Status | Detailed Implementation Evidence |
|---|:---:|---|
| **Multi-Architecture Implementation** | **PARTIALLY SATISFIED (Factory Level)** | Centralized factory (`model_factory.py`) natively supports structural construction of 11 architectures across CNNs, bottleneck variants, attention models, and transformers. Quantitative experimental training is completed for ResNet-18 variants; external models are un-trained. |
| **Medical Class Imbalance Handling** | **COMPLETED** | Inverse-frequency weighting and Focal Loss implemented in `losses.py`, verified in Phase 7.2c experiments, demonstrating $+14.43$ pp Macro F1 improvement. |
| **Attention Mechanism Integration** | **COMPLETED** | CBAM channel and spatial attention implemented in `attention.py`, trained in Phase 7.8, achieving 67.28% validation accuracy and 100% Melanoma recall ($7/7$). |
| **Model Comparison & Benchmarking** | **COMPLETED (Within ResNet-18 Family)** | Controlled head-to-head comparison documented across validation ($N=327$) and test ($N=367$) splits with full confusion matrices. |
| **Architectural Explainability** | **COMPLETED (CNN Subsets)** | Grad-CAM hooks verified on `model.layer4` for convolutional models; transparently documented as unsupported for Vision Transformers. |
| **Offline Safety & Guardrails** | **COMPLETED** | Preflight checks (`train_model.py`) prevent unsanctioned weight downloads and enforce host memory protections (2.0 GB RAM safety threshold). |

### Supervisor Review Note
Proceeding with the existing ResNet-18 family comparison in lieu of cross-architecture training (ResNet-50, MobileNetV2, EfficientNet-B0, Vision Transformers) is **subject to formal supervisor review and acceptance** of the documented trade-offs, hardware constraints, and available validation evidence.
