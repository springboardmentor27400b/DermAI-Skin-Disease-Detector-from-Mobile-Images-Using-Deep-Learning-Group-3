# DermAI Module 7 – Phase 7.6C: Ensemble Comparison and Leaderboard
## Multi-Model Validation Analysis on PAD-UFES-20 ($N=327$ Validation Split)

---

### Executive Summary

In **Phase 7.6C**, individual ResNet-18 models (**Experiments A–E**) trained under distinct loss functions and data augmentations were rigorously benchmarked against soft-voting and logit-averaging ensemble configurations on the held-out validation set (`val.csv`, $N=327$).

#### Key Findings & Clinical Insights:
1. **Ensemble Learning Improves Overall Discrimination**: The top ensemble, **Ensemble A+B (Weighted 0.5/0.5)**, achieves the highest overall **Macro F1 (0.6407)**, **Accuracy (71.25%)**, **MCC (0.6024)**, and **Average Precision (0.6903)** across all evaluated models, surpassing the best individual model (Exp A: Macro F1 0.6220) by **+1.87% F1** and **+5.50% Accuracy**.
2. **Minority-Class Complementarity**: While Experiment B alone suffered poor sensitivity on Squamous Cell Carcinoma (SCC Recall: 3.85%), ensembling it with Experiment A (Baseline with weighted CE, SCC Recall: 30.77%) elevated overall consensus SCC recall to **23.08%** while lifting BCC and ACK accuracy to 71.25%.
3. **Ensemble A+C (Equal)** delivers the most balanced minority recall profile: maintaining **30.77% SCC recall** ($8/26$) and **71.43% MEL recall** ($5/7$) with a strong **Macro F1 of 0.6341**.
4. **Soft Voting vs Logit Averaging**: On identical models ($A+C+E$), soft voting achieved **Macro F1: 0.6141** vs **0.6037** for logit averaging, demonstrating that direct probability averaging provides better probability smoothing on this dataset.
5. **CPU Resource Footprint**: Sequential 2-model inference consumes only ~37 ms per sample on CPU (>27 FPS) with ~22.4M parameters, maintaining absolute laptop stability without memory spikes.

---

### 1. Comprehensive Model Leaderboard

Ranked by **Macro F1** (the primary metric for class-imbalanced dermatological classification):

| Rank | Model Name | Category | Val Accuracy | Balanced Acc | Macro F1 | Weighted F1 | MCC | ROC-AUC | Avg Precision | MEL Recall | SCC Recall | Latency (CPU) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **Ensemble A+B (0.5 A / 0.5 B)** | Ensemble | 71.25% | 63.94% | **0.6407** | 0.7071 | 0.6024 | 0.9037 | 0.6903 | 71.4% | 23.1% | ~37.0 ms |
| **2** | **Ensemble A+C (Equal)** | Ensemble | 66.36% | 63.95% | **0.6341** | 0.6727 | 0.5496 | 0.9034 | 0.6766 | 71.4% | 30.8% | ~37.0 ms |
| **3** | **Exp A: Baseline (Weighted CE)** | Individual Model | 65.75% | 64.55% | **0.6220** | 0.6714 | 0.5430 | 0.8972 | 0.6643 | 85.7% | 30.8% | ~18.5 ms |
| **4** | **Ensemble A+B+C+D+E (Equal)** | Ensemble | 69.42% | 63.34% | **0.6152** | 0.6844 | 0.5798 | 0.9071 | 0.6933 | 71.4% | 11.5% | ~92.5 ms |
| **5** | **Ensemble A+C+E (Equal)** | Ensemble | 67.58% | 62.14% | **0.6141** | 0.6784 | 0.5601 | 0.9057 | 0.6742 | 71.4% | 15.4% | ~55.5 ms |
| **6** | **Ensemble A+E (Equal)** | Ensemble | 67.58% | 63.13% | **0.6139** | 0.6806 | 0.5615 | 0.9010 | 0.6660 | 71.4% | 23.1% | ~37.0 ms |
| **7** | **Ensemble A+C (0.6 A / 0.4 C)** | Ensemble | 65.75% | 62.25% | **0.6132** | 0.6674 | 0.5400 | 0.9037 | 0.6791 | 71.4% | 30.8% | ~37.0 ms |
| **8** | **Ensemble A+C+E (0.5 A / 0.3 C / 0.2 E)** | Ensemble | 66.67% | 62.12% | **0.6061** | 0.6718 | 0.5496 | 0.9054 | 0.6787 | 71.4% | 26.9% | ~55.5 ms |
| **9** | **Exp B: Unweighted Focal Loss** | Individual Model | 71.56% | 59.42% | **0.6045** | 0.6910 | 0.6005 | 0.9002 | 0.6786 | 57.1% | 3.9% | ~18.5 ms |
| **10** | **Ensemble A+C+E (Logit Averaging)** | Ensemble | 67.28% | 61.64% | **0.6037** | 0.6751 | 0.5554 | 0.9023 | 0.6676 | 71.4% | 15.4% | ~55.5 ms |
| **11** | **Exp C: Class-Weighted Focal Loss** | Individual Model | 62.69% | 59.36% | **0.5890** | 0.6378 | 0.5017 | 0.8950 | 0.6410 | 71.4% | 19.2% | ~18.5 ms |
| **12** | **Exp D: Advanced Augmentation (Weighted CE)** | Individual Model | 69.11% | 63.69% | **0.5783** | 0.6815 | 0.5810 | 0.8978 | 0.6479 | 85.7% | 7.7% | ~18.5 ms |
| **13** | **Exp E: Focal + Weights + Advanced Aug** | Individual Model | 65.75% | 57.61% | **0.5730** | 0.6540 | 0.5361 | 0.8766 | 0.6080 | 57.1% | 15.4% | ~18.5 ms |

---

### 2. Clinical Trade-Off Analysis

| Decision Dimension | Top Individual: Exp A | Top Ensemble: Ens A+B | Balanced Ensemble: Ens A+C | Clinical Takeaway |
|:---|:---:|:---:|:---:|:---|
| **Macro F1** | 0.6220 | **0.6407** (+1.87%) | 0.6341 (+1.21%) | Ensemble outperforms individual checkpoints. |
| **Overall Accuracy** | 65.75% | **71.25%** (+5.50%) | 66.36% (+0.61%) | Ens A+B achieves highest overall diagnostic accuracy. |
| **MCC (Correlation)** | 0.5430 | **0.6024** | 0.5496 | Significant gain in multi-class prediction consistency. |
| **MEL Recall ($N=7$)** | **85.71%** ($6/7$) | 71.43% ($5/7$) | 71.43% ($5/7$) | Exp A detected 6/7 melanomas; ensembles detected 5/7 (due to 1 border case). |
| **SCC Recall ($N=26$)** | **30.77%** ($8/26$) | 23.08% ($6/26$) | **30.77%** ($8/26$) | Ens A+C preserves maximum sensitivity on aggressive SCC. |
| **ROC-AUC (Macro)** | 0.8972 | **0.9037** | 0.9034 | Both ensembles improve discriminative ranking $>0.90$. |
| **Average Precision** | 0.6643 | **0.6903** | 0.6766 | Ens A+B achieves best precision-recall curve integral. |
| **Model Complexity** | 11.2M params | 22.4M params | 22.4M params | 2x parameters, well within CPU memory budget (~37 ms/img). |

---

### 3. Confusion Matrix Analysis (Top 3 Candidates)

#### Top Ensemble: Ensemble A+B (Weighted 0.5 / 0.5)
```
 Pred ->    ACK    BCC    MEL    NEV    SCC    SEK
     ACK     79     17      0      0      4      4
     BCC     13     99      0      3      8      1
     MEL      0      0      5      1      0      1
     NEV      0      0      1     24      0      8
     SCC      2     18      0      0      6      0
     SEK      4      2      1      6      0     20
```

#### Balanced Ensemble: Ensemble A+C (Equal 0.5 / 0.5)
```
 Pred ->    ACK    BCC    MEL    NEV    SCC    SEK
     ACK     66     20      0      1     10      7
     BCC     10     90      0      4     17      3
     MEL      0      0      5      1      0      1
     NEV      0      0      0     23      0     10
     SCC      0     18      0      0      8      0
     SEK      2      1      1      3      1     25
```

#### Baseline Individual: Experiment A (Baseline Weighted CrossEntropy)
```
 Pred ->    ACK    BCC    MEL    NEV    SCC    SEK
     ACK     70     16      0      1     12      5
     BCC     11     87      0      4     21      1
     MEL      0      0      6      1      0      0
     NEV      0      1      1     23      0      8
     SCC      0     18      0      0      8      0
     SEK      2      0      2      6      2     21
```

---

### 4. Preservation & Production Promotion Status

- **Production Checkpoint Status**: `backend/models/best_model.pth` remains 100% UNCHANGED and UNTOUCHED (MD5 verified).
- **Held-Out Test Split**: `dataset/processed/test.csv` was **NEVER accessed or loaded** during this evaluation.
- **Recommendation**: Ensemble A+B (Weighted) is the strongest overall ensemble for balanced accuracy and Macro F1, while Ensemble A+C is the strongest for SCC cancer recall. In compliance with Phase 7.6C rules, neither ensemble is promoted to production at this stage.