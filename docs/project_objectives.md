# DermAI: Project Objectives, Scope, and Workflow

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Milestone 1 Specification (Initial Draft)

---

## 1. Executive Summary & Problem Formulation

Skin conditions are among the most common ailments worldwide, affecting individuals across all demographics. Early assessment of malignant lesions such as melanoma or basal cell carcinoma significantly improves patient prognosis and survival rates. However, access to dermatologists is often constrained by geographic distance, high consultation costs, and long appointment backlogs, particularly in rural and community health centers.

While specialized diagnostic tools such as dermatoscopes provide high-magnification, polarized illumination images, they are rarely accessible to primary care workers or patients. Consumer smartphones, equipped with high-resolution cameras, present a viable alternative for capturing preliminary photographs. 

**DermAI** is an applied deep learning and software engineering project that explores the feasibility of screening and classifying skin lesions directly from mobile photographs.

---

## 2. Important Clinical Disclaimer & Decision-Support Framing

```
                                 CRITICAL NOTICE
   DermAI is intended exclusively as a research prototype and clinical decision-support
   tool. It is NOT an autonomous medical device, does NOT render medical diagnoses, and
   is NOT a substitute for professional clinical consultation, dermoscopy, or biopsy.
```

- **Decision-Support Context**: DermAI provides statistical probabilities and visual heatmaps to support clinical learning and initial screening triage.
- **Human-in-the-Loop**: All outputs are flagged as tentative recommendations requiring review by qualified medical practitioners.
- **Zero Automated Prescriptions**: The platform will never suggest medications, dosages, or surgical interventions.

---

## 3. Project Objectives

### 3.1 Primary Objective
Design, train, evaluate, and deploy an end-to-end web-based computer vision application capable of classifying mobile skin lesion images across six major clinical categories with transparent confidence scoring.

### 3.2 Secondary Objectives
1. **Mobile Image Preprocessing Pipeline**: Develop resilient preprocessing methods to handle real-world mobile photography challenges (varied lighting, aspect ratios, skin tones, and minor background clutter).
2. **Deep Learning Transfer Learning**: Leverage state-of-the-art pretrained convolutional neural networks (e.g., EfficientNet, ResNet, MobileNet) to achieve balanced multi-class classification.
3. **Transparent Decision Support**: Provide top-$k$ prediction confidence distributions and visual explanation heatmaps (such as Grad-CAM) rather than a single black-box classification label.
4. **Clean & Scalable Software Architecture**: Implement a decoupled architecture featuring a responsive web frontend, a robust Python REST API, and a relational database for case tracking.
5. **Educational & Research Utility**: Facilitate exploration for students, intern reviewers, and researchers studying healthcare AI and computer vision.

---

## 4. Project Scope

### 4.1 In-Scope Capabilities
- **Image Input**: User-facing upload and mobile capture interface supporting standard formats (`JPEG`, `PNG`, `WEBP`).
- **Input Validation**: Client-side and server-side checks for file format, minimum resolution, and basic image integrity.
- **Automated Preprocessing**: Aspect-ratio preserving resizing, image normalization, and tensor transformation.
- **Multi-Class Inference**: Classification into six reported lesion classes (BCC, SCC, MEL, ACK, NEV, SEK) based on the proposed PAD-UFES-20 dataset.
- **Confidence Scoring & Visualization**: Display of prediction percentages and risk stratification indicators.
- **Audit Logging & Case History**: Secure storage of past analysis queries, timestamped inputs, and inference metadata in a relational database.
- **Disclaimers & Guidance**: Clear user-facing disclaimers and recommended next steps for consulting a doctor.

### 4.2 Out-of-Scope (Non-Goals)
- **Definitive Clinical Diagnosis**: The application will not output definitive diagnostic certifications.
- **Real-Time Video Diagnostics**: Processing live video streams is out-of-scope for the prototype.
- **Medication & Treatment Recommendations**: The system will not recommend therapies or pharmaceutical remedies.
- **Direct Electronic Health Record (EHR) Integration**: Enterprise HL7/FHIR integrations are beyond the scope of this internship project.
- **Multi-Modal Patient Synthesis**: While clinical metadata exists in research datasets, initial model milestones will focus on vision-based classification.

---

## 5. End-to-End System Workflow

The following flowchart illustrates the proposed operational workflow from user interaction to decision-support output:

```mermaid
flowchart TD
    A([User / Student / Clinician]) -->|Uploads Mobile Image| B[Frontend UI]
    B -->|Validates Format & Size| C{Client Validation}
    C -- Fails -->|Error Message| B
    C -- Passes -->|POST /api/v1/predict| D[Backend REST API]
    
    subgraph Backend Pipeline
        D -->|Save Image Record| E[(Relational Database)]
        D -->|Raw Image Tensor| F[Image Preprocessor]
        F -->|Resize & Normalization| G[Normalized Tensor (e.g. 224x224)]
        G -->|Inference Call| H[Deep Learning Model Engine]
        H -->|Class Probabilities & Logits| I[Post-Processor]
        H -->|Feature Map Activations| J[Grad-CAM Generator]
        I -->|Top-k Probabilities| K[Result Formatter]
        J -->|Visual Heatmap Overlay| K
        K -->|Store Prediction Result| E
    end
    
    K -->|JSON Response| B
    B -->|Display Results, Probabilities & Heatmap| L([Results & Advisory Dashboard])
    L -->|Prompts Clinical Verification| A
```

### Detailed Workflow Stages

1. **Capture & Upload**: The user captures a photo with their smartphone or selects an existing image file through the web interface.
2. **Quality & Format Screening**: The frontend checks the file format and alerts the user if the image is too blurry, too small, or in an unsupported format.
3. **Backend Ingestion & Case Creation**: The backend creates a new tracking case, hashes and securely saves the raw image to media storage, and logs the entry in the database.
4. **Preprocessing**: The image is cropped/resized to the target input dimension (e.g., $224 \times 224$ pixels), normalized using standard mean and standard deviation channels, and converted to a tensor batch.
5. **Model Inference**: The pretrained deep neural network performs a forward pass, outputting raw logits transformed via the softmax activation function into probability scores across all six classes.
6. **Interpretability Generation**: A Grad-CAM (Gradient-weighted Class Activation Mapping) module highlights the spatial regions of the image that most heavily influenced the top predicted class.
7. **Clinical Presentation**: The frontend renders the top prediction, secondary differential classes, confidence bar charts, heatmap overlay, and mandatory medical advisories.

---

## 6. Target Users & Stakeholders

| Stakeholder Group | Persona | Primary Use Case |
| :--- | :--- | :--- |
| **Internship Evaluators & Mentors** | Academic supervisors & technical mentors | Assessing algorithmic performance, code modularity, documentation rigor, and ethical safeguards. |
| **Medical / Nursing Students** | Trainees learning dermatology foundations | Differential diagnosis practice, comparing personal visual assessment against deep learning activations. |
| **Healthcare Researchers** | AI/ML practitioners in digital health | Benchmarking mobile image classification challenges, transfer learning, and dataset biases. |
| **General Public / Patients (Informational Only)** | Individuals with skin spots seeking initial triage information | Educational awareness to prompt timely consultation with a certified dermatologist. |

---

## 7. Ethical, Privacy, and Safety Guidelines

1. **Data Minimization & Anonymization**: No personally identifiable information (PII) such as full names, social security numbers, or facial features will be collected. All uploaded images are anonymized with unique UUIDs.
2. **Transparency in AI**: The system will never present a single unquestioned prediction. Confidence intervals and differential probabilities are always shown.
3. **Responsible Medical Messaging**: Clear visual indicators reinforce that benign or low-risk ratings are **not** guarantees of health, urging professional check-ups if spots bleed, itch, or change shape.
4. **Data Security**: Uploaded files and database records will be protected through isolated storage and appropriate file-access permissions.
