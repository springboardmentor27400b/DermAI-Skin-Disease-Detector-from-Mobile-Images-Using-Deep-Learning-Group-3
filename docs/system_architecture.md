# DermAI: System Architecture & Component Specification

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Milestone 1 Specification (Initial Draft)

---

## 1. Architectural Overview

DermAI is architected as a modular, decoupled multi-tier web application designed to separate client presentation, API orchestration, data persistence, and deep-learning inference. This separation of concerns ensures that the user interface, backend services, and machine learning pipelines can be developed, tested, and scaled independently.

```mermaid
graph TB
    subgraph Client_Tier ["Client Tier (Frontend)"]
        UI[Web Browser / Mobile Viewport]
        Comp_Upload[Image Upload & Camera Capture Component]
        Comp_Preview[Client-side Validation & Live Preview]
        Comp_Results[Prediction Dashboard & Grad-CAM Viewer]
        Comp_Disclaimer[Clinical Advisory & Disclaimer Banner]
    end

    subgraph API_Tier ["API Orchestration Tier (Backend)"]
        Router[API Gateway / Router - FastAPI/Flask]
        Auth[Authentication & Session Guard - Optional/Future]
        Validator[Request & Image Payload Validator]
        CaseService[Case & Audit Logging Service]
        InferenceService[Inference Dispatcher]
    end

    subgraph Data_Tier ["Data Persistence Tier"]
        DB[(Relational Database: SQLite / PostgreSQL)]
        MediaStore[(Secure Local / Cloud Object Storage)]
    end

    subgraph ML_Tier ["Machine Learning & Inference Tier"]
        Preprocessor[Image Preprocessing Pipeline]
        CNN[Deep Learning Model Engine - Pretrained CNN]
        CAM[Grad-CAM Heatmap Generator]
        Postprocessor[Softmax Logits & Confidence Formatter]
    end

    UI --> Comp_Upload
    Comp_Upload --> Comp_Preview
    Comp_Preview -->|HTTP POST Multipart Payload| Router
    Router --> Validator
    Validator --> CaseService
    CaseService -->|Store Metadata| DB
    CaseService -->|Save Raw Image| MediaStore
    Validator --> InferenceService
    InferenceService --> Preprocessor
    Preprocessor -->|Normalized Tensor Batch| CNN
    CNN --> CAM
    CNN --> Postprocessor
    CAM -->|Heatmap Array| Postprocessor
    Postprocessor -->|JSON Probabilities + Heatmap Base64| InferenceService
    InferenceService -->|Update Case with Results| DB
    InferenceService -->|HTTP 200 JSON Response| Comp_Results
    Comp_Results --> Comp_Disclaimer
```

> ⚠️ **Current Operational Status**: All components detailed in this document are **proposed designs**. The system is currently in the Milestone 1 scaffolding phase. No backend servers are running, no database tables are migrated, and no neural networks are loaded.

---

## 2. Frontend Layer (Client Tier)

The frontend provides an intuitive, accessible, and responsive user experience tailored for both desktop web browsers and mobile viewports.

### 2.1 Proposed Technology
- **Framework**: Modern component-based web framework (such as React with Next.js or Vite) or high-performance modern Vanilla JavaScript with semantic HTML5 and responsive CSS.
- **Styling**: Tailored design system with clear typography (e.g., Inter/Outfit), subtle micro-animations, accessible contrast ratios, and dark/light mode compatibility.

### 2.2 Key Components
1. **Header & Navigation Bar**: Branding, project information, links to documentation, and an omnipresent disclaimer button.
2. **Hero & Upload Section**:
   - Drag-and-drop dropzone supporting image files (`.jpg`, `.jpeg`, `.png`, `.webp`).
   - Native mobile camera trigger (`capture="environment"` attribute) enabling direct smartphone camera capture.
3. **Client-Side Validation & Preview**:
   - Immediate feedback on image dimensions and file size (e.g., maximum 10 MB).
   - Canvas-based image preview with zoom and crop adjustment capabilities.
4. **Prediction Results Dashboard**:
   - **Primary Prediction Card**: Most probable lesion category with color-coded risk level (Low, Moderate, High risk indicators).
   - **Confidence Bar Graph**: Percentage bars representing all six predicted classes.
   - **Visual Explanation Toggle**: Side-by-side comparison between the original mobile photo and the Grad-CAM activation heatmap overlay.
5. **Clinical Advisory Banner**:
   - Prominently situated banner explaining that predictions are preliminary research estimates and must be confirmed by a licensed medical practitioner.
6. **Case History View**:
   - A historical list of previously submitted images and their corresponding predictions for review during evaluation.

---

## 3. Backend API Layer (Orchestration Tier)

The backend acts as the central coordinator, handling client requests, validating image data, invoking the machine learning pipeline, and persisting audit records.

### 3.1 Proposed Technology
- **Framework**: Python 3.10+ using **FastAPI** (recommended for asynchronous I/O, automatic OpenAPI/Swagger documentation, and native Pydantic validation) or **Flask**.
- **Server**: ASGI server (`uvicorn`) for high concurrency and non-blocking inference routing.

### 3.2 Planned REST API Endpoints

| Method | Endpoint | Description | Payload / Parameters | Response |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service health check | None | `{ "status": "ok", "version": "1.0.0" }` |
| `POST` | `/api/v1/predict` | Upload image for inference | `multipart/form-data` (`image`, optional metadata) | Predictions, confidence scores, and Grad-CAM heatmap |
| `GET` | `/api/v1/cases` | List all historical cases | Optional pagination (`limit`, `offset`) | Array of case summary objects |
| `GET` | `/api/v1/cases/{case_id}` | Retrieve specific case record | `case_id` (UUID) | Full case details, image metadata, and prediction record |
| `GET` | `/api/v1/classes` | Get info on the 6 classes | None | Metadata and descriptions of the 6 lesion classes |

---

## 4. Database Layer (Persistence Tier)

To ensure accountability, traceability, and auditability of model inferences, a structured database stores user details, case submissions, image references, and inference outcomes.

### 4.1 Proposed Technology
- **Development**: **SQLite** (lightweight, zero-configuration file-based database for local development and unit testing).
- **Production / Evaluation**: **PostgreSQL** (robust ACID compliance, JSONB support for probability distributions, and concurrency support).
- **ORM**: **SQLAlchemy** or **SQLModel** with **Alembic** migrations.

### 4.2 Storage Strategy
- Raw image files will **not** be stored as raw BLOBs directly in the database. Instead, images are saved to a dedicated local directory (`backend/media/uploads/`) or secure cloud storage, and only the relative file path and cryptographic hash (SHA-256) are stored in the database.

---

## 5. Image Preprocessing Pipeline

Mobile photographs captured in non-clinical environments exhibit wide variability in resolution, angle, illumination, and color temperature. A robust preprocessing pipeline is essential to standardize images before feeding them to deep neural networks.

```mermaid
flowchart LR
    A[Raw Mobile Image] --> B[File Integrity & Dimension Check]
    B --> C[Aspect-Ratio Preserving Resize & Letterbox Padding]
    C --> D[Color Space Conversion BGR to RGB]
    D --> E[Channel Normalization Mean & Std Dev]
    E --> F[PyTorch Tensor Conversion Batch Dimension Added]
```

### 5.1 Preprocessing Steps
1. **Integrity & Dimension Verification**: Confirm file headers, verify the image is readable via Pillow/OpenCV, and check minimum resolution ($>200 \times 200$ pixels).
2. **Aspect-Ratio Preserving Resize**: Instead of naively stretching the image (which distorts the lesion’s natural geometric symmetry), the image will be scaled with proportional aspect ratio and letterboxed with neutral padding to target dimensions ($224 \times 224$ or $256 \times 256$ pixels).
3. **Color Space Standardization**: Convert all inputs to standard RGB color space.
4. **Channel Normalization**: Normalize pixel intensity values from $[0, 255]$ to standard tensor floating-point distributions based on ImageNet statistics:
   $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
5. **Artifact Reduction (Planned Milestone 2 Exploration)**: Evaluate automated hair removal algorithms (e.g., DullRazor with morphological closing and bilateral filtering) to prevent artifacts from misleading model attention.

---

## 6. Deep Learning Inference & Interpretability Component

The core intelligence tier uses transfer learning on established convolutional neural network (CNN) architectures trained on large-scale visual recognition benchmarks.

### 6.1 Proposed Model Architectures
- **Primary Candidates**:
  - **EfficientNet** (e.g., EfficientNet-B0 or B2): High parameter efficiency and competitive top-1 accuracy.
  - **ResNet-50**: Standard deep learning baseline with residual connections.
  - **MobileNetV3**: Ultra-lightweight architecture optimized for edge and mobile execution.

### 6.2 Transfer Learning Strategy
- Pretrained weights from ImageNet will serve as the initialization.
- Lower convolutional layers (capturing primitive edges, textures, and color gradients) will be frozen initially.
- The final classification head will be replaced with:
  1. Global Average Pooling (GAP) layer.
  2. Dropout layer (rate $0.3 - 0.5$) for regularization.
  3. Dense linear layer mapping to the $6$ target output classes.
- Fine-tuning will unfreeze top convolutional blocks with a reduced learning rate.

### 6.3 Explainability via Grad-CAM
- **Objective**: Prevent the model from functioning as an uninterpretable black box.
- **Mechanism**: **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) computes the gradients of the target class score with respect to the feature maps of the final convolutional layer.
- **Output**: A 2D heatmap overlaid onto the original photograph, highlighting the exact visual areas (lesion borders, pigment clusters) that guided the network's prediction.

---

## 7. Security, Privacy, and Safe Deployment

1. **EXIF Metadata Stripping**: Mobile smartphone cameras routinely embed sensitive GPS coordinates, device serial numbers, and timestamps in image EXIF headers. The backend preprocessing service will automatically strip all EXIF data upon upload to protect patient location privacy.
2. **CORS (Cross-Origin Resource Sharing)**: Configure strict origin controls allowing only designated frontend client domains to access the API.
3. **Rate Limiting**: Protect inference endpoints against denial-of-service or brute-force load with token-bucket rate limiting.
4. **Payload Size Guard**: Enforce strict HTTP body size limits to prevent memory exhaustion attacks.
