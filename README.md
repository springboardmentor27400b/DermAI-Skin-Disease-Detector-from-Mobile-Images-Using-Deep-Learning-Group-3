# DermAI: Skin Disease Detector from Mobile Images Using Deep Learning

> **Academic Project Notice**: This repository hosts **DermAI**, a B.Tech Computer Science and Engineering internship project. DermAI is an applied deep-learning research prototype designed to explore skin disease classification from mobile smartphone imagery.

---

## ⚠️ Medical & Clinical Decision-Support Disclaimer

**IMPORTANT NOTICE**: DermAI is developed strictly for **academic research, educational demonstration, and clinical decision-support experimentation**.
- It is **NOT** a certified medical diagnostic device.
- It does **NOT** provide a definitive medical diagnosis, clinical prognosis, or treatment prescription.
- Deep-learning predictions, probabilities, and confidence scores must **NEVER** replace professional medical examination, clinical dermoscopy, or histological biopsy by a qualified dermatologist or healthcare professional.
- Always consult a licensed medical practitioner for any skin health concerns.

---

## 📌 Project Overview

Skin disorders represent one of the most widespread health conditions globally. In many underserved and rural areas, access to certified dermatologists is severely restricted. DermAI investigates the feasibility of using deep learning and computer vision to assist in preliminary screening of skin lesions captured via everyday smartphone cameras.

### Key Objectives
1. **Mobile-Centric Analysis**: Focus on clinical photographs captured with consumer mobile devices rather than specialized dermatoscope hardware.
2. **Multi-Class Lesion Support**: Classify skin lesions into six reported clinical classes based on the proposed PAD-UFES-20 dataset.
3. **Clinical Decision Support**: Provide top predicted categories, confidence distributions, and visual region-of-interest explanations (Grad-CAM) to assist healthcare students and researchers.
4. **End-to-End System**: Build a modular architecture comprising an intuitive frontend, a high-performance backend REST API, a secure database, and a deep-learning inference pipeline.

---

## 📂 Project Structure

```text
DermAI/
├── backend/                  # Backend application (API, database models, ML inference service)
├── frontend-react/           # Frontend client (React SPA with multi-role dashboards)
├── dataset/                  # Dataset storage and exploration scripts (not populated yet)
├── docs/                     # Project technical documentation and specifications
│   ├── project_objectives.md # Goals, scope, limitations, and user workflows
│   ├── dataset_analysis.md   # Evaluation of PAD-UFES-20, classes, and verification checklist
│   ├── system_architecture.md# Frontend, backend, database, and pipeline design
│   ├── database_schema.md    # Proposed relational schema (users, cases, images, predictions)
│   └── milestone1_checklist.md# Milestone 1 requirements, status, and verification items
└── README.md                 # Project root overview and onboarding guide
```

---

## 📖 Milestone 1 Documentation Index

For in-depth architectural and research specifications, refer to the documents in [`docs/`](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs):

| Document | Description |
| :--- | :--- |
| [**Project Objectives & Scope**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/project_objectives.md) | Problem formulation, project objectives, target users, and in/out-of-scope boundaries. |
| [**Dataset Analysis**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/dataset_analysis.md) | Proposed PAD-UFES-20 evaluation, the 6 lesion classes, and required empirical verifications. |
| [**Dataset Download Guide**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/dataset_download_instructions.md) | Official Mendeley Data source, download steps, folder layout, and audit commands. |
| [**System Architecture**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/system_architecture.md) | High-level system design, REST API endpoints, image pipeline, and future deep-learning models. |
| [**Database Schema**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/database_schema.md) | Entity-relationship model, tables for users, patient cases, images, and model predictions. |
| [**Milestone 1 Checklist**](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/milestone1_checklist.md) | Itemized tracking of Milestone 1 requirements, deliverables, and pending tasks. |

---

## 🛠️ Planned Technology Stack

| Layer | Proposed Technologies | Purpose |
| :--- | :--- | :--- |
| **Frontend** | React / Next.js / Modern Web UI | Responsive mobile-friendly upload, preview, and results display |
| **Backend API** | Python (FastAPI / Flask) | RESTful API endpoints, request validation, orchestration |
| **Deep Learning** | PyTorch / torchvision (or TensorFlow/Keras) | Pretrained CNNs (e.g., EfficientNet, ResNet), transfer learning |
| **Image Preprocessing** | OpenCV, Pillow, Albumentations | Normalization, aspect-ratio resizing, quality checks |
| **Database** | SQLite (Dev) / PostgreSQL (Prod) | Structured persistence for users, cases, images, and inference logs |
| **Deployment** | Docker, Uvicorn/Gunicorn | Containerized reproducible execution |

---

## 🚀 Setup & Execution Plans (Future Steps)

> **Current Status**: Project files and documentation scaffolding are created. Packages have **not** been installed yet, and no backend or frontend code has been built. The following plans outline the environment setup once Milestone 1 documentation is approved.

### 1. Prerequisites
- **Python**: Version 3.10 or 3.11 recommended.
- **Node.js**: Version 18.x or 20.x LTS (for the frontend application).
- **Git**: For version control.

### 2. Backend Environment Setup Plan
```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies (once requirements.txt is drafted)
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Frontend Environment Setup Plan
```bash
# Navigate to frontend directory
cd frontend-react

# Install package dependencies (once package.json is initialized)
npm install

# Start development server
npm run dev
```

### 4. Dataset Setup Plan
1. Download the officially released PAD-UFES-20 archive from Mendeley Data / official source.
2. Place archives and metadata CSV in [`dataset/`](file:///c:/Users/boyid/OneDrive/Documents/DermAI/dataset).
3. Execute validation and exploratory data analysis scripts to verify image count and metadata integrity.

---

## 📅 Project Roadmap & Milestones

- [x] **Milestone 1 (In Progress)**: Project repository structure, comprehensive technical documentation, dataset evaluation, and architectural blueprint.
- [ ] **Milestone 2**: Dataset acquisition, exploratory data analysis (EDA), data cleaning, and preprocessing pipeline.
- [ ] **Milestone 3**: Baseline model implementation, transfer learning experimentation, and performance evaluation.
- [ ] **Milestone 4**: Backend API service implementation, database integration, and model inference endpoint.
- [ ] **Milestone 5**: Frontend interface creation, end-to-end integration, and user acceptance testing.
- [ ] **Milestone 6**: Explainability integration (Grad-CAM), final project report, and demonstration.
