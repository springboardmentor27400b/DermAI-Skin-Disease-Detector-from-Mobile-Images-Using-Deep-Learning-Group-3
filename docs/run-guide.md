# DermAI — Step-by-Step Execution Guide

This document provides exact, copy-pasteable PowerShell commands to run, test, and use the **DermAI: Skin Disease Detector from Mobile Images Using Deep Learning** platform locally on Windows.

---

## 1. Prerequisites Checklist

Ensure the following are set up:
- **Windows PowerShell** or Command Prompt.
- **Python 3.11** virtual environment at `.venv` (already created in the project root).
- **PostgreSQL 17** service running on port `5432` with database `dermai_db` (configured in `.env`).
- **Node.js** (v18+) and **npm** installed.

---

## 2. (Optional) Connect Your Trained Deep Learning Model

If you have your trained model checkpoint (e.g. `best_model.pth`, `model.pth`, or `model.onnx`):

1. Copy your model file into the `models/` directory:
   ```powershell
   Copy-Item "path\to\your\best_model.pth" "c:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI\models\best_model.pth"
   ```
2. If using PyTorch weights, install PyTorch into `.venv`:
   ```powershell
   .\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

*(Note: If you do not have the model weights yet, the website will still run smoothly and allow full user registration, photo upload, symptom collection, and case tracking. It will clearly display a pending model setup card on the results screen).*

---

## 3. Launching the Application

You will run two terminal windows: one for the **FastAPI Backend** and one for the **React Frontend**.

### Terminal 1: Start the Backend API Server

Open PowerShell and run:

```powershell
cd C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Backend Base URL**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Model Connection Diagnostic**: [http://127.0.0.1:8000/api/cases/model-status](http://127.0.0.1:8000/api/cases/model-status)

*Keep Terminal 1 running.*

---

### Terminal 2: Start the React Frontend

Open a second PowerShell window and run:

```powershell
cd C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI\frontend
npm run dev
```

- **Frontend Web Application**: [http://localhost:5173](http://localhost:5173)

*Keep Terminal 2 running.*

---

## 4. How to Use the Application in Your Browser

1. Open **[http://localhost:5173](http://localhost:5173)** in Google Chrome, Edge, or Firefox.
2. **Sign In / Register**:
   - Click **"Sign In"** in the top navigation bar.
   - Enter your email and password, or click **"Sign In with Demo Patient"** for 1-click access.
3. **Patient Dashboard**:
   - View your total scans, recent screenings, and active model status.
   - Click **"Start New Analysis"**.
4. **Upload Skin Image & Symptoms**:
   - Upload or drag & drop a clear photo of the skin lesion.
   - Select optional symptoms: **Itching**, **Redness**, **Burning / Pain**, and **Duration**.
   - Select the anatomical body location (e.g., Face, Torso, Arm, Leg).
   - Click **"Analyze Lesion Image"**.
5. **View Results & Guidance**:
   - Review the predicted condition name, confidence score, category (Benign / Malignant / Pre-cancerous), recommended urgency, ABCDE criteria, and medical recommendations.
6. **Track History**:
   - Click **"My Cases"** in the navigation bar to inspect past screenings, filter by body site, or open full clinical dossiers.
7. **Change Theme**:
   - Go to **"Profile & Settings"** to toggle between **Warm Cream** (Day mode) and **Dark Obsidian Plum** (Night mode).

---

## 5. Running Automated Backend Tests

To verify that all database models, image preprocessors, authentication, and analysis routes are working:

```powershell
cd C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s backend/tests
```

*Expected output: `Ran 25 tests in 2.7s ... OK`*

---

## 6. How to Stop the Servers

- To stop the backend: Press `Ctrl + C` in Terminal 1.
- To stop the frontend: Press `Ctrl + C` in Terminal 2 (type `Y` if prompted).
