# DermAI Backend: Setup & Development Guide

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Status**: Milestone 1 Backend Scaffolding

---

## 1. Overview

This directory contains the Python backend service for **DermAI**, built using **FastAPI** and served with **Uvicorn**.

In Milestone 1, the backend contains:
- `requirements.txt`: Initial dependencies for the API, image parsing, and data manipulation.
- `main.py`: A minimal FastAPI application with a verified `/api/v1/health` status endpoint.
- `README.md`: This setup guide.

---

## 2. Windows PowerShell Setup Guide

Follow these step-by-step instructions in **Windows PowerShell** to configure and run the backend locally.

### Step 1: Open PowerShell in the Backend Directory

Open PowerShell and navigate to the `backend` folder:

```powershell
# If you are in the DermAI root folder:
cd backend
```

---

### Step 2: Create a Python Virtual Environment

A virtual environment isolates project dependencies from your system-wide Python installation.

```powershell
python -m venv venv
```

**What this command does**:
- `python`: Invokes your installed Python 3.10+ interpreter.
- `-m venv`: Uses Python's built-in `venv` module.
- `venv`: Names the new virtual environment directory `venv` inside the `backend` folder.

---

### Step 3: Activate the Virtual Environment

Activate the newly created environment:

```powershell
.\venv\Scripts\Activate.ps1
```

> 💡 **Troubleshooting: Execution Policy Restriction**  
> If PowerShell displays an error saying *`running scripts is disabled on this system`*, run this command in your current terminal session to temporarily allow scripts:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\venv\Scripts\Activate.ps1
> ```
> Once activated, your terminal prompt will be prefixed with `(venv)`.

---

### Step 4: Upgrade Pip

Ensure you have the latest Python package installer:

```powershell
python -m pip install --upgrade pip
```

---

### Step 5: Install Dependencies

Install the initial packages specified in `requirements.txt`:

```powershell
pip install -r requirements.txt
```

**Packages installed**:
- `fastapi`: High-performance asynchronous web framework.
- `uvicorn[standard]`: Lightning-fast ASGI web server.
- `pydantic`: Data validation and schema enforcement.
- `python-multipart`: Required by FastAPI to handle future image file uploads.
- `pillow`: Python Imaging Library for reading and validating image dimensions/formats.
- `numpy` & `pandas`: Data handling and array manipulation for exploratory data analysis.
- `httpx`: HTTP client for testing API responses.

---

### Step 6: Start the Development Server

Launch the FastAPI application with live-reloading:

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

**What these flags mean**:
- `main:app`: Tells Uvicorn to look inside `main.py` and run the `app` instance.
- `--reload`: Automatically restarts the server whenever code in `backend/` is modified.
- `--host 127.0.0.1`: Binds the server to `localhost` (your local computer).
- `--port 8000`: Runs the application on port `8000`.

When started successfully, Uvicorn will output:
```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [...]
INFO:     Started server process [...]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

---

## 3. Testing the Endpoints

Once the server is running, you can test it through any of the following methods:

### Method 1: Web Browser
1. Open your web browser (Chrome, Edge, Firefox).
2. Visit the health check endpoint:  
   👉 **`http://127.0.0.1:8000/api/v1/health`**
3. You will see a JSON response confirming the API is active:
   ```json
   {
     "status": "healthy",
     "service": "DermAI Backend API",
     "version": "1.0.0",
     "timestamp": "2026-10-15T12:00:00.000000+00:00",
     "disclaimer": "Preliminary research and clinical decision-support only. Not a confirmed medical diagnosis."
   }
   ```

---

### Method 2: Interactive Swagger UI Documentation
FastAPI automatically generates interactive OpenAPI documentation:
1. Visit: 👉 **`http://127.0.0.1:8000/docs`**
2. Expand the `GET /api/v1/health` endpoint.
3. Click **"Try it out"**, then **"Execute"**.
4. Check the `200 OK` response body.

---

### Method 3: Alternative ReDoc Documentation
Visit: 👉 **`http://127.0.0.1:8000/redoc`** for a clean, publication-style API reference.

---

### Method 4: Windows PowerShell
Open a new PowerShell window and run:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health" | ConvertTo-Json
```

---

## 4. Stopping the Server & Deactivating the Environment

- To stop Uvicorn: Press `CTRL + C` in the running PowerShell terminal.
- To deactivate the virtual environment:
  ```powershell
  deactivate
  ```
