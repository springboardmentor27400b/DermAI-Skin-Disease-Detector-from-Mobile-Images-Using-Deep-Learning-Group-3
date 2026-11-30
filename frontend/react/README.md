# DermAI React client

This React 19 + Vite 8 client provides upload and case review, role-aware patient/clinician dashboards, analysis results, notifications and reminders, account settings, administrator views, and model registry controls. The legacy workspace remains available at `/`; the built React app is served at `/uploader/`. Public registration creates a patient account; an administrator assigns elevated roles, and the API enforces access restrictions.

## Run locally

1. In PowerShell, start the FastAPI backend from `backend`: `..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000` (or use an active environment with `backend/requirements.txt` installed).
2. In `frontend/react`, install dependencies with `npm ci`.
3. Start Vite with `npm run dev` and open `http://localhost:5173/uploader/`.

Vite proxies `/api` to `http://127.0.0.1:8000`. Set `DERMAI_API_ORIGIN` to change the proxy target. In production, `npm run build` outputs `dist/`; the backend serves the built interface at `/uploader/`. The repository Dockerfile builds the React bundle and includes it in the API image.

The upload-size limit defaults to 5 MB to match the backend configuration. Set `VITE_MAX_UPLOAD_MB` at build time when using a different backend limit. The interface performs client-side format and size checks for usability, then requests backend quality assessment before allowing upload. Poor-quality or user-reported obscured images are returned for recapture; the backend repeats the quality gate when storing the image.

## Structure

- `src/pages/UploadPage.jsx`: camera/gallery selection, preview, quality review, upload and analysis states.
- `src/pages/AuthPage.jsx`: existing login and registration API.
- `src/pages/CasesPage.jsx`: persisted case list, case details and authenticated image retrieval.
- `src/pages/OverviewDashboard.jsx`: patient and clinician dashboards.
- `src/pages/AnalysisResult.jsx`: analysis imagery, model outputs, reports, and user-scheduled reminders.
- `src/pages/ModelsPage.jsx`: model version comparison, evaluation, registration, activation, and rollback.
- `src/api/client.js`: API and session calls kept outside presentation components.
- `src/styles.css`: responsive DermAI visual styling.
- `public/legacy-app.html`: link back to the existing full workspace while the remaining screens are outside this React deliverable.

Navigation uses hash routes, so refresh preserves the current React screen.

## Browser verification

With the API and Vite servers running, install the browser-test dependencies from `backend` (`python -m pip install -r requirements-dev.txt`, then `python -m playwright install chromium`) and run the repository's `.venv` Python from the root:

```powershell
.venv\Scripts\python.exe frontend\react\tests\e2e_upload.py
```

The script makes a temporary patient account and uses generated test images. It writes its screenshots and fixtures beneath `deliverables/react_upload/`.
