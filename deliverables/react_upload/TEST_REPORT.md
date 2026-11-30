# DermAI React upload interface — test report

**Result:** 13 of 13 browser checks passed on 2026-10-22 against the role-hardened FastAPI backend.

## Verified

- Production frontend bundle builds with `npm run build` (React 19.2, Vite 8.3).
- Direct navigation and refresh render the upload/case route correctly.
- A selected local image previews; replacing and removing it work.
- Unsupported file type and a file larger than the configured 5 MB limit show validation messages before upload.
- A deliberately corrupted PNG reaches FastAPI and displays its controlled `422` decoder message.
- The submit button enters a disabled loading state while the request is pending.
- An authenticated upload creates a real case and image record. The latest browser run displayed case `#1` from its isolated verification database and stated that AI analysis had not run.
- The new case and stored image were retrieved through the case API; the image decoded in the browser. Reloading the case detail retained the route and authenticated access.
- No JavaScript exceptions or avoidable browser console errors occurred. Chromium reported the expected failed-resource message for the deliberate `422` invalid-image request.

Backend suite: `16 passed` (`backend/tests/test_api.py` and `backend/tests/test_preprocess.py`). It verifies bcrypt password hashes and prevents public self-assignment of elevated roles. The process-level integration run passed `17/17` checks, including valid and invalid login, missing credentials, cross-owner case/image denial, corrupt/unsupported/oversized files, and case plus stored-file retrieval after stopping and restarting Uvicorn against the same temporary SQLite database.

All checks used generated, non-clinical test images, a temporary local SQLite database, and a dedicated upload directory. These are not production or patient records. The temporary database, uploaded test files, and test account were removed after verification; screenshots remain as evidence.

## Reproduce

Run the FastAPI backend and Vite dev server using [frontend/react/README.md](../../frontend/react/README.md), then from the repository root run:

```powershell
.venv\Scripts\python.exe frontend\react\tests\e2e_upload.py
```

The browser test needs Playwright and its Chromium browser installed. Set `BASE` if Vite runs at a different URL. It writes screenshots beneath `deliverables/react_upload/screenshots/` and synthetic fixtures in the adjacent `test_assets/` folder.

Run `python backend/tests/e2e_persistence.py` from the repository root for the process restart and authorization checks. It creates its database and uploaded files in a temporary backend folder and removes them on exit.

## Screenshots

- `screenshots/upload-screen.png` — initial upload page.
- `screenshots/unsupported-format.png` and `screenshots/oversized-file.png` — frontend validation states.
- `screenshots/upload-error.png` — backend rejection of corrupt image bytes.
- `screenshots/upload-loading.png` and `screenshots/upload-success.png` — pending and persisted upload states.
- `screenshots/case-detail.png` — retrieved case and stored image.
