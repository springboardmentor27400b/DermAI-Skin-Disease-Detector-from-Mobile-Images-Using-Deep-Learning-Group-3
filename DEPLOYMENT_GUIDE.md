# DermAI: Deployment and Operations Guide

> **Regulatory & Academic Notice**: DermAI is an academic research prototype developed as an Infosys Springboard project. All model predictions, lesion segmentations, and visual heatmaps are strictly experimental decision-support visualizations and **do not constitute medical diagnoses**.

---

## 1. System Architecture Overview

DermAI is built with a decoupled client-server architecture:

```
[ Mobile / Desktop Browser ]
             │
             ▼
[ Nginx Reverse Proxy / Port 80 ]
      │                   │
      ▼                   ▼
[ React SPA ]     [ FastAPI Backend / Port 8000 ]
                        │
       ┌────────────────┴───────────────┐
       ▼                                ▼
[ PostgreSQL Database ]     [ PyTorch ResNet-18 Baseline ]
```

- **Frontend**: React 18, Vite 8, pure CSS responsive design with role-specific workspaces (Clinician, Patient, Researcher, Data Scientist, Admin).
- **Backend**: FastAPI, PyTorch (ResNet-18 Baseline champion model, Weighted ResNet-18 rollback model), OpenCV, SQLAlchemy, Psycopg 3.
- **Explainability**: Integrated Grad-CAM, Grad-CAM++, Vanilla Saliency, and Class-Agnostic CBAM Spatial Attention.
- **Clinical Reporting**: Automated clinician-grade PDF 1.4 report generation, CSV differential export, and structured JSON export.

---

## 2. Prerequisites

### For Local Bare-Metal Execution
- **Python**: 3.10, 3.11, or 3.12 (virtual environment recommended)
- **Node.js**: v18+ or v20+ with `npm`
- **PostgreSQL**: 14+ running locally (or SQLite fallback for testing)

### For Docker Containerized Deployment
- **Docker Engine**: 20.10+
- **Docker Compose**: v2.0+

---

## 3. Deployment Option A: Multi-Container Docker Deployment (Recommended)

The easiest and most reproducible way to run DermAI in production or demonstration:

### Step 1: Clone Repository & Configure Environment
```bash
git clone <repository_url>
cd DermAI

# Copy environment configuration template
cp .env.example .env
```

Edit `.env` to set your custom `SECRET_KEY` and passwords.

### Step 2: Build and Start Containers
```bash
docker compose up -d --build
```

### Step 3: Verify Services
- **Web Application**: Navigate to `http://localhost`
- **Backend API Docs**: Navigate to `http://localhost:8000/docs`
- **Health Check**: `curl http://localhost:8000/health`

### Step 4: Stop Containers
```bash
docker compose down
```

---

## 4. Deployment Option B: Local Bare-Metal Startup

### Step 1: Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start backend server
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 2: Frontend Setup
```bash
cd frontend-react

# Install dependencies
npm install

# Start development server
npm run dev

# Or build for production
npm run build
npm run preview
```

The frontend will run on `http://localhost:5173`.

---

## 5. Deployment Option C: Cloud Deployment Patterns

### Pattern 1: Google Cloud Run (Serverless Containers)
1. **Backend**:
   ```bash
   gcloud builds submit --tag gcr.io/<PROJECT_ID>/dermai-backend ./backend
   gcloud run deploy dermai-backend \
     --image gcr.io/<PROJECT_ID>/dermai-backend \
     --platform managed \
     --region us-central1 \
     --set-env-vars DATABASE_URL=<CLOUD_SQL_URL>,SECRET_KEY=<SECRET_KEY>
   ```
2. **Frontend**:
   ```bash
   gcloud builds submit --tag gcr.io/<PROJECT_ID>/dermai-frontend ./frontend-react
   gcloud run deploy dermai-frontend \
     --image gcr.io/<PROJECT_ID>/dermai-frontend \
     --platform managed \
     --region us-central1
   ```

### Pattern 2: AWS ECS / Fargate
- Push images to Amazon ECR (`dermai-backend`, `dermai-frontend`).
- Deploy an ECS Task Definition with `db` (Amazon RDS PostgreSQL) and linked backend/frontend tasks behind an Application Load Balancer.

### Pattern 3: Render / Railway
- Connect your GitHub repository.
- Add a PostgreSQL instance.
- Deploy `backend` as a Web Service running Dockerfile with port 8000.
- Deploy `frontend-react` as a Static Site or Web Service running Dockerfile with port 80.

---

## 6. Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `DATABASE_URL` | Yes | `postgresql://...` | Connection string for PostgreSQL database |
| `SECRET_KEY` | Yes | None | 32+ character key for JWT token signing |
| `APP_ENV` | No | `production` | Environment mode (`development`, `production`) |
| `CORS_ORIGINS` | No | `http://localhost:5173` | Comma-separated list of allowed frontend origins |
| `MODEL_PATH` | No | `models/best_model.pth` | Champion model weights (`1.0.0-resnet18-baseline`) matching `backend/models/best_model.pth` |
| `ROLLBACK_MODEL_PATH` | No | `models/resnet18_weighted.pth` | Fallback rollback weights (`0.9.0-weighted-resnet18`) |
| `RATELIMIT_STORAGE_URI` | No | `memory://` | Storage backend for SlowAPI rate limiting |
| `SMTP_HOST` | No | None | Optional outgoing SMTP server for password reset emails |
| `SMTP_PORT` | No | `587` | Outgoing SMTP server port |
| `SMTP_USER` | No | None | Outgoing SMTP username (placeholders in `.env.example`) |
| `SMTP_PASSWORD` | No | None | Outgoing SMTP password (placeholders in `.env.example`) |
| `SMTP_FROM_EMAIL` | No | `noreply@dermai.org` | Sender email address for system notifications |

---

## 7. Verification and Test Execution

Run the regression test suites to verify system components:

### 7.1 Automated Test Verification & Scope Boundaries
- **Frontend Regression Suites**:
  - 110 selected frontend regression tests passed across 10 core integration suites (covering clinician sync, evaluation dashboard, follow-up notifications, admin navigation, platform health, model management, 4-pane combined view, and clinical quality gates).
  - Out of 26 total frontend test scripts, 24 passed; two historical unit scripts (`test-module5-phase5-multi-lesion-roi.js` and `test-phase4-quality-dashboard.js`) failed solely due to outdated hardcoded text assertions from earlier prototype phases. These tests remain in the repository and have not been deleted, hidden, or modified.
- **Backend Algorithmic & Safety Suite**:
  - 164 selected backend tests passed via `--noconftest` (covering physical RAM monitoring, atomic checkpoint persistence, test split protection, CBAM attention mechanisms, focal loss rebalancing, advanced augmentations, multi-model ensembling, multi-scale features, and ABCD lesion morphometrics).
- **Database-Dependent API Integration Tests**:
  - Backend integration tests that directly import `main.py` and `database.py` require an active PostgreSQL instance running on port 5432 (as provided by `docker-compose up`). These tests were not fully verified during standalone host audits without a live PostgreSQL service.
- **Production Asset Compilation**:
  - `npm --prefix frontend-react run build` verifies that React static assets bundle cleanly without syntax or packaging errors. A successful frontend build does not prove complete end-to-end integration.

```bash
# Backend Algorithmic and Safety Unit Tests (zero database dependency)
pytest --noconftest backend/tests/test_training_safety.py -v
pytest --noconftest backend/tests/test_attention.py -v
pytest --noconftest backend/tests/test_focal_loss.py -v
pytest --noconftest backend/tests/test_ensemble.py -v

# Core Frontend Regression Test Suites
node frontend-react/test-phase14-1-1-clinician-sync.js
node frontend-react/test-module12-evaluation-dashboard.js
node frontend-react/test-module16-followup-notifications.js
node frontend-react/test-admin-platform-health.js
node frontend-react/test-module9-phase9-5-3-combined-view.js
node frontend-react/test-reports-notifications-followups.js

# Production Asset Compilation
npm --prefix frontend-react run build
```

---

## 8. Backup and Disaster Recovery

To back up source code and model weights before maintenance:
```bash
python scratch/master_backup_option_b.py --dry-run
python scratch/master_backup_option_b.py --execute
```
All project code, tests, configs, and approved `.pth` checkpoints will be securely copied with SHA256 integrity verification.

---

## 9. Deployment Preparation, Security Hardening & Secret Management

> **Academic Prototype Security Scope**: DermAI implements standard application security controls including OAuth2 password bearer authentication, bcrypt password hashing, JWT HS256 tokens, a database-backed revoked tokens table, SlowAPI rate limiting, unprivileged container execution (UID 1001), and strict upload file validation. However, the system is an academic research prototype and has **not undergone independent third-party penetration testing or clinical cybersecurity compliance certification**. Claims of "production-grade security" are avoided.
>
> **Deployment Preparation vs. Public Cloud Deployment**: The Docker Compose and Nginx reverse proxy configurations represent fully verified deployment preparation and reproducible staging. Public cloud deployment (e.g., AWS ECS, Google Cloud Run) is documented as an operational architectural pattern, but has not been deployed to live public cloud infrastructure.

### 9.1 Secure Secret Management
- **Cryptographic Keys**: Never run deployments with default placeholder keys. Always generate a cryptographically strong 256-bit secret key:
  ```bash
  openssl rand -hex 32
  ```
- **Environment Isolation**: The `.env` file containing sensitive database credentials, token signing keys, and service credentials must **never** be committed to source control (guarded by `.gitignore`).
- **Secret Managers**: For containerized enterprise cloud deployments (AWS ECS, Google Cloud Run, Kubernetes), supply environment variables via managed secrets services (e.g., AWS Secrets Manager, Google Secret Manager, HashiCorp Vault) rather than static files on disk.
- **Credential Segregation**: Ensure PostgreSQL database passwords, JWT signing keys, and external API keys are independently generated and rotated.

### 9.2 HTTPS / TLS Requirements for Public Deployment
- **Medical Decision-Support Data Protection**: Dermatology mobile photographs and lesion diagnostic metrics represent sensitive patient health data. While standard HTTP (port 80) is configured by default for local evaluation and testing, **any public network deployment must strictly enforce HTTPS (TLS 1.2 or TLS 1.3)** to prevent interception or tampering in transit.
- **Architectural Approaches**:
  1. **Edge TLS Termination (Cloud ALB / Cloudflare)**: Preferred for cloud deployments. The cloud load balancer terminates TLS with managed SSL certificates and forwards traffic to the internal container network over HTTP.
  2. **Direct Container TLS (Nginx)**: For self-hosted VPS or bare-metal servers terminating TLS directly at the frontend container.

### 9.3 Optional Production Nginx HTTPS Template
An optional, production-hardened Nginx configuration template is provided at:
`frontend-react/nginx.ssl.conf.template`

> [!IMPORTANT]
> **Status**: This template is **OPTIONAL and INACTIVE by default**. The active default in `frontend-react/nginx.conf` and `docker-compose.yml` serves HTTP on port 80.

To activate the HTTPS template in Docker Compose:
1. Obtain valid TLS certificates from a recognized Certificate Authority (e.g., Let's Encrypt / Certbot) for your domain name.
2. In `docker-compose.yml`, expose port 443 on the frontend container:
   ```yaml
   ports:
     - "80:80"
     - "443:443"
   ```
3. Mount the certificate directory into `/etc/nginx/ssl/` and mount the template as `/etc/nginx/conf.d/default.conf`:
   ```yaml
   volumes:
     - ./frontend-react/nginx.ssl.conf.template:/etc/nginx/conf.d/default.conf:ro
     - /etc/letsencrypt/live/yourdomain.com:/etc/nginx/ssl:ro
   ```
4. The template automatically enforces HTTP-to-HTTPS 301 redirection, modern TLS 1.2/1.3 ciphers, and security headers:
   - `Strict-Transport-Security: max-age=63072000; includeSubDomains; preload` (HSTS)
   - `X-Content-Type-Options: nosniff`
   - `X-Frame-Options: SAMEORIGIN`
   - `X-XSS-Protection: 1; mode=block`
   - `Referrer-Policy: strict-origin-when-cross-origin`

### 9.4 Outgoing Email Service & Password Reset Delivery
- **Outgoing Email Service Status**: An external live SMTP relay is not configured in the baseline demonstration setup.
- **Optional SMTP Dispatch**: When `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, and `SMTP_PASSWORD` are configured in `.env`, the backend can dispatch password reset tokens via standard TLS SMTP.
- **Graceful Fallback**: When SMTP variables are omitted or unset (default state):
  - In development and demonstration mode (`APP_ENV=development`), the reset token is returned in the API response and console output for zero-dependency testing.
  - In production mode (`APP_ENV=production`), the reset request is recorded in the security audit log without exposing sensitive tokens, returning an unconfigured notice.

### 9.5 Model Governance Operational Policy
- **Hot-Swapping Disabled**: To prevent unauthorized or unverified runtime model modifications, dynamic hot-swapping via `POST /api/v1/admin/models/deploy` is disabled by policy (`HTTP 403 Forbidden`).
- **Preflight Verification**: Administrators can run preflight dry-run validation (`POST /api/v1/admin/models/preflight/deployment`) to verify checkpoint existence, SHA-256 hash matching, and TorchScript loadability. Actual champion model deployment requires container restart with updated `MODEL_PATH` environment variables.

