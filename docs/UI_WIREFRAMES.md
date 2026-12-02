# DermAI — UI Wireframes (Implemented Screens)

This document captures the structural wireframes of the existing DermAI React frontend (`frontend/src/pages/`).

---

## 1. Landing Page (`/` — `LandingPage.jsx`)
```text
+-----------------------------------------------------------------------+
| [DermAI Logo]   Research Prototype Banner    [Role Portals] [Get Start]|
+-----------------------------------------------------------------------+
|  Hero: DermAI — Skin Disease Detector from Mobile Images              |
|  "Research & clinical decision-support prototype (Not for diagnosis)" |
|  [ Launch Role Portal ]   [ View System Overview ]                    |
+-----------------------------------------------------------------------+
|  [6 Target Classes: ACK, BCC, MEL, NEV, SCC, SEK]                     |
|  [5 Role Workspaces: Patient | Clinician | Researcher | ML | Admin]   |
+-----------------------------------------------------------------------+
```

## 2. Role Selection Page (`/login` — `RolePortalPage.jsx`)
```text
+-----------------------------------------------------------------------+
|                        Select Your DermAI Portal                      |
+-------------------+-------------------+-------------------------------+
| [Patient]         | [Clinician]       | [Researcher]                  |
| /login/patient    | /login/clinician  | /login/researcher             |
+-------------------+-------------------+-------------------------------+
| [ML Engineer]     | [Administrator]   |                               |
| /login/ml-engineer| /login/admin      |                               |
+-----------------------------------------------------------------------+
```

## 3. Login & 4. Registration Pages (`/login/:roleSlug` — `RoleLoginPage.jsx` / `AuthPage.jsx`)
```text
+-----------------------------------------------------------------------+
|  <- Back to Role Portals          [Role Badge: e.g., Patient Portal]  |
+-----------------------------------+-----------------------------------+
|  [Sign In]  |  [Create Account]   |  Role Capabilities Summary        |
|  Email:     [_________________]   |  - Server-verified JWT RBAC       |
|  Password:  [_________________]   |  - Admin registration blocked     |
|  [ Sign In ]                      |  - Optional Google OAuth button   |
|  [ Autofill Demo Credentials ]    |  - Medical Safety Disclaimer      |
+-----------------------------------+-----------------------------------+
```

## 5. Patient Dashboard (`/patient/dashboard` — `PatientDashboard.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | Header: Welcome, <Patient Name>   [+ New Analysis] |
| - Dashboard      +----------------------------------------------------+
| - My Cases       | [Total Cases] [Preprocessed] [Reviewed] [Pending]  |
| - New Analysis   +----------------------------------------------------+
| - History        | Recent Cases & Latest EfficientNet-B0 Predictions   |
| - Profile        | (Disclaimer: Experimental research prediction only)|
| - Settings       +----------------------------------------------------+
```

## 6. Image Upload Page (`/patient/new-analysis` — `NewAnalysisPage.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | New Skin Lesion Analysis                           |
|                  +----------------------------------------------------+
|                  | Case Title: [____________________________________] |
|                  | Notes:      [____________________________________] |
|                  | Upload Image (JPG/PNG/WEBP, <=10MB, Mobile Camera) |
|                  | [ Drag & Drop / Choose File ]  -> [Live Preview]   |
|                  | [ Upload & Preprocess (224x224) ] [ Run AI ]       |
+------------------+----------------------------------------------------+
```

## 7. Case Management Page (`/patient/cases` — `CasesPage.jsx` + `CaseDetailModal.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | My Cases          [Table | Grid]  [Search] [+ New] |
|                  +----------------------------------------------------+
|                  | ID | Title | Quality Status | Clinical Status | Act|
|                  | #1 | Lesion| preprocessed   | pending_review  |[V][D]|
+------------------+----------------------------------------------------+
| Modal (CaseDetailModal): Original vs 224x224 Preprocessed, Notes, AI  |
+-----------------------------------------------------------------------+
```

## 8. Prediction History Page (`/patient/history` — `HistoryPage.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | Prediction & Preprocessing History                   |
|                  +----------------------------------------------------+
|                  | Case | Predicted Class | Confidence | Probabilities|
|                  |      | + Grad-CAM Overlay + Printable/PDF Report   |
+-----------------------------------------------------------------------+
```

## 9. Clinician Dashboard (`/clinician/dashboard` — `ClinicianDashboard.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | Clinician Review Queue      [Filter Status/Search] |
| - Dashboard      +----------------------------------------------------+
| - Cases          | Case List  | Dual Image Inspector (Orig vs 224x224)|
| - Review Queue   |            | AI Prediction & Grad-CAM Heatmap      |
| - History        |            | Clinical Notes + Status (PATCH review)|
+------------------+----------------------------------------------------+
```

## 10. Researcher Dashboard (`/researcher/dashboard` — `ResearcherDashboard.jsx` + `PadufesExplorer.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | Researcher Cohort Workspace                        |
| - Dashboard      | [De-identified Cases (ANON-CASE-XXXXX)]            |
| - Datasets       | [PAD-UFES-20 Explorer (ACK/BCC/MEL/NEV/SCC/SEK)]   |
| - Cases          | [Audited Cohort Export (JSON/CSV)]                 |
| - Exports        |                                                    |
+------------------+----------------------------------------------------+
```

## 11. ML Engineer Dashboard (`/ml-engineer/dashboard` — `MLEngineerDashboard.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | ML Engineering & Pipeline Telemetry                |
| - Dashboard      | [Preprocessing: 224x224 RGB, Lanczos, PNG]         |
| - Pipeline       | [Model Registry: EfficientNet-B0 / MobileNet / Res]|
| - Experiments    | [Evaluation Metrics: Accuracy, Macro-F1, Confusion]|
| - Evaluation     |                                                    |
+------------------+----------------------------------------------------+
```

## 12. Administrator Dashboard (`/admin/dashboard` — `AdminDashboard.jsx`)
```text
+------------------+----------------------------------------------------+
| Sidebar          | System Governance & Security Console               |
| - Dashboard      | [User Management: Create / Role / Activate-Deact.] |
| - Users          | [All Cases + Assigned Clinician Select/Assign/Un.] |
| - Audit Logs     | [Audit Logs Table: Timestamp, User, Role, Action]  |
| - Storage        |                                                    |
+------------------+----------------------------------------------------+
```
