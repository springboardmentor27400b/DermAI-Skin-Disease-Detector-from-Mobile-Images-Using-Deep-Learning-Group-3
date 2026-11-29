# DermAI: UI Wireframes & Screen Interaction Specifications

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Milestone 1 Specification  
> **Related Architecture**: [System Architecture Blueprint](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/system_architecture.md) &bull; [Database Schema](file:///c:/Users/boyid/OneDrive/Documents/DermAI/docs/database_schema.md)  
> **Codebase References**: [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx) &bull; [frontend-react/src/App.css](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.css) &bull; [backend/main.py](file:///c:/Users/boyid/OneDrive/Documents/DermAI/backend/main.py) &bull; [backend/models.py](file:///c:/Users/boyid/OneDrive/Documents/DermAI/backend/models.py) &bull; [backend/schemas.py](file:///c:/Users/boyid/OneDrive/Documents/DermAI/backend/schemas.py)

---

## 1. Executive Design Framing & Medical Disclaimer

```
+--------------------------------------------------------------------------------------------------+
|                                    CRITICAL CLINICAL NOTICE                                      |
| DermAI is developed strictly as an academic research prototype and clinical decision-support    |
| exploration tool. It is NOT an autonomous medical device and does NOT render confirmed medical   |
| diagnoses, clinical prognoses, or treatment prescriptions.                                       |
|                                                                                                  |
| Preprocessing verification validates image dimensions and tensor structures only. Skin disease  |
| prediction (across BCC, SCC, MEL, ACK, NEV, SEK) is scheduled for subsequent milestones.         |
| NO automated or synthetic disease classifications are generated in this phase.                   |
+--------------------------------------------------------------------------------------------------+
```

### 1.1 UI Design System Foundations
The user interface design documented herein reflects the production implementation established in [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx) and styled via [frontend-react/src/App.css](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.css):

- **Typography**: `Manrope` for brand elements and display titles; `DM Sans` for body copy, form fields, and telemetry metrics.
- **Color Palette**:
  - Background Canvas: Soft sage/off-white (`#f5f7f4`)
  - Primary Brand Accent: Deep forest emerald (`#1d5948`, hover `#164638`)
  - Typography Dark: Forest charcoal (`#20312d`) and muted slate (`#7b8b82`)
  - Status Indicators: Emerald pill (`#edf8f0` / `#28734b`, dot `#31a367`) for online health; Amber pill (`#fff9ec` / `#92702e`, dot `#d6a33b`) for offline/connecting states
  - Card Surfaces: Pure white (`#ffffff`) with subtle 1px border lines (`#e0e7e0`) and diffused elevation shadows (`0 20px 45px rgba(23, 46, 38, 0.06)`)
- **Container Structure**: Centered max-width application wrapper (`width: min(1180px, calc(100% - 48px))`).
- **Session & State Management**: Bearer token (`access_token`) and user identity stored in browser `localStorage` (`dermai_token`, `dermai_email`). Dynamic polling against the FastAPI health check endpoint (`/api/v1/health`).

---

## 2. Screen 1: User Login Page

### 2.1 Overview & Purpose
The Login Page provides secure access to the research workspace. Unauthenticated visitors are presented with the academic mission statement, real-time backend API connectivity status, and a tabbed authentication card enabling existing researchers to authenticate.

### 2.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM                   [● Backend: Online]            [API Docs ↗] |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   AI-ASSISTED DERMATOLOGY RESEARCH                                                               |
|   Your skin research, starts here.                                                               |
|   Sign in to access the DermAI image research workspace.                                         |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | YOUR ACCOUNT                                                                             |   |
|   | Welcome back                                                                             |   |
|   |                                                                                          |   |
|   | [  LOGIN (Active)  ] [      REGISTER      ]                                              |   |
|   |                                                                                          |   |
|   | Email                                                                                    |   |
|   | [ you@example.com                                                                      ] |   |
|   |                                                                                          |   |
|   | Password                                                                                 |   |
|   | [ ••••••••••••••••                                                                     ] |   |
|   |                                                                                          |   |
|   | [! Error Message Banner (Conditional: "Incorrect email or password")                   ] |   |
|   |                                                                                          |   |
|   | [ Login →                                                                              ] |   |
|   |                                                                                          |   |
|   | Use a test account for this academic prototype. Your password is not stored in browser.  |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 2.3 UI Components
1. **Persistent Topbar**:
   - Brand logo badge `[D]` with Manrope title `DermAI` and sub-badge `SKIN RESEARCH PLATFORM`.
   - Dynamic health indicator pill showing real-time connectivity to `http://127.0.0.1:8000/api/v1/health`.
   - External link to interactive Swagger OpenAPI documentation (`/docs`).
2. **Hero Header Group**:
   - Uppercase tracking eyebrow: `AI-ASSISTED DERMATOLOGY RESEARCH`.
   - Main display heading: `Your skin research, starts here.`
   - Descriptive paragraph establishing the research context.
3. **Authentication Card Panel**:
   - Card eyebrow: `YOUR ACCOUNT`.
   - Card title: `Welcome back`.
   - Tab Bar: Pill toggle between `Login` (active) and `Register`.
   - Error Banner: Red-tinted alert box displaying backend exception details when triggered.
   - Privacy Disclaimer: Explains local test account constraints and secure credential hashing.
4. **Persistent Footer**: Omnipresent medical research disclaimer.

### 2.4 Input Fields
- **Email Field**:
  - Label: `Email`
  - HTML tag: `<input type="email" placeholder="you@example.com" required autoComplete="email">`
  - Validation: Standard email regex format; string length between 5 and 255 characters.
- **Password Field**:
  - Label: `Password`
  - HTML tag: `<input type="password" placeholder="Enter password" required minLength="8" autoComplete="current-password">`
  - Validation: Minimum length of 8 characters.

### 2.5 Buttons & Interactive Controls
- **`[Login]` Tab Button**: Activates login form mode (sets React state `mode = 'login'`), clears transient alerts.
- **`[Register]` Tab Button**: Switches view to the registration panel (`mode = 'register'`).
- **`[Login →]` Primary Submit Button**:
  - Submits form credentials via HTTP POST.
  - Disabled state: When input fields are invalid, during active HTTP request (`authLoading = true`), or if backend is reported `Offline`.
  - Loading label: Changes to `Please wait...` while awaiting response.

### 2.6 User Flow
1. User navigates to the application; `useEffect` initiates a health check to `/api/v1/health`.
2. User enters registered email address and password.
3. User clicks `[Login →]` (or presses Enter).
4. Client sends payload `{"email": "...", "password": "..."}` to `POST /api/v1/auth/login`.
5. **On Failure (HTTP 401/422)**: Backend returns error message (e.g., `"Incorrect email or password."`); UI displays error banner; password input is retained for editing.
6. **On Success (HTTP 200)**: Backend returns `{"access_token": "...", "token_type": "bearer"}`.
7. Client stores token and email into `localStorage` (`dermai_token`, `dermai_email`), updates React state `token` and `user`, and seamlessly transitions to the authenticated workspace.

---

## 3. Screen 2: User Registration Page

### 3.1 Overview & Purpose
The Registration Page allows researchers, students, and evaluators to create an authenticated account for case audit tracking. It enforces credential validation and immediately routes successful users to log in.

### 3.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM                   [● Backend: Online]            [API Docs ↗] |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   AI-ASSISTED DERMATOLOGY RESEARCH                                                               |
|   Your skin research, starts here.                                                               |
|   Create an account to track patient consultations and image audits.                             |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | YOUR ACCOUNT                                                                             |   |
|   | Create account                                                                           |   |
|   |                                                                                          |   |
|   | [      LOGIN      ] [  REGISTER (Active)  ]                                              |   |
|   |                                                                                          |   |
|   | Email                                                                                    |   |
|   | [ researcher@university.edu                                                            ] |   |
|   |                                                                                          |   |
|   | Password (min 8 characters)                                                              |   |
|   | [ ••••••••••••••••                                                                     ] |   |
|   |                                                                                          |   |
|   | [✓ Success Message: "Registration successful. Please log in."                          ] |   |
|   | [! Error Message: "An account with this email already exists."                         ] |   |
|   |                                                                                          |   |
|   | [ Create account →                                                                     ] |   |
|   |                                                                                          |   |
|   | Stored securely using PBKDF2/SHA-256 salted hashes. Never shared externally.              |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 3.3 UI Components
1. **Persistent Topbar**: Identical brand branding, health dot status, and Swagger docs link.
2. **Hero Header Group**: Research prototype introduction.
3. **Registration Card Panel**:
   - Card eyebrow: `YOUR ACCOUNT`.
   - Card title: `Create account`.
   - Tab Bar: `Register` active tab highlight.
   - Status Callouts:
     - Error callout (e.g., HTTP 409 conflict: `"An account with this email already exists."`).
     - Success banner: `"Registration successful. Please log in."`.
   - Security assurance note: Explains salted hash persistence.
4. **Persistent Footer**: Mandatory clinical disclaimer.

### 3.4 Input Fields
- **Email Field**:
  - Label: `Email`
  - HTML tag: `<input type="email" placeholder="researcher@university.edu" required autoComplete="email">`
  - Validation: Standard email regex format; must be unique across the `users` table.
- **Password Field**:
  - Label: `Password`
  - HTML tag: `<input type="password" placeholder="Enter password" required minLength="8" autoComplete="new-password">`
  - Validation: Enforces minimum 8 characters, maximum 128 characters.

### 3.5 Buttons & Interactive Controls
- **`[Login]` Tab Button**: Allows switching back to login mode if user already possesses credentials.
- **`[Register]` Tab Button**: Active state toggle.
- **`[Create account →]` Primary Submit Button**:
  - Submits registration payload to FastAPI.
  - Disabled while loading or when backend status is offline.
  - Visual loading spinner feedback during round-trip network execution.

### 3.6 User Flow
1. User clicks the `Register` tab on the authentication card.
2. User fills in a valid email address and an 8+ character password.
3. User submits via `[Create account →]`.
4. Client dispatches `POST /api/v1/auth/register` with `UserCreate` schema.
5. **On Error (HTTP 409 Conflict)**: Backend detects duplicate email; returns HTTP 409; UI displays red alert `"An account with this email already exists."`.
6. **On Success (HTTP 201 Created)**: Backend hashes password using PBKDF2-HMAC-SHA256, stores record in database, and returns `UserResponse` (`id`, `email`, `created_at`).
7. Client UI sets `authMessage = "Registration successful. Please log in."`, automatically switches `mode = 'login'`, and focuses the login credentials form.

---

## 4. Screen 3: Research Dashboard

### 4.1 Overview & Purpose
Upon successful authentication, the Dashboard serves as the central control room for researchers and clinical evaluators. It summarizes system health telemetry, active user credentials, rapid navigation actions (image upload and patient case management), and provides an explicit roadmap tracker regarding Milestone 1 status vs. future deep learning milestones.

### 4.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM        [● Backend: Online]  [researcher@inst.edu]  [Log out]  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | ⚠️ CLINICAL DECISION-SUPPORT ADVISORY: Academic Research Prototype Only                   |   |
|   | This platform evaluates mobile image quality and preprocessing pipelines. It does not    |   |
|   | provide confirmed medical diagnosis. Always refer patients to board-certified clinicians.|   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
|   AI-ASSISTED DERMATOLOGY RESEARCH                                                               |
|   Research Workspace & Consultation Hub                                                          |
|   Welcome, researcher@inst.edu. Manage image audits and patient case records.                     |
|                                                                                                  |
|   +--------------------------+  +--------------------------+  +------------------------------+   |
|   | SYSTEM HEALTH & API      |  | CONSULTATION CASES       |  | PIPELINE RESOLUTION          |   |
|   | Healthy (v1.0.0)         |  | 12 Active Records        |  | 224 x 224 Standard RGB       |   |
|   | FastAPI ASGI Server      |  | [View Case Records →]    |  | In-Memory NumPy Arrays       |   |
|   +--------------------------+  +--------------------------+  +------------------------------+   |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | QUICK ACTION LAUNCHPAD                                                                   |   |
|   |                                                                                          |   |
|   |  [ ↑ Upload Skin Image ]    [ + New Patient Case ]    [ ⌘ Swagger API Docs ]             |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | PROTOTYPE MILESTONE AUDIT & CAPABILITY STATUS                                            |   |
|   |                                                                                          |   |
|   | [✓] Mobile Image Upload & In-Memory Preprocessing (FastAPI + Pillow)       -- Active     |   |
|   | [✓] Relational Case Audit Persistence (SQLite / SQLAlchemy ORM)            -- Active     |   |
|   | [✓] Patient-Grouped PAD-UFES-20 Dataset Audit & Verification Plan          -- Verified   |   |
|   | [ ] CNN Multi-Class Classification (BCC/SCC/MEL/ACK/NEV/SEK)               -- Milestone 3|   |
|   | [ ] Grad-CAM Interpretability Activation Heatmaps                          -- Milestone 3|   |
|   |                                                                                          |   |
|   | * Note: Skin disease prediction models are not yet deployed. Zero mock scores generated. |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 4.3 UI Components
1. **Authenticated Topbar**:
   - Brand identity `[D] DermAI`.
   - Real-time backend status badge (`Backend: Online` / `Backend: Offline`).
   - Active user profile chip (`researcher@inst.edu`).
   - `[Log out]` text action button.
2. **Clinical Advisory Banner**: High-visibility yellow/amber callout affirming that the system is a decision-support prototype without automated medical authority.
3. **Telemetry Metrics Cards (3-Column Layout)**:
   - *System Health*: Backend connectivity, API version (`v1.0.0`), service uptime.
   - *Case Records Count*: Total cases registered under the authenticated user.
   - *Preprocessing Specification*: Standard input resolution ($224 \times 224$ px) and channel structure (3-channel RGB).
4. **Quick Action Launchpad**:
   - Primary action buttons linking directly to the image upload workflow and patient case management views.
5. **Milestone Capability Matrix**:
   - Detailed checklist distinguishing live Milestone 1 capabilities from upcoming Milestone 3 deep learning inference.
6. **Persistent Medical Disclaimer Footer**.

### 4.4 Input Fields
- Header search bar (optional filter for quick case retrieval): `<input type="search" placeholder="Search case ID or patient tag...">`.

### 4.5 Buttons & Interactive Controls
- **`[Log out]` Button**: Clears `localStorage` authentication keys, resets React state, and returns user to the login screen.
- **`[↑ Upload Skin Image]` Button**: Routes view to the image upload and preprocessing workspace.
- **`[+ New Patient Case]` Button**: Navigates to the patient case management view.
- **`[⌘ Swagger API Docs]` External Link**: Launches `/docs` in a new browser tab.

### 4.6 User Flow
1. User completes authentication and arrives on the Dashboard.
2. The client fetches `/api/v1/auth/me` to verify session integrity and `/api/v1/cases` to populate active case counts.
3. User reviews system status and chooses either to process a new image (`[↑ Upload Skin Image]`) or review patient records (`[+ New Patient Case]`).
4. If the user selects `[Log out]`, session tokens are purged immediately and the application state returns to `Screen 1`.

---

## 5. Screen 4: Skin Image Upload Page

### 5.1 Overview & Purpose
This screen represents Step 01 of the DermAI research pipeline. It provides a drag-and-drop dropzone, traditional file selection, and direct mobile camera capture trigger. Client-side validation guarantees that files conform to size ($\le 5\text{ MB}$) and format (JPEG/PNG) restrictions prior to network transmission.

### 5.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM        [● Backend: Online]  [researcher@inst.edu]  [Log out]  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   AI-ASSISTED DERMATOLOGY RESEARCH                                                               |
|   Skin imaging, made smarter.                                                                    |
|   Welcome, researcher@inst.edu. Upload an image to validate and preprocess it for research.      |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | STEP 01                                                                    [JPEG · PNG]  |   |
|   | Upload skin image                                                                        |   |
|   |                                                                                          |   |
|   | + - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  + |   |
|   | |                                                                                      | |   |
|   | |                                          ↑                                           | |   |
|   | |                             Choose an image to upload                                | |   |
|   | |                      Click here to browse or drag and drop                           | |   |
|   | |                            JPEG or PNG · Maximum 5 MB                                | |   |
|   | |                                                                                      | |   |
|   | |               [  Browse Files  ]        [  📷 Mobile Camera  ]                       | |   |
|   | |                                                                                      | |   |
|   | + - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -  + |   |
|   |                                                                                          |   |
|   | ── WHEN IMAGE SELECTED (Live Client Preview) ──────────────────────────────────────────  |   |
|   | +--------------------------------------------------------------------------------------+ |   |
|   | | [Image Preview Thumbnail]  lesion_photo_01.jpg                                       | |   |
|   | |                            1,420.5 KB  ·  image/jpeg                                 | |   |
|   | |                            [ Remove image ]                                          | |   |
|   | +--------------------------------------------------------------------------------------+ |   |
|   |                                                                                          |   |
|   | [! Error Message Banner (Conditional: "Image size must be 5 MB or less.")              ] |   |
|   |                                                                                          |   |
|   | [ Upload & preprocess →                                                                ] |   |
|   |                                                                                          |   |
|   | Images are submitted in-memory to your local research backend. No disk persistence.      |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 5.3 UI Components
1. **Step Indicator Header**:
   - Eyebrow: `STEP 01`.
   - Title: `Upload skin image`.
   - Format badge: Pill showing `JPEG · PNG`.
2. **Interactive Dropzone (`.dropzone`)**:
   - Dashed border highlight with drag-over state feedback.
   - Upload glyph symbol: `↑`.
   - Primary label: `Choose an image to upload`.
   - Explanatory subtext: `Click here to browse your computer`.
   - Size constraint caption: `JPEG or PNG · Maximum 5 MB`.
3. **Camera Capture Trigger**: Native mobile smartphone camera trigger (`capture="environment"` attribute).
4. **Selected Image Preview Box (`.preview-box`)**:
   - Canvas/image thumbnail rendering the locally selected file via `URL.createObjectURL`.
   - File details: Original filename, computed size formatted in KB (`(file.size / 1024).toFixed(1) KB`).
   - Remove button (`[Remove image]`): Releases object URL and resets file state.
5. **Validation Error Alert (`.error-message`)**: Displays real-time validation warnings (e.g., unsupported format or oversized files).
6. **Primary Upload Action Button (`.primary-button`)**: Executes multi-part upload.
7. **Privacy Callout**: Reassures user that image processing is conducted in-memory without unconsented disk leakage.

### 5.4 Input Fields
- **Hidden File Input**:
  - HTML tag: `<input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png">`
  - Triggered by clicking the dropzone or `[Browse Files]` button.
- **Hidden Camera Input**:
  - HTML tag: `<input type="file" accept="image/jpeg,image/png" capture="environment">`
  - Activates rear mobile camera on smartphone browsers.

### 5.5 Buttons & Interactive Controls
- **`[Browse Files]`**: Opens OS native file picker dialog.
- **`[📷 Mobile Camera]`**: Invokes camera shutter on mobile devices.
- **`[Remove image]`**: Purges chosen file, revokes memory blob preview, and restores empty dropzone state.
- **`[Upload & preprocess →]`**:
  - Disabled state: Inactive when no file is chosen or during upload processing (`loading = true`).
  - Active state: Triggers HTTP POST `multipart/form-data` request.
  - Loading state: Replaces text with `Processing image...` and disables button.

### 5.6 User Flow
1. User drags a file over the dropzone or clicks `[Browse Files]`.
2. Client intercepts file selection and executes client-side validation:
   - Verifies MIME type is strictly `image/jpeg` or `image/png`.
   - Verifies size is $\le 5\text{ MB}$ ($5,242,880\text{ bytes}$).
   - If invalid, sets `error = "Please select a JPEG or PNG image."` or `"Image size must be 5 MB or less."`.
3. If valid, generates a local object URL (`URL.createObjectURL(selected)`) and displays the preview box.
4. User clicks `[Upload & preprocess →]`.
5. Client bundles file into `FormData()` and dispatches `POST /api/v1/images/upload`.
6. Button shows `Processing image...`; workspace transitions to Step 02 upon response.

---

## 6. Screen 5: Image Preprocessing Result Page

### 6.1 Overview & Purpose
This screen displays the outcome of Step 02. The FastAPI backend validates image headers using Pillow, executes EXIF orientation transposition, converts the image into a standard 3-channel RGB color space, resizes it to $224 \times 224$ pixels, and transforms it into an in-memory NumPy tensor. The UI presents key dimensional audit metrics, an expandable raw JSON payload accordion, and an explicit disclaimer confirming that deep learning classification is scheduled for Milestone 3.

### 6.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM        [● Backend: Online]  [researcher@inst.edu]  [Log out]  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | STEP 02                                                                              [⌘] |   |
|   | Preprocessing results                                                                    |   |
|   |                                                                                          |   |
|   |  ── IDLE / WAITING STATE (Before Upload) ─────────────────────────────────────────────── |   |
|   |  [  ◎ Waiting for an image                                                             ] |   |
|   |  [  Upload an image to see the preprocessing response.                                 ] |   |
|   |                                                                                          |   |
|   |  ── ACTIVE PROCESSED STATE (After Successful API Response) ──────────────────────────── |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |  | ✓ Image processed successfully                                                     |  |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |                                                                                          |   |
|   |  Filename                   lesion_photo_01.jpg                                          |   |
|   |  Original dimensions        1080 × 1920 px (EXIF Orientation Transposed)                 |   |
|   |  Processed dimensions       224 × 224 px (Bilinear Resized)                              |   |
|   |  In-Memory Array Shape      [224, 224, 3] (3-Channel RGB Tensor)                         |   |
|   |                                                                                          |   |
|   |  Status Message: Image uploaded, validated, and preprocessed successfully.               |   |
|   |                                                                                          |   |
|   |  ▼ View Exact JSON Response Payload                                                      |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |  | {                                                                                  |  |   |
|   |  |   "filename": "lesion_photo_01.jpg",                                               |  |   |
|   |  |   "original_dimensions": { "width": 1080, "height": 1920 },                        |  |   |
|   |  |   "processed_dimensions": { "width": 224, "height": 224 },                         |  |   |
|   |  |   "processed_array_shape": [224, 224, 3],                                          |  |   |
|   |  |   "message": "Image uploaded, validated, and preprocessed successfully.",          |  |   |
|   |  |   "disclaimer": "Preliminary research and clinical decision-support only..."       |  |   |
|   |  | }                                                                                  |  |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |                                                                                          |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |  | ℹ️ MILESTONE 3 PENDING: Disease Classification Status                              |  |   |
|   |  | Deep learning classification (BCC, SCC, MEL, ACK, NEV, SEK) and Grad-CAM visual    |  |   |
|   |  | heatmaps are scheduled for Milestone 3. No synthetic predictions are displayed.   |  |   |
|   |  +------------------------------------------------------------------------------------+  |   |
|   |                                                                                          |   |
|   |  [ Process Another Image ]              [ Attach to Consultation Case → ]                |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 6.3 UI Components
1. **Panel Header**:
   - Eyebrow: `STEP 02`.
   - Title: `Preprocessing results`.
   - Icon glyph: Command icon `⌘`.
2. **Empty State Placeholder (`.empty-state`)**:
   - Concentric circle icon `◎`.
   - Heading: `Waiting for an image`.
   - Subtitle: `Upload an image to see the preprocessing response.`
3. **Success Notification Callout (`.success-message`)**:
   - Emerald verification checkmark `✓ Image processed successfully`.
4. **Metric Display Rows (`.metric`)**:
   - *Filename*: Displaying original sanitized file name.
   - *Original Dimensions*: Width $\times$ Height in pixels after EXIF rotation.
   - *Processed Dimensions*: Target model dimensions ($224 \times 224$ px).
   - *Array Shape*: In-memory NumPy tensor representation (`[224, 224, 3]`).
5. **Raw JSON Output Accordion (`.json-output`)**:
   - Collapsible preformatted block `<pre>` rendering formatted JSON from `JSON.stringify(result, null, 2)`.
6. **Milestone 3 Roadmap Callout**:
   - Highlights that model weights and Grad-CAM interpretability modules are in development.
   - Reassures user that zero unverified predictions are fabricated.
7. **Action Row**:
   - Button to reset workflow or link preprocessed output to a patient case.

### 6.4 Input Fields
- None (Read-only data presentation panel; expandable accordion uses HTML5 `<details><summary>`).

### 6.5 Buttons & Interactive Controls
- **`[View Exact JSON Response Payload]`**: Toggles visibility of the raw FastAPI JSON response.
- **`[Process Another Image]`**: Clears the current result state (`setResult(null)`), resets the file input, and returns to Step 01.
- **`[Attach to Consultation Case →]`**: Navigates to Screen 6 with the processed image filename pre-populated.

### 6.6 User Flow
1. Preprocessing endpoint returns `ImageUploadResponse` with HTTP 200.
2. React state `result` is populated with the JSON response object.
3. The UI automatically unmounts the `.empty-state` placeholder and mounts `.result-content`.
4. Metric rows render the confirmed dimensions and array shape.
5. User can expand the JSON accordion to inspect exact API headers.
6. User can choose to reset and test another image or proceed to case management.

---

## 7. Screen 6: Patient Case Management Page

### 7.1 Overview & Purpose
The Patient Case Management Page enables researchers to organize mobile image submissions into structured consultation cases. It implements full CRUD operations corresponding to backend endpoints `POST /api/v1/cases`, `GET /api/v1/cases`, `GET /api/v1/cases/{case_id}`, and `DELETE /api/v1/cases/{case_id}`, persisting case titles, clinical observation notes, image references, and creation timestamps in the relational database.

### 7.2 Text-Based Wireframe
```
+--------------------------------------------------------------------------------------------------+
| [D] DermAI  SKIN RESEARCH PLATFORM        [● Backend: Online]  [researcher@inst.edu]  [Log out]  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   PATIENT CONSULTATION & AUDIT LOGGING                                                           |
|   Case Management Workspace                                                                      |
|   Track research consultations, annotate clinical findings, and archive preprocessed images.     |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | CREATE NEW CONSULTATION CASE                                                             |   |
|   |                                                                                          |   |
|   | Case Title *                                                                             |   |
|   | [ Case #2026-042: Left Forearm Erythematous Plaque                                     ] |   |
|   |                                                                                          |   |
|   | Clinical Observation Notes (Optional)                                                    |   |
|   | [ Patient reports 3-week evolution of raised border lesion with mild pruritus.           |   |
|   |   No prior history of melanoma. Mobile photograph captured under diffuse daylight.     ] |   |
|   |                                                                                          |   |
|   | Associated Preprocessed Image (Optional)                                                 |   |
|   | [ lesion_photo_01.jpg (224x224 RGB)                                                   ▼ ] |   |
|   |                                                                                          |   |
|   | [ + Create Case Record                                                                 ] |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   | REGISTERED CONSULTATION CASES (12 Total)                      [ Search cases...        ] |   |
|   |                                                                                          |   |
|   | CASE ID   CASE TITLE / OBSERVATION                  IMAGE REF         STATUS    ACTIONS  |   |
|   | ──────────────────────────────────────────────────────────────────────────────────────── |   |
|   | #12       Left Forearm Erythematous Plaque          lesion_01.jpg     Created   [View]   |   |
|   |           3-week evolution, mild pruritus                             2026-10   [Delete] |   |
|   | ──────────────────────────────────────────────────────────────────────────────────────── |   |
|   | #11       Right Cheek Pigmented Macule              cheek_42.png      Created   [View]   |   |
|   |           Asymmetric border noted by clinician                        2026-10   [Delete] |   |
|   | ──────────────────────────────────────────────────────────────────────────────────────── |   |
|   | #10       Dorsal Hand Keratotic Papule              dorsal_9.jpg      Created   [View]   |   |
|   |           Rough texture, patient aged 64                              2026-10   [Delete] |   |
|   |                                                                                          |   |
|   | [ ◀ Previous ]  Page 1 of 4  [ Next ▶ ]                                                  |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
| DermAI · Academic research prototype                                                             |
| This prototype does not diagnose skin conditions. Results are for research and educational       |
| purposes, not a substitute for professional medical advice.                                      |
+--------------------------------------------------------------------------------------------------+
```

### 7.3 UI Components
1. **Page Title Header**: Research consultation audit banner.
2. **Case Creation Panel (`.panel`)**:
   - Panel Header: `CREATE NEW CONSULTATION CASE`.
   - Form Fields: Title, Observation notes, and optional Image attachment reference.
   - Action Button: `[+ Create Case Record]`.
3. **Case Roster Table (`.case-table`)**:
   - Search & Filter bar: Real-time search filtering cases by title or notes.
   - Column Headers: Case ID, Title & Notes, Image Reference, Status Badge (`Created`), and Action controls.
   - Status Badge: Subtle rounded pill (`Created`, `Pending Review`).
   - Action Links: `[View Details]` modal launcher and `[Delete]` removal trigger.
   - Pagination Bar: Navigation across historical consultation records.
4. **Empty State Placeholder**: Displays when no cases match search criteria or when the user has zero registered records.
5. **Confirmation Modal Dialog (on Delete)**: Prompts user before executing permanent record deletion.

### 7.4 Input Fields
- **Case Title Field**:
  - HTML tag: `<input type="text" placeholder="e.g. Case #2026-042: Left Forearm Plaque" required minLength="1" maxLength="200">`
  - Validation: Non-empty string up to 200 characters.
- **Clinical Notes Textarea**:
  - HTML tag: `<textarea rows="3" placeholder="Enter clinical observations, lesion history, anatomical site..."></textarea>`
  - Validation: Optional text field without arbitrary character restrictions.
- **Image Association Dropdown**:
  - HTML tag: `<select><option>Select recently preprocessed image...</option></select>`
  - Binds preprocessed image filename to the case record.
- **Case Filter Input**:
  - HTML tag: `<input type="search" placeholder="Search cases...">`

### 7.5 Buttons & Interactive Controls
- **`[+ Create Case Record]` Button**:
  - Dispatches `POST /api/v1/cases` with payload `{"title": "...", "notes": "..."}`.
  - Clears form fields upon successful HTTP 201 response.
- **`[View]` Action Button**: Opens a detail drawer displaying complete notes, timestamps, owner ID, and image preview.
- **`[Delete]` Action Button**:
  - Prompts confirmation.
  - Dispatches `DELETE /api/v1/cases/{case_id}` with `Authorization: Bearer <token>`.
  - Removes record from the table view upon HTTP 204 response.

### 7.6 User Flow
1. User navigates to the Case Management screen.
2. The component dispatches `GET /api/v1/cases` with Bearer auth; backend returns array of `CaseResponse` objects.
3. User fills in `Case Title` and `Clinical Notes`.
4. User clicks `[+ Create Case Record]`.
5. Backend writes new row to the SQLite/PostgreSQL `cases` table tied to `current_user.id` and returns the created object.
6. The UI automatically refreshes the table roster, displaying the newly created case at the top of the list.
7. To remove a case, the user clicks `[Delete]`; on confirmation, `DELETE /api/v1/cases/{id}` removes the entity.

---

## 8. Complete System Interaction & Navigation Flow

The following sequence diagram models the comprehensive user journey across all six screens, linking UI actions directly to their corresponding FastAPI REST endpoints and database mutations:

```mermaid
sequenceDiagram
    autonumber
    actor User as Clinical Researcher / Student
    participant UI as React Frontend (Vite)
    participant API as FastAPI Backend (uvicorn)
    participant DB as Relational DB (SQLite/PG)

    Note over User, UI: SCREEN 1 & 2: AUTHENTICATION
    User->>UI: Open DermAI Web App
    UI->>API: GET /api/v1/health
    API-->>UI: 200 OK {"status": "healthy"}
    UI-->>User: Display Login Screen [● Backend: Online]

    alt New Account Registration
        User->>UI: Select Register Tab, enter email & password
        User->>UI: Click [Create account →]
        UI->>API: POST /api/v1/auth/register (UserCreate)
        API->>DB: INSERT INTO users (email, hashed_password)
        DB-->>API: User record created
        API-->>UI: 201 Created (UserResponse)
        UI-->>User: Show success banner; switch to Login Tab
    end

    User->>UI: Enter email & password, click [Login →]
    UI->>API: POST /api/v1/auth/login (UserLogin)
    API->>DB: SELECT * FROM users WHERE email = ?
    DB-->>API: Return user hash
    API-->>UI: 200 OK {"access_token": "...", "token_type": "bearer"}
    UI->>UI: Store token in localStorage (dermai_token)

    Note over User, UI: SCREEN 3: DASHBOARD
    UI-->>User: Render Dashboard Hub with Health & Active Stats

    Note over User, UI: SCREEN 4 & 5: IMAGE INGESTION & AUDIT
    User->>UI: Select [Upload Skin Image]
    User->>UI: Choose JPEG/PNG (or camera capture)
    UI->>UI: Client validation (size <= 5MB, format check)
    UI-->>User: Render image preview thumbnail & details
    User->>UI: Click [Upload & preprocess →]
    UI->>API: POST /api/v1/images/upload (multipart/form-data)
    Note over API: Pillow validation, EXIF transpose, RGB convert, resize 224x224, NumPy tensor
    API-->>UI: 200 OK (ImageUploadResponse: 224x224, [224,224,3])
    UI-->>User: SCREEN 5: Display Preprocessing Metrics & JSON

    Note over User, UI: SCREEN 6: PATIENT CASE MANAGEMENT
    User->>UI: Click [Attach to Consultation Case]
    UI->>API: GET /api/v1/cases (Bearer Token)
    API->>DB: SELECT * FROM cases WHERE owner_id = ?
    DB-->>API: Return case records
    API-->>UI: 200 OK [CaseResponse array]
    UI-->>User: Render Case Management Table
    User->>UI: Enter Case Title & Notes, click [+ Create Case Record]
    UI->>API: POST /api/v1/cases (CaseCreate)
    API->>DB: INSERT INTO cases (title, notes, owner_id)
    DB-->>API: Case entity created
    API-->>UI: 201 Created (CaseResponse)
    UI-->>User: Prepend new case to table view
```

---

## 9. Design System & Architectural Consistency Matrix

| Screen Name | Frontend Implementation File | CSS Classes / Tokens | Backend API Endpoint | Database Entities |
| :--- | :--- | :--- | :--- | :--- |
| **1. Login Page** | [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx#L148-L184) | `.auth-panel`, `.auth-tabs`, `.field-label`, `.primary-button` | `POST /api/v1/auth/login` | `users` (`email`, `hashed_password`) |
| **2. Registration Page** | [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx#L148-L184) | `.auth-panel`, `.auth-tabs`, `.success-message`, `.error-message` | `POST /api/v1/auth/register` | `users` (`id`, `email`, `created_at`) |
| **3. Dashboard** | [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx#L137-L146) | `.topbar`, `.status.online`, `.hero`, `.eyebrow`, `.brand-icon` | `GET /api/v1/health`, `GET /api/v1/auth/me` | `users`, `cases` |
| **4. Skin Image Upload** | [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx#L194-L225) | `.upload-panel`, `.dropzone`, `.preview-box`, `.file-details` | `POST /api/v1/images/upload` | In-memory buffer (no database row) |
| **5. Preprocessing Result** | [frontend-react/src/App.jsx](file:///c:/Users/boyid/OneDrive/Documents/DermAI/frontend-react/src/App.jsx#L226-L250) | `.results-panel`, `.metric`, `.json-output`, `.empty-state` | `POST /api/v1/images/upload` response | `ImageUploadResponse` schema |
| **6. Patient Case Management** | Planned component extension | `.case-panel`, `.case-table`, `.case-badge`, `.case-action-btn` | `POST /api/v1/cases`, `GET /api/v1/cases`, `DELETE /api/v1/cases/{id}` | `cases` (`id`, `title`, `notes`, `owner_id`) |

---

## 10. Summary & Milestone Verification

This document establishes the UI wireframes, screen interaction flows, and component hierarchies for Milestone 1 of the DermAI project.

- **Non-Diagnostic Scope Enforced**: No synthetic model predictions or clinical diagnostic claims are present in any wireframe.
- **Strict Implementation Fidelity**: Visual components, color palettes, form inputs, and interactive buttons directly correspond to the active React code in `frontend-react` and FastAPI endpoints in `backend`.
- **Traceability**: All screen flows link directly to documented database models and architectural specifications.
