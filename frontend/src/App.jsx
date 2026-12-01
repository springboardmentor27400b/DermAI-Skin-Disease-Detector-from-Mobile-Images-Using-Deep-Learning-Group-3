
import { useEffect, useRef, useState } from "react";
import Cropper from "react-easy-crop";
import {
  getCroppedImage,
  correctImageOrientation
} from "./imageUtils";
import * as exifr from "exifr";
import { testBackend } from "./backendTest";
import {
  Activity, Camera, CheckCircle2, ChevronDown, CircleHelp,
  ClipboardList, FileImage, FlaskConical, HeartPulse, Home,
  LogIn, LogOut, Microscope, ShieldCheck, Stethoscope,
  Upload, UserPlus, Users, X
} from "lucide-react";
import "./App.css";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const ROLES = [
  {
    value: "patient",
    label: "Patient",
    icon: HeartPulse,
    description: "Upload skin images and track your analysis history."
  },
  {
    value: "ml_engineer",
    label: "ML Engineer",
    icon: Activity,
    description: "Work on model performance and technical evaluation."
  },
  {
    value: "dermatologist",
    label: "Dermatologist",
    icon: Stethoscope,
    description: "Review cases and provide clinical expertise."
  },
  {
    value: "researcher",
    label: "Medical Researcher",
    icon: Microscope,
    description: "Explore research and contribute to medical studies."
  },
  {
    value: "administrator",
    label: "Administrator",
    icon: ShieldCheck,
    description: "Manage users, roles, cases, and audit activity."
  }
];

const ROLE_FIELDS = {
  patient: [
    ["age", "Age", "number"],
    [
      "gender",
      "Gender",
      "select:Prefer not to say|Female|Male|Non-binary|Other"
    ],
    ["medical_history", "Medical history", "textarea"],
    ["allergies", "Known allergies", "textarea"],
    ["current_medications", "Current medications", "textarea"],
    ["previous_treatments", "Previous skin treatments", "textarea"],
    ["skin_concerns", "Skin concerns", "textarea"]
  ],

  ml_engineer: [
    ["experience", "Years of experience", "number"],
    ["technical_skills", "Technical skills", "textarea"],
    ["portfolio_url", "Portfolio URL", "url"],
    ["github_url", "GitHub URL", "url"]
  ],

  dermatologist: [
    ["qualification", "Medical qualification", "text"],
    ["specialization", "Specialization", "text"],
    ["license_number", "Medical license number", "text"],
    ["clinic", "Clinic / hospital", "text"],
    ["years_experience", "Years of experience", "number"]
  ],

  researcher: [
    ["qualification", "Highest qualification", "text"],
    ["institution", "Institution", "text"],
    ["research_area", "Research area", "text"],
    ["research_experience", "Research experience", "textarea"],
    ["publications", "Publications / profile URL", "url"]
  ],
  administrator: []
};

function Field({ field, value, onChange }) {
  const [name, label, type] = field;

  if (type === "textarea") {
    return (
      <label className="dermai-field derm-ai-wide">
        {label}
        <textarea
          value={value || ""}
          onChange={(e) => onChange(name, e.target.value)}
          rows="3"
          placeholder={`Enter ${label.toLowerCase()}`}
        />
      </label>
    );
  }

  if (type.startsWith("select:")) {
    return (
      <label className="dermai-field">
        {label}
        <select
          value={value || ""}
          onChange={(e) => onChange(name, e.target.value)}
        >
          <option value="">Select...</option>
          {type.slice(7).split("|").map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      </label>
    );
  }

  return (
    <label className="dermai-field">
      {label}
      <input
        type={type}
        min={type === "number" ? "0" : undefined}
        value={value || ""}
        onChange={(e) => onChange(name, e.target.value)}
        placeholder={`Enter ${label.toLowerCase()}`}
      />
    </label>
  );
}

export default function App() {
  const [page, setPage] = useState("home");
  const [role, setRole] = useState("patient");
  const [user, setUser] = useState(null);
  const [form, setForm] = useState({});
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);

  const [imageFile, setImageFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [history, setHistory] = useState([]);
  const [selectedCase, setSelectedCase] = useState(null);
  useEffect(() => {
  testBackend()
    .then((data) => {
      console.log("DermAI backend connected:", data.message);
    })
    .catch((error) => {
      console.error("DermAI backend is not connected:", error);
    });
}, []);

async function loadHistory(email) {
  if (!email) return;

  try {
    const response = await fetch(
      `${API_BASE}/api/analysis/history?user_email=${encodeURIComponent(email)}`
    );

    const result = await response.json();

    if (!response.ok) {
      console.error("Failed to load history:", result);
      return;
    }

    const savedHistory = (result.history || []).map((item) => ({
      id: item.analysis_id,
      name: item.filename,
      date: item.uploaded_at
        ? new Date(item.uploaded_at).toLocaleString()
        : "Unknown date",
      status: item.status || "pending_model",
      result: item.prediction || null,
      imageUrl: `${API_BASE}/api/analysis/${item.analysis_id}/image?user_email=${encodeURIComponent(email)}`
    }));

    setHistory(savedHistory);

  } catch (error) {
    console.error("Could not load image history:", error);
  }
}


  const cameraRef = useRef(null);
  const galleryRef = useRef(null);

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  const changeField = (key, value) => {
    setForm((old) => ({ ...old, [key]: value }));
  };

  const go = (nextPage) => {
    setNotice("");
    setPage(nextPage);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const setImage = (file) => {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setNotice("Please select an image file.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setNotice("Please choose an image smaller than 10 MB.");
      return;
    }

    setPreview((oldPreview) => {
      if (oldPreview) URL.revokeObjectURL(oldPreview);
      return URL.createObjectURL(file);
    });

    setImageFile(file);
    setNotice("");
  };

  async function register(e) {
    e.preventDefault();
    setBusy(true);
    setNotice("");

    const payload = {
      ...form,
      role,
      name: form.name,
      email: form.email,
      password: form.password,
      // The backend must validate this code before granting administrator access.
      admin_invite_code: role === "administrator" ? form.admin_invite_code : undefined
    };

    try {
      const response = await fetch(
        `${API_BASE}/api/auth/register`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }
      );

      if (response.ok) {
        setNotice("Account created. You can now log in.");
        go("login");
      } else {
        const data = await response.json().catch(() => ({}));

        setNotice(
          data.detail ||
          "Registration API is not ready yet. Check your backend."
        );
      }
    } catch {
      setNotice(
        "Cannot reach the backend. Start the FastAPI server and try again."
      );
    } finally {
      setBusy(false);
    }
  }

  async function login(e) {
    e.preventDefault();
    setBusy(true);
    setNotice("");

    try {
      const response = await fetch(
        `${API_BASE}/api/auth/login`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: form.email,
            password: form.password
          })
        }
      );

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));

        setNotice(
          data.detail ||
          "Login API is not ready yet. Check your backend."
        );
        return;
      }

      const data = await response.json();

      const current = {
        name: data.name || form.email.split("@")[0],
        email: form.email,
        role: data.role || role,
        token: data.access_token

      };


setUser(current);
localStorage.setItem("dermai_user", JSON.stringify(current));
setRole(current.role);
loadHistory(current.email);
go("dashboard");

    } catch {
      setNotice("Cannot connect to FastAPI. Start the backend and try again.");
    } finally {
      setBusy(false);
    }
  }


async function submitImage() {
  if (!imageFile) {
    throw new Error("Please select an image before uploading.");
  }

  if (!user?.email) {
    throw new Error("Please log in before uploading an image.");
  }

  setBusy(true);
  setNotice("");

  try {
    const data = new FormData();

    data.append("image", imageFile);
    data.append("user_email", user.email);

    const response = await fetch(`${API_BASE}/api/analysis`, {
      method: "POST",
      body: data
    });

    const result = await response.json().catch(() => ({}));

    // Check the backend response before updating the dashboard.
    if (!response.ok) {
      throw new Error(
        result.detail || "Image upload failed. Please try again."
      );
    }

    // Add the successful analysis to dashboard history.
    const newHistoryItem = {
      id: result.analysis_id,
      name: result.filename || imageFile.name,
      date: result.uploaded_at
        ? new Date(result.uploaded_at).toLocaleString()
        : new Date().toLocaleString(),
      status: result.status || "completed",
      result: result.prediction || result.predicted_class || null,
      preview
    };

    setHistory((old) => [newHistoryItem, ...old]);

    // Show the image-quality warnings when present.
    const warnings = result.image_validation?.warnings || [];

    if (warnings.length > 0) {
      setNotice(
        `Image uploaded and prediction completed: ${result.prediction || result.predicted_class}. Image quality warnings: ${warnings.join(" ")}`
      );
    } else {
      setNotice(
        `Image uploaded successfully. Prediction: ${result.prediction || result.predicted_class || "Pending"}.`
      );
    }

    // Refresh saved history from the backend.
    await loadHistory(user.email);

    return result;

  } catch (error) {
    console.error("Image upload error:", error);
    setNotice(error.message || "Unable to upload image.");
    throw error;

  } finally {
    setBusy(false);
  }
}

  function logout() {
    localStorage.removeItem("dermai_user");
    setUser(null);
    setForm({});
    setImageFile(null);
    setPreview("");
    setRole("patient");
    go("home");
  }

  const selectedRole =
    ROLES.find((item) => item.value === (user?.role || role)) || ROLES[0];

  const RoleIcon = selectedRole.icon;

  return (
    <div className="dermai-app">
      <header className="dermai-topbar">
        <button
          className="dermai-brand"
          onClick={() => go("home")}
          aria-label="DermAI home"
        >
          <span className="dermai-brand-icon">
            <Activity size={23} />
          </span>
          <span>
            Derm<span>AI</span>
            <small>SKIN HEALTH PLATFORM</small>
          </span>
        </button>

        <nav className="dermai-nav">
          <button
            className={page === "home" ? "active" : ""}
            onClick={() => go("home")}
          >
            <Home size={16} /> Home
          </button>
          <button
            className={page === "about" ? "active" : ""}
            onClick={() => go("about")}
          >
            <CircleHelp size={16} /> About
          </button>
          <button
            className={page === "profile" ? "active" : ""}
            onClick={() => go("profile")}
          >
            <Users size={16} /> Profile
          </button>
          {user?.role === "administrator" && (
            <button
              className={page === "dashboard" ? "active" : ""}
              onClick={() => go("dashboard")}
            >
              <ShieldCheck size={16} /> Administration
            </button>
          )}
        </nav>

        <div className="dermai-nav-actions">
          {user ? (
            <>
              <span className="dermai-user-chip">{user.name}</span>
              <button
                className="dermai-button derm-ai-button-light"
                onClick={logout}
              >
                <LogOut size={16} /> Log out
              </button>
            </>
          ) : (
            <>
              <button
                className="dermai-button derm-ai-button-light"
                onClick={() => go("login")}
              >
                Log in
              </button>
              <button
                className="dermai-button derm-ai-button-primary"
                onClick={() => go("login")}
              >
                Get started <LogIn size={16} />
              </button>
            </>
          )}
        </div>
      </header>

      <main className="dermai-main">
        {notice && (
          <div className="dermai-notice" role="status">
            <span>{notice}</span>
            <button onClick={() => setNotice("")} aria-label="Dismiss">
              <X size={16} />
            </button>
          </div>
        )}

        {page === "home" && (
          <section className="dermai-hero">
            <div className="dermai-hero-copy">
              <div className="dermai-eyebrow">
                <span className="dermai-pulse" />
                AI-ASSISTED SKIN HEALTH
              </div>

              <h1>
                A clearer picture of your <span>skin health.</span>
              </h1>

              <p>
                DermAI helps users upload skin images and explore experimental
                AI-assisted skin-lesion classification results.
              </p>

              <div className="dermai-hero-actions">
                <button
                  className="dermai-button derm-ai-button-primary"
                  onClick={() => go("register")}
                >
                  Create your account <UserPlus size={17} />
                </button>
                <button
                  className="dermai-button derm-ai-button-light"
                  onClick={() => go("about")}
                >
                  Learn about DermAI
                </button>
              </div>

              <div className="dermai-trust-row">
                <ShieldCheck size={17} />
                Your health information should be handled with care.
              </div>
            </div>

            <div className="dermai-hero-art">
              <div className="dermai-art-orbit orbit-one" />
              <div className="dermai-art-orbit orbit-two" />

              <div className="dermai-scan-card">
                <div className="dermai-scan-top">
                  <span>
                    <Activity size={18} /> Skin image workspace
                  </span>
                  <span className="dermai-status-dot" />
                </div>

                <div className="dermai-skin-placeholder">
                  <div className="dermai-face-shape">
                    <span />
                    <i />
                    <b />
                  </div>
                  <div className="dermai-scan-line" />
                </div>

                <div className="dermai-scan-bottom">
                  <span>Image review</span>
                  <span className="dermai-mini-pill">AI-ready workflow</span>
                </div>
              </div>

              <div className="dermai-float-card float-top">
                <CheckCircle2 size={18} /> Simple image upload
              </div>
              <div className="dermai-float-card float-bottom">
                <ShieldCheck size={18} /> Privacy-minded design
              </div>
            </div>

          </section>
        )}

        {page === "about" && (
          <section className="dermai-content-page">
            <div className="dermai-eyebrow">ABOUT THE PROJECT</div>
            <h1>Skin health, supported by thoughtful technology.</h1>
            <p>
              DermAI is a project interface for organizing skin images and
              preparing an AI-assisted analysis workflow.
            </p>
            <div className="dermai-info-card">
              <ShieldCheck size={22} />
              <div>
                <h3>Important health note</h3>
                <p>
                  This prototype does not diagnose skin disease. A trained and
                  clinically evaluated model must be integrated before
                  predictions can be shown. Always consult a qualified
                  healthcare professional for medical concerns.
                </p>
              </div>
            </div>
          </section>
        )}

        {page === "profile" && (
          <section className="dermai-content-page">
            <div className="dermai-eyebrow">YOUR ACCOUNT</div>
            <h1>Profile</h1>
            {user ? (
              <>
                <p>View the account information associated with your DermAI login.</p>
                <div className="dermai-info-card">
                  <span className="dermai-avatar">
                    {(user.name || user.email || "D").slice(0, 1).toUpperCase()}
                  </span>
                  <div>
                    <h3>{user.name || "DermAI user"}</h3>
                    <p><strong>Email:</strong> {user.email}</p>
                    <p><strong>Role:</strong> {selectedRole.label}</p>
                    <button
                      className="dermai-button derm-ai-button-primary"
                      onClick={() => go("dashboard")}
                    >
                      <Activity size={17} /> Open dashboard
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <p>Log in to view your account details and access your workspace.</p>
                <div className="dermai-info-card">
                  <span className="dermai-feature-icon"><Users size={22} /></span>
                  <div>
                    <h3>Welcome to DermAI</h3>
                    <p>Your profile and dashboard will be available after you log in.</p>
                    <button
                      className="dermai-button derm-ai-button-primary"
                      onClick={() => go("login")}
                    >
                      <LogIn size={17} /> Log in
                    </button>
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {page === "register" && (
          <section className="dermai-auth-layout">
            <aside className="dermai-auth-aside">
              <div className="dermai-eyebrow">JOIN DERMAI</div>
              <h2>A space built around your role.</h2>
              <p>
                Select the account type that best describes you. Each role
                has its own profile details and workspace.
              </p>

              <div className="dermai-role-list">
                {ROLES.map((item) => {
                  const Icon = item.icon;

                  return (
                    <button
                      type="button"
                      key={item.value}
                      className={`dermai-role-option ${
                        role === item.value ? "selected" : ""
                      }`}
                      onClick={() => {
                        setRole(item.value);
                        setForm({});
                      }}
                    >
                      <span className="dermai-role-icon">
                        <Icon size={19} />
                      </span>
                      <span>
                        <strong>{item.label}</strong>
                        <small>{item.description}</small>
                      </span>
                      <span className="dermai-radio">
                        {role === item.value ? "✓" : ""}
                      </span>
                    </button>
                  );
                })}
              </div>
            </aside>

            <section className="dermai-form-panel">
              <div className="dermai-form-heading">
                <span className="dermai-form-icon">
                  <RoleIcon size={22} />
                </span>
                <div>
                  <h2>Create your account</h2>
                  <p>Register as a {selectedRole.label.toLowerCase()}.</p>
                </div>
              </div>

              <form onSubmit={register} className="dermai-form">
                <div className="dermai-form-grid">
                  <label className="dermai-field">
                    Full name
                    <input
                      required
                      value={form.name || ""}
                      onChange={(e) => changeField("name", e.target.value)}
                      placeholder="Your full name"
                    />
                  </label>

                  <label className="dermai-field">
                    Email address
                    <input
                      required
                      type="email"
                      value={form.email || ""}
                      onChange={(e) => changeField("email", e.target.value)}
                      placeholder="you@example.com"
                    />
                  </label>

                  <label className="dermai-field derm-ai-wide">
                    Password
                    <input
                      required
                      type="password"
                      minLength="8"
                      value={form.password || ""}
                      onChange={(e) => changeField("password", e.target.value)}
                      placeholder="At least 8 characters"
                    />
                  </label>



                  {ROLE_FIELDS[role].map((field) => (
                    <Field
                      key={field[0]}
                      field={field}
                      value={form[field[0]]}
                      onChange={changeField}
                    />
                  ))}
                </div>

                {role === "dermatologist" && (
                  <p className="dermai-small-note">
                    <ShieldCheck size={15} />
                    Professional credentials must be verified before clinical
                    access is enabled.
                  </p>
                )}

                <button
                  className="dermai-button derm-ai-button-primary derm-ai-full"
                  disabled={busy}
                >
                  {busy ? "Creating account..." : "Create account"}
                  <UserPlus size={17} />
                </button>

                <p className="dermai-form-switch">
                  Already registered?{" "}
                  <button type="button" onClick={() => go("login")}>
                    Log in
                  </button>
                </p>
              </form>
            </section>
          </section>
        )}

        {page === "login" && (
          <section className="dermai-login-wrap">
            <div className="dermai-login-card">
              <span className="dermai-form-icon"><LogIn size={24} /></span>
              <div className="dermai-eyebrow">WELCOME BACK</div>
              <h1>Log in to DermAI</h1>
              <p>Access your role-specific workspace.</p>

              <form className="dermai-form" onSubmit={login}>
                <label className="dermai-field">
                  Email address
                  <input
                    required
                    type="email"
                    value={form.email || ""}
                    onChange={(e) => changeField("email", e.target.value)}
                    placeholder="you@example.com"
                  />
                </label>

                <label className="dermai-field">
                  Password
                  <input
                    required
                    type="password"
                    value={form.password || ""}
                    onChange={(e) => changeField("password", e.target.value)}
                    placeholder="Your password"
                  />
                </label>

                <button
                  className="dermai-button derm-ai-button-primary derm-ai-full"
                  disabled={busy}
                >
                  {busy ? "Logging in..." : "Log in"}
                  <LogIn size={17} />
                </button>
              </form>

              <p className="dermai-form-switch">
                New to DermAI?{" "}
                <button onClick={() => go("register")}>
                  Create an account
                </button>
              </p>
            </div>
          </section>
        )}

        {page === "dashboard" && (
          <section className="dermai-dashboard">
            <div className="dermai-dashboard-heading">
              <div>
                <div className="dermai-eyebrow">
                  {selectedRole.label.toUpperCase()} WORKSPACE
                </div>
                <h1>Welcome, {user?.name || "there"}.</h1>
                <p>Your DermAI workspace is ready.</p>
              </div>
              <span className="dermai-avatar">
                {(user?.name || "D").slice(0, 1).toUpperCase()}
              </span>
            </div>

            {user?.role === "administrator" ? (
              <AdminDashboard user={user} />
            ) : user?.role === "patient" ? (
              <PatientDashboard
                cameraRef={cameraRef}
                galleryRef={galleryRef}
                user={user}
                imageFile={imageFile}
                preview={preview}
                setImage={setImage}
                clearImage={() => {
                  setImageFile(null);
                  if (preview) URL.revokeObjectURL(preview);
                  setPreview("");
                }}
                submitImage={submitImage}
                busy={busy}
                history={history}

              />
            ) : (
             <RoleDashboard role={user?.role || role} user={user} />
            )}
          </section>
        )}
      </main>


    </div>
  );
}

function PatientDashboard({
  cameraRef,
  galleryRef,
  user,
  imageFile,
  preview,
  setImage,
  clearImage,
  submitImage,
  busy,
  history
}) {
  const [cropMode, setCropMode] = useState(false);
  const [crop, setCrop] = useState({ x: 0, y: 0 });
  const [zoom, setZoom] = useState(1);
  const [croppedAreaPixels, setCroppedAreaPixels] = useState(null);
  const [rotation, setRotation] = useState(0);
const [cropError, setCropError] = useState("");
const [cameraOpen, setCameraOpen] = useState(false);
const [cameraError, setCameraError] = useState("");
const videoRef = useRef(null);
const streamRef = useRef(null);
async function applyCrop() {
  if (!preview || !croppedAreaPixels) {
    setCropError("Please select the area you want to crop.");
    return;
  }

  try {
    setCropError("");
const croppedBlob = await getCroppedImage(
  preview,
  croppedAreaPixels,
  rotation
);

    const croppedFile = new File(
      [croppedBlob],
      "dermai-cropped-image.jpg",
      { type: "image/jpeg" }
    );

    setImage(croppedFile);

    setCropMode(false);
    setCrop({ x: 0, y: 0 });
    setZoom(1);
    setRotation(0);
    setCroppedAreaPixels(null);

    updateCase("imageId", `IMG-${Date.now().toString().slice(-6)}`);
    updateCase("status", "Image cropped - Ready for upload");
  } catch (error) {
    console.error("Image cropping failed:", error);
    setCropError("Unable to crop this image. Please try again.");
  }
}

async function startCamera() {
  setCameraError("");

  if (!navigator.mediaDevices?.getUserMedia) {
    // Fallback to the device's native camera picker.
    cameraRef.current?.click();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    });

    streamRef.current = stream;
    setCameraOpen(true);

  }
   catch (error) {
  console.error("Camera access error:", error);

  if (error.name === "NotAllowedError") {
    setCameraError(
      "Camera permission denied. Allow camera access in your browser settings and try again."
    );
  } else if (error.name === "NotFoundError") {
    setCameraError(
      "No camera was detected. Please connect a camera or choose an image from your gallery."
    );
  } else if (error.name === "NotReadableError") {
    setCameraError(
      "The camera may already be in use by another application. Close other camera applications and try again."
    );
  } else {
    setCameraError(
      "Unable to open the camera. Please check your browser permissions or choose an image from your gallery."
    );
  }
}
}

useEffect(() => {
  if (cameraOpen && videoRef.current && streamRef.current) {
    videoRef.current.srcObject = streamRef.current;

    videoRef.current.play().catch((error) => {
      console.error("Camera preview could not start:", error);
      setCameraError("Unable to display the camera preview.");
    });
  }
}, [cameraOpen]);



function stopCamera() {
  if (streamRef.current) {
    streamRef.current.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }

  if (videoRef.current) {
    videoRef.current.srcObject = null;
  }

  setCameraOpen(false);
}

function capturePhoto() {
  const video = videoRef.current;

  if (!video || !video.videoWidth || !video.videoHeight) {
    setCameraError("Camera is not ready. Please wait for the preview.");
    return;
  }

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const context = canvas.getContext("2d");

  if (!context) {
    setCameraError("Unable to capture the image.");
    return;
  }

  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob((blob) => {
    if (!blob) {
      setCameraError("Could not create the captured image.");
      return;
    }

    const file = new File(
      [blob],
      `dermai-camera-${Date.now()}.jpg`,
      { type: "image/jpeg" }
    );

    setImage(file);
    updateCase("imageSource", "Camera");
    updateCase("imageId", `IMG-${Date.now().toString().slice(-6)}`);
    updateCase("status", "Ready for upload");

    stopCamera();
    setCameraError("");
  }, "image/jpeg", 0.95);
}
useEffect(() => {
  return () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
    }
  };
}, []);
  const [caseInfo, setCaseInfo] = useState({
    caseId: "",
    imageId: "",
    captureDate: new Date().toISOString().slice(0, 10),
    bodyLocation: "",
    imageSource: "Gallery",
    status: "Draft",
    modelVersion: "Not run",
    prediction: "Pending"
  });

  const [clinicalNote, setClinicalNote] = useState("");
  const [analysisResult, setAnalysisResult] = useState(null);
  const [showResults, setShowResults] = useState(false);


  function createCase() {
    const id = Date.now().toString().slice(-6);
    setCaseInfo({
      caseId: `CASE-${id}`,
      imageId: imageFile ? `IMG-${id}` : "",
      captureDate: new Date().toISOString().slice(0, 10),
      bodyLocation: "",
      imageSource: "Gallery",
      status: imageFile ? "Ready for upload" : "Draft",
      modelVersion: "Not run",
      prediction: "Pending"
    });
    setClinicalNote("");
  }

  function updateCase(field, value) {
    setCaseInfo((previous) => ({ ...previous, [field]: value }));
  }


async function chooseImage(event, source) {
  const input = event.target;
  const file = input.files?.[0];

  if (!file) return;

  // Allow the same image to be selected again.
  input.value = "";

  try {
    // Read the image's EXIF orientation.
    const rotationInfo = await exifr.rotation(file);

    // Correct the image orientation.
    const correctedFile = await correctImageOrientation(
      file,
      rotationInfo
    );

    // Set the corrected image.
    setImage(correctedFile);

    updateCase("imageSource", source);
    updateCase("imageId", `IMG-${Date.now().toString().slice(-6)}`);
    updateCase("status", "Ready for upload");

  } catch (error) {
    console.error("Orientation correction failed:", error);

    // Use the original image if correction fails.
    setImage(file);

    updateCase("imageSource", source);
    updateCase("imageId", `IMG-${Date.now().toString().slice(-6)}`);
    updateCase("status", "Ready for upload");
  }
}



async function uploadCaseImage() {
  if (!caseInfo.caseId) {
    alert("Please click Create New Case before uploading an image.");
    return;
  }

  if (!imageFile) {
    alert("Please choose or capture an image first.");
    return;
  }

  updateCase("status", "Uploading");
  updateCase("prediction", "Processing...");
  setAnalysisResult(null);
  setShowResults(false);
  try {
    // Receive the actual response from the backend.
    const result = await submitImage();
    // Store the complete backend response for the results section.
setAnalysisResult(result);
setShowResults(true);
    // Update the case using the returned backend values.
    updateCase(
      "status",
      result.status === "completed"
        ? "Analysis completed"
        : "Uploaded - prediction pending"
    );

    updateCase(
      "prediction",
      result.prediction ||
      result.predicted_class ||
      "Pending"
    );

  } catch (error) {
    updateCase("status", "Upload failed");
    updateCase("prediction", "Not available");

    console.error("Case upload failed:", error);
  }
}
// Download the saved report for an individual case
async function exportSavedReport(item, format) {
  try {
    const response = await fetch(
      `${API_BASE}/api/analysis/${item.id}/report.${format}`,
      {
        headers: {
          Authorization: `Bearer ${user.token}`
        }
      }
    );

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(
        errorData.detail || `Failed to download ${format.toUpperCase()} report.`
      );
    }

    const blob = await response.blob();
    const downloadUrl = window.URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = `DermAI_Case_${item.id}.${format}`;

    document.body.appendChild(link);
    link.click();
    link.remove();

    window.URL.revokeObjectURL(downloadUrl);

  } catch (error) {
    console.error("Report export error:", error);
    alert(error.message || "Unable to export report.");
  }
}

  return (
    <>
      <div className="dermai-stat-grid">
        <div className="dermai-stat-card">
          <span>Submitted images</span>
          <strong>{history.length}</strong>
          <FileImage />
        </div>
        <div className="dermai-stat-card">
          <span>Analysis results</span>
          <strong>{history.filter((item) => item.result).length}</strong>
          <Activity />
        </div>
        <div className="dermai-stat-card">
          <span>Current case</span>
          <strong>{caseInfo.caseId ? "Created" : "Not created"}</strong>
          <CheckCircle2 />
        </div>
      </div>

      <section className="dermai-panel derm-ai-case-panel">
        <div className="dermai-panel-heading">
          <div>
            <h2>Case Management</h2>
            <p>Create a case and record details related to the skin image.</p>
          </div>
          <ClipboardList />
        </div>

        <div className="dermai-form-grid">
          <label className="dermai-field">
            Case ID
            <input
              value={caseInfo.caseId || "Create a case first"}
              readOnly
            />
          </label>

          <label className="dermai-field">
            Image ID
            <input
              value={caseInfo.imageId || "Generated after image selection"}
              readOnly
            />
          </label>

          <label className="dermai-field">
            Image capture date
            <input
              type="date"
              value={caseInfo.captureDate}
              onChange={(event) => updateCase("captureDate", event.target.value)}
            />
          </label>

          <label className="dermai-field">
            Body location
            <select
              value={caseInfo.bodyLocation}
              onChange={(event) => updateCase("bodyLocation", event.target.value)}
            >
              <option value="">Select body location</option>
              <option value="Face">Face</option>
              <option value="Scalp">Scalp</option>
              <option value="Neck">Neck</option>
              <option value="Arm">Arm</option>
              <option value="Hand">Hand</option>
              <option value="Leg">Leg</option>
              <option value="Foot">Foot</option>
              <option value="Back">Back</option>
              <option value="Chest">Chest</option>
              <option value="Other">Other</option>
              <option value="Prefer not to say">Prefer not to say</option>
            </select>
          </label>

          <label className="dermai-field">
            Image source
            <select
              value={caseInfo.imageSource}
              onChange={(event) => updateCase("imageSource", event.target.value)}
            >
              <option value="Gallery">Gallery</option>
              <option value="Camera">Camera</option>
            </select>
          </label>

          <label className="dermai-field">
            Analysis status
            <input value={caseInfo.status} readOnly />
          </label>

          <label className="dermai-field">
            Model version
            <input value={caseInfo.modelVersion} readOnly />
          </label>

          <label className="dermai-field">
            Prediction result
            <input value={caseInfo.prediction} readOnly />
          </label>
        </div>

        <label className="dermai-field derm-ai-notes-field">
          Clinical notes
          <textarea
            rows={4}
            value={clinicalNote}
            onChange={(event) => setClinicalNote(event.target.value)}
            placeholder="Add observations or notes for this case..."
          />
        </label>

        <div className="dermai-upload-actions">
          <button
            type="button"
            className="dermai-button derm-ai-button-light"
            onClick={createCase}
          >
            <ClipboardList size={17} /> Create new case
          </button>
        </div>
        <p className="dermai-small-note">
  Case information and clinical notes are currently held in this page.
  Image predictions are processed by the DermAI backend model and saved
  with the analysis history.
</p>
      </section>

      <div className="dermai-dashboard-grid">
        <section className="dermai-panel">
          <div className="dermai-panel-heading">
            <div>
              <h2>New skin image</h2>
              <p>
                Use a clear, well-lit photo. Avoid including your face or
                identifying details.
              </p>
            </div>
            <Camera />
          </div>

          <input
            ref={cameraRef}
            className="dermai-hidden-input"
            type="file"
            accept="image/*"
            capture="environment"
            onChange={(event) => chooseImage(event, "Camera")}
          />

          <input
            ref={galleryRef}
            className="dermai-hidden-input"
            type="file"
            accept="image/*"
            onChange={(event) => chooseImage(event, "Gallery")}
          />



{cameraOpen && (
  <div className="dermai-camera-preview">
    <video
      ref={videoRef}
      autoPlay
      playsInline
      muted
      className="dermai-camera-video"
    />

    <div className="dermai-camera-actions">
      <button
        type="button"
        className="dermai-button derm-ai-button-primary"
        onClick={capturePhoto}
      >
        <Camera size={17} /> Capture Photo
      </button>

      <button
        type="button"
        className="dermai-button derm-ai-button-light"
        onClick={stopCamera}
      >
        <X size={17} /> Cancel Camera
      </button>
    </div>
  </div>
)}
{cameraError && (
  <p className="dermai-image-error" role="alert">
    {cameraError}
  </p>
)}

{preview ? (
  <div className="dermai-image-preview">
    {cropMode ? (
      <>
        <div className="dermai-cropper-container">
          <Cropper
            image={preview}
            crop={crop}
            zoom={zoom}
            rotation={rotation}
            onCropChange={setCrop}
            onZoomChange={setZoom}
            onCropComplete={(_, croppedAreaPixels) =>
              setCroppedAreaPixels(croppedAreaPixels)
            }
          />
        </div>

        <div className="dermai-crop-controls">
          <label>Zoom: {zoom.toFixed(1)}x</label>

          <input
            type="range"
            min={1}
            max={3}
            step={0.1}
            value={zoom}
            onChange={(event) =>
              setZoom(Number(event.target.value))
            }
          />

          <div className="dermai-crop-actions">
            <button
              type="button"
              className="dermai-button derm-ai-button-light"
              onClick={() => {
                setCropMode(false);
                setCropError("");
                setCrop({ x: 0, y: 0 });
                setZoom(1);
                setRotation(0);
                setCroppedAreaPixels(null);
              }}
            >
              Cancel
            </button>

            <button
              type="button"
              className="dermai-button derm-ai-button-light"
              onClick={() => setRotation((current) => current - 90)}
            >
              Rotate Left
            </button>

            <button
              type="button"
              className="dermai-button derm-ai-button-light"
              onClick={() => setRotation((current) => current + 90)}
            >
              Rotate Right
            </button>

            <button
              type="button"
              className="dermai-button derm-ai-button-primary"
              onClick={applyCrop}
            >
              Apply Crop
            </button>
          </div>

          {cropError && (
            <p className="dermai-image-error">{cropError}</p>
          )}
        </div>
      </>
    ) : (
      <>
        <img
          src={preview}
          alt="Selected skin image preview"
        />

        <button
          type="button"
          className="dermai-remove-image"
          onClick={() => {
            clearImage();
            updateCase("imageId", "");
            updateCase("status", "Draft");
          }}
          aria-label="Remove image"
        >
          <X size={18} />
        </button>

        <div className="dermai-image-name">
          {imageFile?.name}
        </div>

        <button
          type="button"
          className="dermai-button derm-ai-button-light"
          onClick={() => {
            setCropError("");
            setCropMode(true);
          }}
        >
          Crop and Rotate Image
        </button>
      </>
    )}
  </div>
) : !cameraOpen ? (
  <div className="dermai-upload-placeholder">
    <span><FileImage size={30} /></span>
    <strong>Choose a skin image</strong>
    <p>Browser-supported image · Up to 10 MB</p>
  </div>
) : null}
<div className="dermai-upload-actions">
  <button
    type="button"
    className="dermai-button derm-ai-button-light"
    onClick={startCamera}
  >
    <Camera size={17} /> Take Photo
  </button>

  <button
    type="button"
    className="dermai-button derm-ai-button-light"
    onClick={() => galleryRef.current?.click()}
  >
    <Upload size={17} /> Upload from Gallery
  </button>
</div>


          {imageFile && (
            <div className="dermai-small-note">
              <strong>Selected:</strong> {imageFile.name} ·{" "}
              {(imageFile.size / (1024 * 1024)).toFixed(2)} MB
            </div>
          )}



          <button
            type="button"
            className="dermai-button derm-ai-button-primary derm-ai-full"
            disabled={busy || !imageFile}
            onClick={uploadCaseImage}
          >
            {busy ? "Uploading..." : "Upload for analysis"}
            <Activity size={17} />
          </button>
          {analysisResult && (
  <button
    type="button"
    className="dermai-button derm-ai-button-light derm-ai-full"
    onClick={() => setShowResults((previous) => !previous)}
  >
    {showResults ? "Hide Results" : "View Results"}
    <Activity size={17} />
  </button>
)}

{analysisResult && showResults && (
  <section className="dermai-panel derm-ai-results-panel">
    <h2>Detailed Analysis</h2>

{/* MODULE 17: NOTIFICATION & ALERT SYSTEM */}
{analysisResult.notifications?.length > 0 && (
  <div className="dermai-info-card">
    <div>
      <h3>Notifications & Alerts</h3>

      {analysisResult.notifications.map((notification) => (
        <div
          key={notification.notification_id}
          style={{
            borderBottom: "1px solid #dce8e8",
            padding: "12px 0"
          }}
        >
          <strong>{notification.title}</strong>

          <p>{notification.message}</p>

          <p>
            <strong>Alert level:</strong>{" "}
            {notification.alert_level}
          </p>

          <small>
            {new Date(notification.created_at).toLocaleString()}
          </small>
        </div>
      ))}
    </div>
  </div>
)}

    <h3>Prediction Result</h3>
    <p>
      <strong>Predicted category:</strong>{" "}
      {analysisResult.predicted_class || "Not available"}
    </p>
    <p>
      <strong>Confidence score:</strong>{" "}
      {analysisResult.confidence ?? "Not available"}%
    </p>

    <h3>Classification Scores</h3>
    {Object.entries(analysisResult.probabilities || {}).map(
      ([disease, score]) => (
        <div key={disease} style={{ marginBottom: "10px" }}>
          <div style={{
            display: "flex",
            justifyContent: "space-between"
          }}>
            <strong>{disease}</strong>
            <span>{Number(score).toFixed(2)}%</span>
          </div>
          <div style={{
            height: "9px",
            background: "#e5eeee",
            borderRadius: "8px",
            overflow: "hidden"
          }}>
            <div style={{
              width: `${Math.min(100, Math.max(0, Number(score) || 0))}%`,
              height: "100%",
              background: "#0F4C5C"
            }} />
          </div>
        </div>
      )
    )}

    <h3>Top 3 Predictions</h3>
    {analysisResult.top_predictions?.length ? (
      <ol>
        {analysisResult.top_predictions.map((item, index) => (
          <li key={index}>
            {item.disease} — {item.probability}%
          </li>
        ))}
      </ol>
    ) : (
      <p>Top predictions are unavailable.</p>
    )}

    {/* MODULE 9: EXPLAINABLE AI - GRAD-CAM */}
    <h3>AI Explainability – Grad-CAM</h3>

    {analysisResult.explainability_visualization?.gradcam_overlay ? (
      <div className="dermai-info-card">
        <h4>AI Attention Map</h4>

        <p>
          The highlighted regions show areas of the skin image
          that influenced the AI prediction.
        </p>

        <img
          src={analysisResult.explainability_visualization.gradcam_overlay}
          alt="Grad-CAM visualization highlighting image regions influencing the AI prediction"
          style={{
            width: "100%",
            maxWidth: "250px",
            height: "auto",
            borderRadius: "10px",
            display: "block",
            margin: "15px auto"
          }}
        />

        <p className="dermai-small-note">
          {analysisResult.explainability_visualization.description ||
            "Grad-CAM highlights image regions that influenced the AI prediction. It does not establish clinical correctness."}
        </p>
      </div>
    ) : (
      <p>Grad-CAM visualization is unavailable for this analysis.</p>
    )}

    <h3>Image Quality Assessment</h3>
    <p>
      <strong>Quality:</strong>{" "}
      {analysisResult.image_validation?.quality_status || "Unavailable"}
    </p>
    <p>
      <strong>Suitable for analysis:</strong>{" "}
      {analysisResult.image_validation?.suitable_for_analysis === true
        ? "Yes"
        : analysisResult.image_validation?.suitable_for_analysis === false
        ? "No"
        : "Unavailable"}
    </p>

    <h4>Quality Measurements</h4>
    {Object.entries({
      ...(analysisResult.image_validation?.metrics || {}),
      ...(analysisResult.image_validation?.quality || {})
    }).map(([name, value]) => (
      <p key={name}>
        <strong>{name.replaceAll("_", " ")}:</strong>{" "}
        {typeof value === "object" ? JSON.stringify(value) : String(value)}
      </p>
    ))}

    {analysisResult.image_validation?.warnings?.length > 0 && (
      <>
        <h4>Quality Warnings</h4>
        <ul>
          {analysisResult.image_validation.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      </>
    )}

    <h3>Lesion Detection</h3>
    <p>
      <strong>Candidate regions detected:</strong>{" "}
      {analysisResult.lesion_detection?.lesion_count ?? "Unavailable"}
    </p>
    <p>
      Candidate regions are algorithm-generated suggestions, not confirmed
      individual lesions.
    </p>

    {analysisResult.lesion_detection?.candidate_regions?.length > 0 && (
      <div>
        <h4>Detected Candidate Regions</h4>
        <ol>
          {analysisResult.lesion_detection.candidate_regions
            .slice(0, 10)
            .map((region, index) => (
              <li key={index}>
                X: {region.x}, Y: {region.y}, Width: {region.width},
                Height: {region.height}, Area: {region.area}
              </li>
            ))}
        </ol>
      </div>
    )}

    {analysisResult.lesion_detection?.localized_image && (
      <div>
        <h4>Localized Lesion Image</h4>
        <img
          src={analysisResult.lesion_detection.localized_image}
          alt="Localized candidate lesion regions"
          style={{
            width: "100%",
            maxWidth: "400px",
            height: "auto",
            borderRadius: "10px"
          }}
        />
      </div>
    )}

    {/* MODULE 8: SKIN DISEASE SEVERITY & RISK ASSESSMENT */}
    <h3>Skin Disease Severity & Risk Assessment</h3>

    {analysisResult.risk_assessment ? (
      <>
        <div className="dermai-info-card">
          <div>
            <h4>Assessment Status</h4>
            <p>
              <strong>Module:</strong>{" "}
              {analysisResult.risk_assessment.module || "Risk Assessment"}
            </p>
            <p>
              <strong>Predicted condition:</strong>{" "}
              {analysisResult.risk_assessment.predicted_condition || "Unavailable"}
            </p>
            <p>
              <strong>Risk category:</strong>{" "}
              {analysisResult.risk_assessment.risk_assessment?.category ||
                "Not established"}
            </p>
            <p>
              <strong>Status:</strong>{" "}
              {analysisResult.risk_assessment.risk_assessment?.status ||
                "Unavailable"}
            </p>
            <p>
              <strong>Reason:</strong>{" "}
              {analysisResult.risk_assessment.risk_assessment?.reason ||
                "No reason provided."}
            </p>
          </div>
        </div>

        <h4>Model Confidence Information</h4>
        <p>
          <strong>Score:</strong>{" "}
          {analysisResult.risk_assessment.model_confidence?.score ?? "Unavailable"}
          {analysisResult.risk_assessment.model_confidence?.unit === "percent"
            ? "%"
            : ""}
        </p>
        <p>
          {analysisResult.risk_assessment.model_confidence?.interpretation ||
            "This score should not be interpreted as a clinical risk measurement."}
        </p>

        <h4>Image Quality Summary</h4>
        <p>
          <strong>Status:</strong>{" "}
          {analysisResult.risk_assessment.image_quality?.status || "Unavailable"}
        </p>
        <p>
          <strong>Suitable for analysis:</strong>{" "}
          {analysisResult.risk_assessment.image_quality?.suitable_for_analysis === true
            ? "Yes"
            : analysisResult.risk_assessment.image_quality?.suitable_for_analysis === false
            ? "No"
            : "Unavailable"}
        </p>

        <h4>Lesion Characteristics</h4>
        <p>
          <strong>Detected candidate regions:</strong>{" "}
          {analysisResult.risk_assessment.lesion_characteristics?.detected_candidate_count ??
            "Unavailable"}
        </p>
        <p>
          <strong>Candidate region count:</strong>{" "}
          {analysisResult.risk_assessment.lesion_characteristics?.candidate_region_count ??
            "Unavailable"}
        </p>
        <p>
          {analysisResult.risk_assessment.lesion_characteristics?.interpretation || ""}
        </p>

        <h4>Historical Analysis</h4>
        <p>
          <strong>Previous analyses:</strong>{" "}
          {analysisResult.risk_assessment.historical_analysis?.previous_analysis_count ?? 0}
        </p>
        <p>
          <strong>Most recent previous prediction:</strong>{" "}
          {analysisResult.risk_assessment.historical_analysis?.most_recent_previous_prediction ||
            "No previous prediction available"}
        </p>
        <p>
          {analysisResult.risk_assessment.historical_analysis?.interpretation || ""}
        </p>

        <h4>Recommendation</h4>
        <p>
          {analysisResult.risk_assessment.recommendation ||
            "Consult a qualified dermatologist for professional assessment."}
        </p>

        <p className="dermai-small-note">
          {analysisResult.risk_assessment.medical_disclaimer ||
            "This research-support output is not a medical diagnosis."}
        </p>
      </>
    ) : (
      <p>Risk assessment information was not returned by the backend.</p>
    )}

    <p className="dermai-small-note">
      These are experimental AI-assisted results, not a medical diagnosis.
      Model scores are not clinically calibrated probabilities. Consult a
      qualified dermatologist for medical assessment.
    </p>

  </section>
)}

          <p className="dermai-small-note">

</p>
        </section>

        <section className="dermai-panel">
          <div className="dermai-panel-heading">
            <div>
              <h2>Analysis history</h2>
              <p>Review previous image submissions and compare available results.</p>
            </div>
            <ClipboardList />
          </div>

          {history.length ? (
            <div className="dermai-history-list">
              {history.map((item) => (
  <article
    key={item.id}
    className="dermai-history-item"
  >
{(item.imageUrl || item.preview) && (
  <img
    src={item.imageUrl || item.preview}
    alt={`Uploaded skin image: ${item.name}`}
    className="dermai-history-image"
    onError={(e) => {
      console.error("Could not load saved image:", e.currentTarget.src);
      e.currentTarget.style.display = "none";
    }}
  />
)}

                  <div>
                    <strong>{item.name || item.filename || "Skin image"}</strong>
                    <small>{item.date || item.uploaded_at || "Unknown date"}</small>
                    <span className="dermai-history-status">
                      {item.status || "pending_model"}
                    </span>
                    <small>
                      Prediction: {item.result || item.prediction || "Pending"}
                    </small>
                    <div className="dermai-export-buttons">
    <button
      type="button"
      onClick={() => exportSavedReport(item, "pdf")}
    >
      PDF
    </button>

    <button
      type="button"
      onClick={() => exportSavedReport(item, "csv")}
    >
      CSV
    </button>

    <button
      type="button"
      onClick={() => exportSavedReport(item, "json")}
    >
      JSON
    </button>
  </div>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="dermai-empty-state">
              <ClipboardList size={28} />
              <strong>No analysis history yet</strong>
              <p>When you submit an image, it will appear here.</p>
            </div>
          )}

          <p className="dermai-small-note">

          </p>
        </section>
      </div>

    </>
  );
}

function AdminDashboard({ user }) {
  const [users, setUsers] = useState([]);
  const [analyses, setAnalyses] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [researchData, setResearchData] = useState({
  statistics: {},
  disease_distribution: [],
  monthly_trends: [],
  image_quality_distribution: [],
  analysis_status_distribution: []
});
  const [actionMessage, setActionMessage] = useState("");
const [platformHealth, setPlatformHealth] = useState("Checking...");
const predictionStats = analyses.reduce((stats, item) => {
  const prediction = item.prediction || "Unknown";
  const disease = prediction.split(" (")[0];

  stats[disease] = (stats[disease] || 0) + 1;

  return stats;
}, {});
const [selectedPatientId, setSelectedPatientId] = useState("");
const [selectedDermatologistId, setSelectedDermatologistId] = useState("");
  const adminFetch = async (path, options = {}) => {
    const headers = { ...(options.headers || {}) };
    if (user?.token) headers.Authorization = `Bearer ${user.token}`;
    const response = await fetch(`${API_BASE}${path}`, { ...options, headers });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
    return data;
  };
const checkPlatformHealth = async () => {
  try {
    const response = await fetch(`${API_BASE}/`);

    setPlatformHealth(
      response.ok ? "Online" : "Unavailable"
    );
  } catch (err) {
    setPlatformHealth("Offline");
  }
};
  const refresh = async () => {
    checkPlatformHealth();
    setLoading(true);
    setError("");
    try {
      const [userData, analysisData, logData] = await Promise.all([
        adminFetch("/api/admin/users"),
        adminFetch("/api/admin/analyses"),
        adminFetch("/api/admin/audit-logs")
      ]);
      setUsers(userData.users || []);
      setAnalyses(analysisData.analyses || []);
      setAuditLogs(logData.audit_logs || []);
    } catch (err) {
      setError(`${err.message}. The matching protected admin API endpoints must be implemented in FastAPI before this section can load real data.`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { refresh(); }, []);

  const updateUser = async (id, changes) => {
    setActionMessage("");
    try {
      await adminFetch(`/api/admin/users/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(changes)
      });
      setActionMessage("User updated.");
      await refresh();
    } catch (err) {
      setActionMessage(`Could not update user: ${err.message}`);
    }
  };
const assignPatient = async () => {
  setActionMessage("");

  if (!selectedPatientId || !selectedDermatologistId) {
    setActionMessage("Please select both a patient and a dermatologist.");
    return;
  }

  try {
    await adminFetch("/api/admin/patient-assignments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: Number(selectedPatientId),
        dermatologist_id: Number(selectedDermatologistId)
      })
    });

    setActionMessage("Patient assigned successfully.");
    setSelectedPatientId("");
    setSelectedDermatologistId("");
  } catch (err) {
    setActionMessage(`Assignment failed: ${err.message}`);
  }
};
  return (
    <div className="dermai-admin-workspace">
      <div className="dermai-stat-grid">
        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><Users /></span>
          <div>
            <strong>{users.length}</strong>
            <p>Registered users</p>
          </div>
        </article>

        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><FileImage /></span>
          <div>
            <strong>{analyses.length}</strong>
            <p>Total analyses</p>
          </div>
        </article>

        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><Activity /></span>
          <div>
            <strong>
              {analyses.filter((item) => item.status === "completed").length}
            </strong>
            <p>Model usage (completed analyses)</p>
          </div>
        </article>

        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><ClipboardList /></span>
          <div>
            <strong>{auditLogs.length}</strong>
            <p>System activity</p>
          </div>
        </article>

        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><FlaskConical /></span>
          <div>
            <strong>{Object.keys(predictionStats).length}</strong>
            <p>Prediction categories</p>
          </div>
        </article>

        <article className="dermai-stat-card">
          <span className="dermai-feature-icon"><ShieldCheck /></span>
          <div>
            <strong>{platformHealth}</strong>
            <p>Platform health</p>
          </div>
        </article>
      </div>

      <div className="dermai-panel">
        <div className="dermai-dashboard-heading">
          <div><h2>Administration management</h2><p>Manage accounts, assign roles, and review recent activity.</p></div>
          <button type="button" className="dermai-button derm-ai-button-light" onClick={refresh}>Refresh</button>
        </div>
        {loading && <p>Loading administration data…</p>}
        {error && <div className="dermai-notice" role="alert">{error}</div>}
        {actionMessage && <p role="status">{actionMessage}</p>}
        {!loading && !error && (
          <>
            <h3>Registered users</h3>
            {users.length === 0 ? <p>No user accounts were returned.</p> : (
              <div className="dermai-table-wrap"><table className="dermai-admin-table">
                <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th><th>Actions</th></tr></thead>
                <tbody>{users.map((item) => {
                  const id = item.id ?? item.user_id ?? item.email;
                  return <tr key={id}>
                    <td>{item.name || "—"}</td><td>{item.email || "—"}</td>
                    <td><select aria-label={`Role for ${item.email}`} value={item.role || "patient"} onChange={(e) => updateUser(id, { role: e.target.value })}>
                      {ROLES.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
                    </select></td>
                    <td>{item.is_active === false || item.active === false ? "Disabled" : "Active"}</td>
                    <td><button type="button" className="dermai-button derm-ai-button-light" onClick={() => updateUser(id, { is_active: !(item.is_active ?? item.active ?? true) })}>{item.is_active === false || item.active === false ? "Enable" : "Disable"}</button></td>
                  </tr>;
                })}</tbody>
              </table></div>
            )}
            <h3>Assign patient to dermatologist</h3>

<div className="dermai-dashboard-heading">
  <select
    value={selectedPatientId}
    onChange={(e) => setSelectedPatientId(e.target.value)}
    aria-label="Select patient"
  >
    <option value="">Select patient</option>
    {users
      .filter((item) => item.role === "patient" && item.is_active !== false)
      .map((item) => (
        <option key={item.id} value={item.id}>
          {item.name} ({item.email})
        </option>
      ))}
  </select>

  <select
    value={selectedDermatologistId}
    onChange={(e) => setSelectedDermatologistId(e.target.value)}
    aria-label="Select dermatologist"
  >
    <option value="">Select dermatologist</option>
    {users
      .filter((item) => item.role === "dermatologist" && item.is_active !== false)
      .map((item) => (
        <option key={item.id} value={item.id}>
          {item.name} ({item.email})
        </option>
      ))}
  </select>

  <button
    type="button"
    className="dermai-button"
    onClick={assignPatient}
  >
    Assign patient
  </button>
</div>
            <h3>Recent cases</h3>
            {analyses.length === 0 ? <p>No cases were returned.</p> : (
              <div className="dermai-table-wrap"><table className="dermai-admin-table"><thead><tr><th>Case</th><th>User</th><th>File</th><th>Status</th><th>Submitted</th></tr></thead><tbody>
                {analyses.map((item, index) => <tr key={item.analysis_id ?? item.id ?? index}><td>{item.analysis_id ?? item.id ?? "—"}</td><td>{item.user_email ?? item.email ?? "—"}</td><td>{item.filename ?? "—"}</td><td>{item.status ?? "—"}</td><td>{item.uploaded_at ? new Date(item.uploaded_at).toLocaleString() : "—"}</td></tr>)}
              </tbody></table></div>
            )}
<h3>Prediction Statistics</h3>

{Object.keys(predictionStats).length === 0 ? (
  <p>No prediction statistics available yet.</p>
) : (
  <div className="dermai-table-wrap">
    <table className="dermai-admin-table">
      <thead>
        <tr>
          <th>Disease Category</th>
          <th>Total Predictions</th>
        </tr>
      </thead>

      <tbody>
        {Object.entries(predictionStats).map(([disease, count]) => (
          <tr key={disease}>
            <td>{disease}</td>
            <td>{count}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
)}
            <h3>Audit log</h3>

{auditLogs.length === 0 ? (
  <p>No audit events were returned.</p>
) : (
  <ul>
    {auditLogs.map((item, index) => (
      <li key={item.id ?? index}>
        {item.created_at
          ? new Date(item.created_at).toLocaleString()
          : "Time unavailable"}
        {" — "}
        {item.actor_email || item.user_email || "System"}
        {": "}
        {item.action || item.event || "Activity"}
        {" "}
        {typeof item.details === "object" && item.details !== null
          ? JSON.stringify(item.details)
          : item.details || ""}
      </li>
    ))}
  </ul>
)}

          </>
        )}
      </div>
    </div>
  );
}


function RoleDashboard({ role, user }) {
  console.log("Current dashboard role:", role);
console.log("Logged-in user role:", user?.role);
  const [dashboard, setDashboard] = useState({
    patients: [],
    analyses: [],
    statistics: {}
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
const [researchData, setResearchData] = useState({
  statistics: {},
  disease_distribution: [],
  monthly_trends: [],
  image_quality_distribution: [],
  analysis_status_distribution: []
});
const [mlData, setMlData] = useState({
  statistics: {},
  prediction_distribution: [],
  model_usage: [],
  inference_trends: [],
  recent_inferences: []
});
  useEffect(() => {
    if (role !== "dermatologist") return;

    const loadDashboard = async () => {
      setLoading(true);
      setError("");

      try {
        const response = await fetch(
          `${API_BASE}/api/dermatologist/dashboard`,
          {
            headers: {
              Authorization: `Bearer ${user?.token}`
            }
          }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data.detail || "Unable to load dermatologist dashboard."
          );
        }

        setDashboard(data);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

    loadDashboard();
  }, [role, user?.token]);
useEffect(() => {
  if (role !== "researcher") return;

  const loadResearchDashboard = async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_BASE}/api/researcher/dashboard`,
        {
          headers: {
            Authorization: `Bearer ${user?.token}`
          }
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to load Medical Researcher Dashboard."
        );
      }

      setResearchData(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  loadResearchDashboard();
}, [role, user?.token]);
useEffect(() => {
  if (role !== "ml_engineer") return;

  const loadMlDashboard = async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_BASE}/api/ml-engineer/dashboard`,
        {
          headers: {
            Authorization: `Bearer ${user?.token}`
          }
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to load ML Engineer Dashboard."
        );
      }

      setMlData(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  loadMlDashboard();
}, [role, user?.token]);
  if (role === "dermatologist") {
    const patients = dashboard.patients || [];
    const analyses = dashboard.analyses || [];

    const predictionStats = analyses.reduce((stats, item) => {
      const disease =
        item.predicted_condition ||
        (item.prediction || "Unknown").split(" (")[0];

      stats[disease] = (stats[disease] || 0) + 1;
      return stats;
    }, {});

    const highRiskCount = analyses.filter(
      item =>
        (item.risk_category || "").toLowerCase() === "high risk"
    ).length;

    const totalCases = analyses.length;

    return (
      <div className="dermai-admin-workspace">
        <div className="dermai-panel derm-ai-role-welcome">
          <span className="dermai-feature-icon">
            <Stethoscope size={25} />
          </span>
          <div>
            <h2>Dermatologist Dashboard</h2>
            <p>
              Clinical review workspace for your assigned patients.
            </p>
          </div>
        </div>

        {loading && (
          <div className="dermai-notice">
            Loading assigned patient information...
          </div>
        )}

        {error && (
          <div className="dermai-notice derm-ai-error">
            {error}
          </div>
        )}

        <div className="dermai-stat-grid">
          <article className="dermai-stat-card">
            <span className="dermai-feature-icon"><Users /></span>
            <div>
              <strong>{patients.length}</strong>
              <p>Assigned patients</p>
            </div>
          </article>

          <article className="dermai-stat-card">
            <span className="dermai-feature-icon"><FileImage /></span>
            <div>
              <strong>{totalCases}</strong>
              <p>Total cases</p>
            </div>
          </article>

          <article className="dermai-stat-card">
            <span className="dermai-feature-icon"><ClipboardList /></span>
            <div>
              <strong>
                {dashboard.statistics?.completed_analyses || 0}
              </strong>
              <p>Completed analyses</p>
            </div>
          </article>

          <article className="dermai-stat-card">
            <span className="dermai-feature-icon"><Activity /></span>
            <div>
              <strong>{highRiskCount}</strong>
              <p>AI high-risk flags</p>
            </div>
          </article>
        </div>

        <div className="dermai-panel">
          <div className="dermai-dashboard-heading">
            <div>
              <h2>Disease Distribution</h2>
              <p>AI-predicted conditions in assigned patient cases.</p>
            </div>
          </div>

          {Object.keys(predictionStats).length === 0 ? (
            <p>No prediction records available yet.</p>
          ) : (
            <div className="dermai-role-dashboard-cards">
              {Object.entries(predictionStats).map(
                ([disease, count]) => (
                  <article key={disease}>
                    <h3>{disease}</h3>
                    <h2>{count}</h2>
                    <p>Predicted cases</p>
                  </article>
                )
              )}
            </div>
          )}
        </div>

        <div className="dermai-panel">
          <div className="dermai-dashboard-heading">
            <div>
              <h2>Assigned Patients</h2>
              <p>Only patients assigned to your account.</p>
            </div>
          </div>

          {patients.length === 0 ? (
            <p>No patients have been assigned to you yet.</p>
          ) : (
            <div className="dermai-history-list">
              {patients.map(patient => (
                <article
                  className="dermai-history-item"
                  key={patient.patient_id}
                >
                  <div>
                    <h3>{patient.patient_name}</h3>
                    <p>{patient.patient_email}</p>
                    <small>
                      Assigned:{" "}
                      {patient.assigned_at
                        ? new Date(
                            patient.assigned_at
                          ).toLocaleDateString()
                        : "Not available"}
                    </small>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>

        <div className="dermai-panel">
          <div className="dermai-dashboard-heading">
            <div>
              <h2>Clinical Review Queue</h2>
              <p>Analysis records belonging to assigned patients.</p>
            </div>
          </div>

          {analyses.length === 0 ? (
            <p>No analysis cases are available.</p>
          ) : (
            <div className="dermai-history-list">
              {analyses.map(item => (
                <article
                  className="dermai-history-item"
                  key={item.analysis_id}
                >
                  <div>
                    <h3>Case #{item.analysis_id}</h3>
                    <p>Patient: {item.patient_name}</p>
                    <p>Condition: {item.predicted_condition || item.prediction || "Not available"}</p>
                    <p>
                      Confidence:{" "}
                      {item.confidence_score != null
                        ? `${Number(item.confidence_score).toFixed(2)}%`
                        : "Not available"}
                    </p>
                    <p>Risk: {item.risk_category || "Not recorded"}</p>
                    <p>
                      Image quality:{" "}
                      {item.image_quality_status || "Not recorded"}
                    </p>
                    <p>Status: {item.status}</p>
                    <small>
                      {item.uploaded_at
                        ? new Date(
                            item.uploaded_at
                          ).toLocaleString()
                        : "Date unavailable"}
                    </small>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  }
if (role === "researcher") {
  const stats = researchData.statistics || {};

  return (
    <div className="dermai-role-dashboard">

      <div className="dermai-panel">
        <div className="dermai-dashboard-heading">
          <FlaskConical size={28} />
          <div>
            <h2>Medical Researcher Dashboard</h2>
            <p>
              Research insights and aggregated analysis statistics
            </p>
          </div>
        </div>
      </div>

      {loading && (
        <div className="dermai-notice">
          Loading researcher dashboard...
        </div>
      )}

      {error && (
        <div className="dermai-notice derm-ai-error">
          {error}
        </div>
      )}

      <div className="dermai-stat-grid">

        <div className="dermai-stat-card">
          <h3>Total Analyses</h3>
          <p>{stats.total_analyses ?? 0}</p>
        </div>

        <div className="dermai-stat-card">
          <h3>Patients Represented</h3>
          <p>{stats.patients_represented ?? 0}</p>
        </div>

        <div className="dermai-stat-card">
          <h3>Disease Categories</h3>
          <p>{stats.disease_categories ?? 0}</p>
        </div>

        <div className="dermai-stat-card">
          <h3>Completed Analyses</h3>
          <p>{stats.completed_analyses ?? 0}</p>
        </div>
      </div>
      <div className="dermai-panel">
        <h2>Disease Distribution</h2>
        <p>Distribution of predicted disease categories across analyses.</p>

        {researchData.disease_distribution?.length > 0 ? (
          researchData.disease_distribution.map((item) => {
            const maxCount = Math.max(
              ...researchData.disease_distribution.map(
                (entry) => entry.count
              ),
              1
            );

            return (
              <div key={item.condition} style={{ marginBottom: "18px" }}>
                <div style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: "6px"
                }}>
                  <strong>{item.condition}</strong>
                  <span>{item.count}</span>
                </div>

                <div style={{
                  background: "#e5eeee",
                  height: "12px",
                  borderRadius: "10px",
                  overflow: "hidden"
                }}>
                  <div style={{
                    width: `${(item.count / maxCount) * 100}%`,
                    height: "100%",
                    background: "#0d9488",
                    borderRadius: "10px"
                  }} />
                </div>
              </div>
            );
          })
        ) : (
          <p>No disease distribution data available yet.</p>
        )}
      </div>
            <div className="dermai-panel">
        <h2>Monthly Analysis Trends</h2>
        <p>Number of analyses recorded each month.</p>

        {researchData.monthly_trends?.length > 0 ? (
          researchData.monthly_trends.map((item) => {
            const maxCount = Math.max(
              ...researchData.monthly_trends.map(
                (entry) => entry.count
              ),
              1
            );

            return (
              <div key={item.month} style={{ marginBottom: "18px" }}>
                <div style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: "6px"
                }}>
                  <strong>{item.month}</strong>
                  <span>{item.count}</span>
                </div>

                <div style={{
                  background: "#e5eeee",
                  height: "12px",
                  borderRadius: "10px",
                  overflow: "hidden"
                }}>
                  <div style={{
                    width: `${(item.count / maxCount) * 100}%`,
                    height: "100%",
                    background: "#0d9488",
                    borderRadius: "10px"
                  }} />
                </div>
              </div>
            );
          })
        ) : (
          <p>No monthly analysis data available yet.</p>
        )}
      </div>

      <div className="dermai-panel">
        <h2>Image Quality Distribution</h2>
        <p>Overview of image quality statuses across submitted analyses.</p>

        {researchData.image_quality_distribution?.length > 0 ? (
          researchData.image_quality_distribution.map((item) => {
            const maxCount = Math.max(
              ...researchData.image_quality_distribution.map(
                (entry) => entry.count
              ),
              1
            );

            return (
              <div key={item.status} style={{ marginBottom: "18px" }}>
                <div style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: "6px"
                }}>
                  <strong>{item.status}</strong>
                  <span>{item.count}</span>
                </div>

                <div style={{
                  background: "#e5eeee",
                  height: "12px",
                  borderRadius: "10px",
                  overflow: "hidden"
                }}>
                  <div style={{
                    width: `${(item.count / maxCount) * 100}%`,
                    height: "100%",
                    background: "#0d9488",
                    borderRadius: "10px"
                  }} />
                </div>
              </div>
            );
          })
        ) : (
          <p>No image quality data available yet.</p>
        )}
      </div>
      <div className="dermai-panel">
        <h2>Analysis Status Distribution</h2>
        <p>Overview of analysis processing statuses.</p>

        {researchData.analysis_status_distribution?.length > 0 ? (
          researchData.analysis_status_distribution.map((item) => {
            const maxCount = Math.max(
              ...researchData.analysis_status_distribution.map(
                (entry) => entry.count
              ),
              1
            );

            return (
              <div key={item.status} style={{ marginBottom: "18px" }}>
                <div style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: "6px"
                }}>
                  <strong>{item.status}</strong>
                  <span>{item.count}</span>
                </div>

                <div style={{
                  background: "#e5eeee",
                  height: "12px",
                  borderRadius: "10px",
                  overflow: "hidden"
                }}>
                  <div style={{
                    width: `${(item.count / maxCount) * 100}%`,
                    height: "100%",
                    background: "#0d9488",
                    borderRadius: "10px"
                  }} />
                </div>
              </div>
            );
          })
        ) : (
          <p>No analysis status data available yet.</p>
        )}
      </div>
    </div>
  );
}
if (role === "ml_engineer") {
  return (
    <div className="dermai-dashboard">
      <h2>ML Engineer Dashboard</h2>
      <p>Model inference monitoring and development insights</p>

      {loading && <p>Loading ML Engineer Dashboard...</p>}

      {error && (
        <div className="dermai-notice derm ai-error">
          {error}
        </div>
      )}

      {!loading && !error && (
        <>
          <div className="dermai-dashboard-grid">
            <div className="dermai-card">
              <h3>Total Inferences</h3>
              <h2>{mlData.statistics?.total_inferences ?? 0}</h2>
            </div>

            <div className="dermai-card">
              <h3>Successful Inferences</h3>
              <h2>{mlData.statistics?.successful_inferences ?? 0}</h2>
            </div>

            <div className="dermai-card">
              <h3>Failed Inferences</h3>
              <h2>{mlData.statistics?.failed_inferences ?? 0}</h2>
            </div>

            <div className="dermai-card">
              <h3>Model Versions Used</h3>
              <h2>{mlData.statistics?.model_versions_used ?? 0}</h2>
            </div>
          </div>

          <section className="dermai-card">
            <h3>Prediction Distribution</h3>
            {mlData.prediction_distribution?.length ? (
              mlData.prediction_distribution.map((item) => (
                <p key={item.condition}>
                  {item.condition}: <strong>{item.count}</strong>
                </p>
              ))
            ) : (
              <p>No prediction data available.</p>
            )}
          </section>

          <section className="dermai-card">
            <h3>Model Usage</h3>
            {mlData.model_usage?.length ? (
              mlData.model_usage.map((item) => (
                <p key={item.model_version}>
                  {item.model_version}: <strong>{item.count}</strong>
                </p>
              ))
            ) : (
              <p>No model usage data available.</p>
            )}
          </section>

          <section className="dermai-card">
            <h3>Monthly Inference Trends</h3>
            {mlData.inference_trends?.length ? (
              mlData.inference_trends.map((item) => (
                <p key={item.month}>
                  {item.month}: <strong>{item.count}</strong>
                </p>
              ))
            ) : (
              <p>No monthly trend data available.</p>
            )}
          </section>

          <section className="dermai-card">
            <h3>Recent Inferences</h3>

            {mlData.recent_inferences?.length ? (
              <div className="dermai-table-wrapper">
                <table className="dermai-table">
                  <thead>
                    <tr>
                      <th>Case ID</th>
                      <th>Date</th>
                      <th>Status</th>
                      <th>Prediction</th>
                      <th>Model Version</th>
                    </tr>
                  </thead>

                  <tbody>
                    {mlData.recent_inferences.map((item) => (
                      <tr key={item.case_id}>
                        <td>{item.case_id}</td>
                        <td>
                          {item.date
                            ? new Date(item.date).toLocaleDateString()
                            : "N/A"}
                        </td>
                        <td>{item.status || "N/A"}</td>
                        <td>{item.prediction}</td>
                        <td>{item.model_version}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p>No recent inference records available.</p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
  const details = {
    ml_engineer: {
      title: "Model development workspace",
      icon: Activity,
      text: "This space can later host model versions, evaluation metrics, and dataset documentation.",
      cards: [
        "Model evaluation",
        "Dataset documentation",
        "Experiment tracking"
      ]
    },
    researcher: {
      title: "Research workspace",
      icon: FlaskConical,
      text: "Research tools can be added for approved studies and publication workflows.",
      cards: [
        "Research projects",
        "Study documentation",
        "Publication tracking"
      ]
    }
  }[role] || {
    title: "Your workspace",
    icon: Users,
    text: "Your role-specific tools will appear here.",
    cards: ["Profile", "Activity", "Resources"]
  };

  const Icon = details.icon;

  return (
    <>
      <div className="dermai-panel derm-ai-role-welcome">
        <span className="dermai-feature-icon">
          <Icon size={25} />
        </span>
        <div>
          <h2>{details.title}</h2>
          <p>{details.text}</p>
        </div>
      </div>

      <div className="dermai-role-dashboard-cards">
        {details.cards.map((card, index) => (
          <article key={card}>
            <span className="dermai-feature-icon">
              {index === 0 ? (
                <ShieldCheck />
              ) : index === 1 ? (
                <ClipboardList />
              ) : (
                <Activity />
              )}
            </span>
            <h3>{card}</h3>
            <p>Planned workspace feature</p>
          </article>
        ))}
      </div>
    </>
  );
}