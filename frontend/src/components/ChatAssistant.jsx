import { useEffect, useRef, useState } from "react";

const roleNames = {
  patient: "Patient",
  clinician: "Clinician",
  researcher: "Researcher",
  data_scientist: "Data Scientist",
  administrator: "Administrator",
};

const guidance = [
  {
    keys: ["register", "account", "sign up", "login", "log in", "password"],
    text: "Choose Register to create a patient account, then use your email and password to sign in. Administrator-managed accounts can receive other roles. If sign-in fails, check the email and password and try again; account access is controlled by the application.",
    page: "profile",
  },
  {
    keys: ["upload", "image", "photo", "picture", "camera", "gallery", "requirements", "quality", "blur", "lighting"],
    text: "Choose a JPG, PNG, or WebP image. DermAI checks file validity, dimensions, brightness, contrast, glare, and sharpness. These are technical heuristics, not a medical assessment. Prefer a focused, well-lit image and review the warnings before continuing.",
    page: "analysis",
  },
  {
    keys: ["preprocess", "crop", "rotate", "prepare", "enhance", "processing"],
    text: "Open Image Preprocessing, select or capture an image, then review the preview. You can rotate, crop, and inspect optional processing previews. Adjustments are previewed before confirmation; optional enhancement is not the classifier's canonical input.",
    page: "analysis",
  },
  {
    keys: ["prediction", "analy", "result", "score", "confidence", "class", "diagnos"],
    text: "When a compatible model checkpoint is configured, the analysis can show supported class scores and a model version. Scores are uncalibrated research outputs, not medical probabilities or a diagnosis. A qualified healthcare professional should assess health concerns; DermAI does not recommend treatment.",
    page: "history",
  },
  {
    keys: ["grad-cam", "grad cam", "activation", "heatmap"],
    text: "Grad-CAM, when available for a saved analysis, is a qualitative visualization of model activation. It does not prove that a prediction is correct and is not a lesion boundary.",
    page: "history",
  },
  {
    keys: ["segment", "segmentation", "mask", "roi", "localization", "localisation"],
    text: "DermAI can show experimental localization or segmentation proposals. No validated DermAI segmentation checkpoint or annotation-backed accuracy result is documented, so treat these previews as experimental rather than confirmed lesion borders.",
    page: "cases",
  },
  {
    keys: ["history", "previous", "case", "report", "download", "pdf", "csv"],
    text: "Open Cases for case details and saved analyses. Prediction History summarizes saved analysis records; detailed images and analysis information stay in Case Details. Available case reports export saved data as JSON, CSV, or PDF and do not rerun a model.",
    page: "history",
  },
  {
    keys: ["notification", "follow-up", "follow up", "reminder", "alert"],
    text: "The in-app inbox shows supported saved workflow events. Clinicians can create and update follow-up plans for assigned cases; patients can view follow-up history for their own cases. Scheduled reminders, email, and SMS are not configured.",
    page: "notifications",
  },
  {
    keys: ["clinician", "assigned", "notes", "follow-up plan"],
    text: "Clinicians can open Assigned Cases, review images and saved analyses, add clinical notes, manage follow-up plans, and access reports for cases assigned to them. The backend enforces assignment access.",
    page: "cases",
  },
  {
    keys: ["research", "dataset", "de-identif", "deidentif"],
    text: "Researcher accounts can explore paginated, de-identified case summaries and filter by available location or analysis status. Names, contact details, notes, and internal case identifiers are withheld.",
    page: "dataset",
  },
  {
    keys: ["data scientist", "model evaluation", "metrics", "confusion", "experiment", "scientist", "registry", "ml engineer"],
    text: "The Data Scientist workspace provides permitted image and analysis metadata, saved evaluation reports, per-class details where recorded, controlled validation experiments, and a read-only model artifact inventory. It does not train models from the dashboard or activate/deploy checkpoints. There is no separate ML Engineer role in this project.",
    page: "dataset",
  },
  {
    keys: ["admin", "administrator", "user management", "assignment", "audit", "role"],
    text: "Administrators can manage users and roles, assign clinicians, inspect operational case records with clinical details restricted, review permitted audit history, and register metadata snapshots for existing model runs. Registry actions do not activate or deploy models.",
    page: "users",
  },
  {
    keys: ["privacy", "permission", "private", "access", "who can see"],
    text: "Access depends on your account role and is checked by the backend. Patients see their own cases; clinicians see assigned cases; researchers and Data Scientists receive permitted de-identified or aggregate information. Never share your sign-in details or a private image link.",
    page: "profile",
  },
  {
    keys: ["error", "failed", "not loading", "unavailable", "trouble", "stuck"],
    text: "First check that you are signed in with a role that can open the page, then refresh once. A model analysis is unavailable when a compatible checkpoint or required runtime is not configured. If a page still fails, note the page name and visible error for the project administrator.",
    page: "dashboard",
  },
];

const starterQuestions = [
  "How do I upload and prepare an image?",
  "What do the prediction scores mean?",
  "How do my role permissions work?",
];

function answerFor(question, role) {
  const normalized = question.toLowerCase();
  const entry = guidance.find((item) => item.keys.some((key) => normalized.includes(key)));
  if (!entry) {
    return {
      text: "I can guide you through accounts, image preparation, saved analyses, reports, notifications, role permissions, and the supported research tools. Ask about one of those workflows. I do not provide medical advice.",
      page: null,
    };
  }
  const rolePrefix = roleNames[role] ? `For your ${roleNames[role]} workspace: ` : "";
  return { text: `${rolePrefix}${entry.text}`, page: entry.page };
}

export default function ChatAssistant({ currentUser, onNavigate }) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const inputRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [messages, busy]);

  useEffect(() => {
    function handleKey(event) {
      if (event.key === "Escape" && open) setOpen(false);
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open]);

  function ask(question) {
    const text = question.trim();
    if (!text || busy) return;
    setMessages((items) => [...items, { from: "user", text }]);
    setDraft("");
    setBusy(true);
    window.setTimeout(() => {
      const reply = answerFor(text, currentUser?.role);
      setMessages((items) => [...items, { from: "assistant", ...reply }]);
      setBusy(false);
    }, 280);
  }

  return (
    <div className="assistant-root">
      {open && (
        <section className="assistant-panel" role="dialog" aria-modal="false" aria-labelledby="assistant-title">
          <header className="assistant-header">
            <span className="assistant-avatar" aria-hidden="true">✦</span>
            <div><strong id="assistant-title">DermGuide</strong><small>DermAI help · {roleNames[currentUser?.role] || "Guest"}</small></div>
            <button type="button" className="assistant-close" onClick={() => setOpen(false)} aria-label="Close DermGuide">×</button>
          </header>
          <div className="assistant-messages" aria-live="polite">
            <div className="assistant-message assistant-reply">Hi, I’m DermGuide. I can help you use DermAI and explain what its research tools show. I can’t diagnose or recommend treatment.</div>
            {messages.length === 0 && <div className="assistant-suggestions" aria-label="Suggested questions">{starterQuestions.map((item) => <button key={item} type="button" onClick={() => ask(item)}>{item}</button>)}</div>}
            {messages.map((item, index) => <div key={`${item.from}-${index}`} className={`assistant-message ${item.from === "user" ? "assistant-user" : "assistant-reply"}`}>
              <span>{item.text}</span>
              {item.page && onNavigate && <button type="button" className="assistant-link" onClick={() => { onNavigate(item.page); setOpen(false); }}>Open {item.page === "dataset" ? "data tools" : item.page === "cases" ? "cases" : item.page}</button>}
            </div>)}
            {busy && <div className="assistant-message assistant-reply" role="status"><span className="assistant-dots" aria-label="DermGuide is preparing a response"><i /><i /><i /></span></div>}
            <div ref={endRef} />
          </div>
          <form className="assistant-form" onSubmit={(event) => { event.preventDefault(); ask(draft); }}>
            <label className="sr-only" htmlFor="assistant-question">Ask DermGuide a question</label>
            <input id="assistant-question" ref={inputRef} value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="Ask how to use DermAI…" maxLength={500} />
            <button type="submit" disabled={!draft.trim() || busy}>Send</button>
          </form>
        </section>
      )}
      <button type="button" className="assistant-launcher" aria-label={open ? "Close DermGuide help" : "Open DermGuide help"} aria-expanded={open} onClick={() => setOpen((value) => !value)}>
        <span aria-hidden="true">✦</span><span className="assistant-launcher-label">Help</span>
      </button>
    </div>
  );
}
