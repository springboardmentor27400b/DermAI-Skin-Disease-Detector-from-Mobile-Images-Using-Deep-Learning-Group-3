import ChatAssistant from "./ChatAssistant";

const workflow = [
  { number: "01", title: "Add a skin image", text: "Use a clear image from your device or capture one with your camera." },
  { number: "02", title: "Review image quality", text: "Technical checks highlight image conditions such as blur, lighting, contrast and resolution." },
  { number: "03", title: "Explore analysis", text: "Preprocess an image and use available research classification tools when a model is configured." },
  { number: "04", title: "Review securely", text: "View cases and history through the permissions available to your account role." },
];

const features = [
  ["Image preparation", "Preview, rotate, crop and preprocess images before using them in the relevant workflow."],
  ["Quality guidance", "Receive technical photo quality indicators and practical capture suggestions."],
  ["Case workflows", "Patients and care teams can manage case images, assignments and clinical notes within role permissions."],
  ["Research tools", "Explore dataset and model-related workflows where access is available."],
];

const faqs = [
  ["How do I create an account?", "Use Register to create a patient account, then sign in with your email and password. Other roles are managed by an administrator."],
  ["Which skin images can I upload?", "The application accepts JPG, PNG, and WebP images. The server checks that the file is valid, decodable, within size and dimension limits, and records technical quality feedback."],
  ["What makes a useful image?", "Use a focused, well-lit image with the area clearly visible. DermAI checks resolution, brightness, contrast, glare, and sharpness using technical heuristics; these checks do not assess medical suitability."],
  ["Can I crop or rotate before continuing?", "Yes. Image Preprocessing lets you preview, rotate, crop, and inspect optional processing renditions before confirming an image. The optional adjustments are separate from the canonical image used by the model workflow."],
  ["How do I run an analysis?", "Prepare an image in Image Preprocessing or attach one to a case, then use the available analysis action. Classification requires a compatible model checkpoint and runtime; the application reports when analysis is unavailable."],
  ["What does a prediction score mean?", "It is an uncalibrated score from an experimental model, not a medical probability, severity, or risk score. DermAI is not clinically validated and does not provide a diagnosis."],
  ["What is Grad-CAM?", "When available, Grad-CAM is a qualitative view of model activation for an output. It does not prove correctness and is not a lesion boundary."],
  ["Are segmentation results confirmed lesion borders?", "No. Localization and segmentation previews are experimental proposals. There is no validated DermAI segmentation result documented for clinical use."],
  ["Where can I find past analyses?", "Patients can open Prediction History and the associated Case Details. Clinicians see history for cases assigned to them. Other roles see only their permitted research, model, or audit records."],
  ["Can I download a report?", "Patients and clinicians can download available saved case analysis reports as JSON, CSV, or PDF. A report reflects saved data and does not run inference again."],
  ["How do clinicians review cases?", "Clinicians can review assigned cases, inspect associated images and saved analyses, add clinical notes, manage follow-up plans, and access available reports. Assignment restrictions are enforced by the backend."],
  ["How do notifications and follow-ups work?", "The in-app inbox records supported workflow events. Patients can view follow-ups on their own cases; clinicians manage follow-ups on assigned cases. Scheduled reminders, email, and SMS are not configured."],
  ["Who can see my information?", "Access depends on role and is checked by the backend. Patients see their own cases; clinicians see assigned cases; researchers and Data Scientists receive permitted de-identified or aggregate information."],
  ["What can Researchers and Data Scientists use?", "Researchers explore de-identified case summaries. Data Scientists can review permitted image and analysis metadata, saved evaluation information, and model artifacts. There is no separate ML Engineer role; the existing role is Data Scientist."],
  ["Is DermAI medical advice or a replacement for a clinician?", "No. DermAI is an academic research prototype. Do not use its outputs to diagnose, triage, or choose treatment. Consult a qualified healthcare professional for medical concerns."],
];

export default function PublicPages({ page, navigate, currentUser, theme = "light", onToggleTheme }) {
  const about = page === "about";
  return (
    <div className="public-site">
      <a className="public-skip-link" href="#main-content">Skip to content</a>
      <header className="public-nav-wrap">
        <nav className="public-nav" aria-label="Public navigation">
          <button className="public-brand" onClick={() => navigate("/")} aria-label="DermAI home">
            <span className="public-brand-mark" aria-hidden="true">D</span><span>DermAI</span>
          </button>
          <div className="public-nav-links">
            <button className={!about ? "is-active" : ""} onClick={() => navigate("/", true)}>Home</button>
            <button className={about ? "is-active" : ""} onClick={() => navigate("/about", true)}>About</button>
          </div>
          <div className="public-nav-actions">
            {onToggleTheme && <button type="button" className="public-theme-toggle" onClick={onToggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>{theme === "dark" ? "☀ Light" : "☾ Dark"}</button>}
            {currentUser ? <button className="public-button public-button-primary" onClick={() => navigate("/workspace/dashboard", true)}>Open workspace</button> : <>
              <button className="public-login-link" onClick={() => navigate("/login", true)}>Login</button>
              <button className="public-button public-button-primary" onClick={() => navigate("/register", true)}>Register</button>
            </>}
          </div>
        </nav>
      </header>

      <main id="main-content">
        {about ? <>
          <section className="public-about-hero">
            <span className="public-eyebrow">ABOUT THE PROJECT</span>
            <h1>Research tools for a more thoughtful skin-image workflow.</h1>
            <p>DermAI is an internship project exploring how image processing and deep learning can support the review of skin images.</p>
          </section>
          <section className="public-section public-about-grid">
            <article><span className="public-eyebrow">THE OBJECTIVE</span><h2>Make image workflows easier to study.</h2><p>The project brings image intake, technical quality guidance, preprocessing, case management and experimental classification into one role-aware application.</p></article>
            <article><span className="public-eyebrow">RESPONSIBLE USE</span><h2>Designed for research and review.</h2><p>Patients, clinicians, researchers, data scientists and administrators have different workspace access. Backend authorization remains the source of truth for protected data.</p></article>
          </section>
          <section className="public-section public-section-tint"><div className="public-section-heading"><span className="public-eyebrow">THE WORKFLOW</span><h2>From image to review</h2></div><Workflow /></section>
          <section className="public-disclaimer"><span aria-hidden="true">ⓘ</span><p><strong>Research use only.</strong> Image quality checks are technical heuristics, localization is experimental, and any model output is not a diagnosis. DermAI does not replace assessment by a qualified healthcare professional.</p></section>
        </> : <>
          <section className="public-hero">
            <div className="public-hero-copy">
              <span className="public-eyebrow"><span className="public-status-dot" /> IMAGE PROCESSING · RESEARCH</span>
              <h1>Skin-image analysis, built for careful review.</h1>
              <p>DermAI brings image quality guidance, preprocessing and research-oriented skin disease classification into a secure, role-aware workflow.</p>
              <div className="public-hero-actions"><button className="public-button public-button-primary" onClick={() => navigate(currentUser ? "/workspace/dashboard" : "/register", true)}>{currentUser ? "Open your workspace" : "Get started"}<span aria-hidden="true"> →</span></button><button className="public-button public-button-secondary" onClick={() => navigate("/about", true)}>Learn about DermAI</button></div>
              <p className="public-hero-note">An academic project in development. Not a diagnostic service.</p>
            </div>
            <div className="public-hero-art" aria-label="Illustration of a skin image moving through a review workflow" role="img">
              <div className="public-art-orbit orbit-one" /><div className="public-art-orbit orbit-two" />
              <div className="public-scan-card"><div className="public-scan-top"><span className="public-scan-dot" /><span>WORKFLOW PREVIEW</span><span className="public-scan-menu">···</span></div><div className="public-skin-image"><div className="public-skin-lesion" /><span className="public-scan-corner corner-a" /><span className="public-scan-corner corner-b" /><span className="public-scan-corner corner-c" /><span className="public-scan-corner corner-d" /></div><div className="public-scan-info"><div><strong>Image quality</strong><small>Lighting · focus · contrast</small></div><span className="public-quality-pill">Technical checks</span></div><div className="public-scan-flow" aria-label="Illustrative workflow: select, prepare, review"><span><i>01</i>Select</span><b aria-hidden="true" /><span><i>02</i>Prepare</span><b aria-hidden="true" /><span><i>03</i>Review</span></div><small className="public-scan-caption">Illustrative workflow · not an analysis result</small></div>
            </div>
          </section>
          <section className="public-trust-strip" aria-label="Project principles"><span>Thoughtful image preparation</span><i /><span>Role-based workflows</span><i /><span>Clear experimental limits</span></section>
          <section className="public-section" id="about"><div className="public-section-heading"><span className="public-eyebrow">ABOUT DERMAI</span><h2>Supporting the image review process</h2><p>Skin images can be difficult to capture consistently. DermAI explores tools that help organize and prepare images for research and review.</p></div><div className="public-about-cards"><article><span className="public-card-icon">◎</span><h3>The objective</h3><p>Explore image processing and deep learning methods for skin disease classification in an academic project.</p></article><article><span className="public-card-icon">⌕</span><h3>The challenge</h3><p>Image quality and variation can affect analysis. Technical checks can help people notice conditions that may need review.</p></article><article><span className="public-card-icon">♧</span><h3>Responsible use</h3><p>Patients, clinicians, researchers, data scientists and administrators use role-specific workflows with access controls.</p></article></div></section>
          <section className="public-section public-section-tint"><div className="public-section-heading"><span className="public-eyebrow">HOW IT WORKS</span><h2>A clear path through the workflow</h2><p>Each step supports image handling and research. Results still need appropriate human interpretation.</p></div><Workflow /></section>
          <section className="public-section"><div className="public-section-heading"><span className="public-eyebrow">PLATFORM CAPABILITIES</span><h2>Tools for each part of the process</h2></div><div className="public-feature-grid">{features.map(([title, text], index) => <article key={title}><span className="public-feature-number">0{index + 1}</span><h3>{title}</h3><p>{text}</p></article>)}</div></section>
          <section className="public-section public-faq" aria-labelledby="faq-heading"><div className="public-section-heading"><span className="public-eyebrow">FAQ</span><h2 id="faq-heading">Common questions</h2><p>Answers about the implemented workflows and their research limits.</p></div><div className="public-faq-list">{faqs.map(([question, answer]) => <details key={question}><summary>{question}<span aria-hidden="true">＋</span></summary><div className="public-faq-answer"><div><p>{answer}</p></div></div></details>)}</div></section>
          <section className="public-disclaimer"><span aria-hidden="true">ⓘ</span><p><strong>Important:</strong> DermAI is a research and learning project. Quality checks are not medical assessments, ROI localization is experimental, and classification outputs are not clinically validated diagnoses. Consult a qualified healthcare professional for medical advice.</p></section>
        </>}
      </main>
      <footer className="public-footer"><div className="public-footer-main"><div><button className="public-brand" onClick={() => navigate("/")}><span className="public-brand-mark" aria-hidden="true">D</span><span>DermAI</span></button><p>Skin-image processing and classification research.</p></div><nav className="public-footer-links" aria-label="Footer navigation"><button onClick={() => navigate("/", true)}>Home</button><button onClick={() => navigate("/about", true)}>About</button><a href="/#faq-heading">FAQ</a>{currentUser ? <button onClick={() => navigate("/workspace/dashboard", true)}>Workspace</button> : <><button onClick={() => navigate("/login", true)}>Login</button><button onClick={() => navigate("/register", true)}>Register</button></>}</nav></div><p className="public-footer-disclaimer">Research prototype. Model scores are experimental and uncalibrated. DermAI does not diagnose or replace professional medical advice.</p><div className="public-footer-bottom"><span>© {new Date().getFullYear()} DermAI · Academic project</span><span>Research use only</span></div></footer>
      <ChatAssistant currentUser={currentUser} />
    </div>
  );
}

function Workflow() {
  return <div className="public-workflow">{workflow.map((step) => <article key={step.number}><span className="public-step-number">{step.number}</span><h3>{step.title}</h3><p>{step.text}</p></article>)}</div>;
}
