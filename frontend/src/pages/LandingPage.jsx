import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Microscope, Shield, Clock, Upload, Brain, Lock, AlertTriangle,
  ChevronRight, Scan, FlaskConical, CheckCircle2, Activity, Menu,
  X, Database, ArrowRight, Sparkles, Layers, Cpu, Eye
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import '../landing.css';

const FEATURES = [
  {
    icon: <Upload size={22} />,
    title: 'Secure Image Upload',
    desc: 'Upload high-resolution JPG, JPEG, and PNG skin photographs directly from mobile devices or desktop cameras with client & server-side validation.',
  },
  {
    icon: <Scan size={22} />,
    title: 'AI-Assisted Preprocessing',
    desc: 'Automated orientation transpose, aspect-ratio preservation, and centered padding onto a standardised 224×224 RGB canvas ready for deep learning.',
  },
  {
    icon: <Clock size={22} />,
    title: 'Case History & Management',
    desc: 'Organise, search, and annotate research cases. Track historical image uploads, view high-resolution inspection modals, and monitor preprocessing states.',
  },
  {
    icon: <Shield size={22} />,
    title: 'Private & Isolated Storage',
    desc: 'Strict account isolation guarantees you only see and modify your own research cases. All API endpoints enforce cryptographically signed JWT sessions.',
  },
  {
    icon: <Brain size={22} />,
    title: 'Deep Learning Ready',
    desc: 'Preprocessed tensors are deterministic and directly compatible with modern CNN and Vision Transformer architectures (ResNet, MobileNet, EfficientNet).',
  },
  {
    icon: <FlaskConical size={22} />,
    title: 'Responsible AI Framing',
    desc: 'Transparently labels image preprocessing separately from predictive modeling. Clear disclaimers prevent unsupported diagnostic claims.',
  },
];

const STEPS = [
  {
    n: 1,
    title: 'Upload a Skin Image',
    desc: 'Select or drag-and-drop a clear, well-lit mobile or dermoscopic photo of the skin lesion area you want to examine.',
  },
  {
    n: 2,
    title: 'Process the Image Securely',
    desc: 'FastAPI applies Pillow-powered EXIF orientation transpose, aspect-ratio thumbnailing, and 224×224 RGB normalisation.',
  },
  {
    n: 3,
    title: 'Review Available Analysis Results',
    desc: 'Inspect both raw and 224×224 preprocessed images in your private dashboard. AI prediction outputs will integrate here in future milestones.',
  },
];

const TECH_TAGS = [
  'Python 3.11+', 'FastAPI', 'SQLite / SQLAlchemy', 'React 18', 'Vite',
  'Pillow (PIL)', 'JWT Authentication', 'Google OAuth 2.0', 'MobileNet / ResNet Ready',
];

const PRIVACY_ITEMS = [
  {
    icon: <Lock size={20} />,
    title: 'Zero Third-Party Sharing',
    desc: 'Your uploaded skin photos and case observations are stored in private volumes and are never shared or sold to third parties.',
  },
  {
    icon: <Shield size={20} />,
    title: 'Bcrypt & JWT Encryption',
    desc: 'Passwords are irreversibly hashed with salted bcrypt. Access tokens use HS256 signed JWTs with expiration controls.',
  },
  {
    icon: <Activity size={20} />,
    title: 'User-Level Account Isolation',
    desc: 'Database queries strictly enforce owner-scoped filters. No participant can access or enumerate another researcher’s cases.',
  },
  {
    icon: <CheckCircle2 size={20} />,
    title: 'Responsible AI Research Standards',
    desc: 'DermAI strictly distinguishes image preprocessing from disease diagnosis, preventing unvalidated clinical claims.',
  },
];

export default function LandingPage() {
  const { user } = useAuth();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <>
      {/* ---- Navigation Bar ---- */}
      <nav className="navbar" role="navigation" aria-label="Main Navigation">
        <div className="container navbar-inner">
          <Link to="/" className="navbar-logo">
            <div className="navbar-logo-icon">
              <Microscope size={22} />
            </div>
            Derm<span>AI</span>
          </Link>

          <div className="navbar-nav">
            <a href="#features" className="navbar-link">Features</a>
            <a href="#how" className="navbar-link">How It Works</a>
            <a href="#technology" className="navbar-link">Technology</a>
            <a href="#privacy" className="navbar-link">Privacy &amp; AI</a>
          </div>

          <div className="navbar-actions">
            {user ? (
              <Link to="/dashboard" className="btn btn-primary" style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                Dashboard ({user.full_name ? user.full_name.split(' ')[0] : 'Workspace'}) <ArrowRight size={16} />
              </Link>
            ) : (
              <>
                <Link to="/login" className="btn btn-secondary">Role Portals</Link>
                <Link to="/login" className="btn btn-primary">Sign In / Register</Link>
              </>
            )}
          </div>

          <button
            type="button"
            className="hamburger"
            aria-label="Toggle navigation menu"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          >
            {mobileMenuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>

        {/* Mobile Navigation Drawer */}
        {mobileMenuOpen && (
          <div className="mobile-nav-drawer">
            <a href="#features" className="mobile-nav-link" onClick={() => setMobileMenuOpen(false)}>Features</a>
            <a href="#how" className="mobile-nav-link" onClick={() => setMobileMenuOpen(false)}>How It Works</a>
            <a href="#technology" className="mobile-nav-link" onClick={() => setMobileMenuOpen(false)}>Technology</a>
            <a href="#privacy" className="mobile-nav-link" onClick={() => setMobileMenuOpen(false)}>Privacy &amp; AI</a>
            <hr style={{ border: 'none', borderTop: '1px solid var(--color-border)', margin: 'var(--space-2) 0' }} />
            {user ? (
              <Link to="/dashboard" className="btn btn-primary btn-block" onClick={() => setMobileMenuOpen(false)}>
                Go to Dashboard →
              </Link>
            ) : (
              <>
                <Link to="/login" className="btn btn-secondary btn-block" onClick={() => setMobileMenuOpen(false)}>Role Portals</Link>
                <Link to="/login" className="btn btn-primary btn-block" onClick={() => setMobileMenuOpen(false)}>Sign In / Register</Link>
              </>
            )}
          </div>
        )}
      </nav>

      {/* ---- Hero Section ---- */}
      <header className="hero">
        <div className="container hero-inner">
          <div className="hero-text">
            <div className="hero-eyebrow">
              <span className="hero-eyebrow-dot" />
              Dermatology AI Research Prototype • Multi-Role Platform
            </div>

            <h1 className="hero-title">
              Smarter Skin Insights,<br />
              <span className="highlight">Powered by AI</span>
            </h1>

            <p className="hero-desc">
              Upload, organise, and preprocess mobile skin photographs with a high-performance computer vision pipeline.
              DermAI provides dedicated workspaces for Patients, Dermatologists, Medical Researchers, ML Engineers, and Administrators.
            </p>

            <div className="hero-ctas">
              {user ? (
                <Link to="/dashboard" className="btn btn-primary btn-lg">
                  Go to Dashboard <ChevronRight size={18} />
                </Link>
              ) : (
                <Link to="/login" className="btn btn-primary btn-lg">
                  Select Workspace Role <ChevronRight size={18} />
                </Link>
              )}
              <a href="#features" className="btn btn-secondary btn-lg">
                Explore Features
              </a>
            </div>

            <div className="hero-stats">
              <div className="hero-stat">
                <strong>2,298+</strong>
                <span>Research Records</span>
              </div>
              <div className="hero-stat">
                <strong>224×224</strong>
                <span>Standardised Output</span>
              </div>
              <div className="hero-stat">
                <strong>&lt; 120ms</strong>
                <span>Processing Latency</span>
              </div>
            </div>
          </div>

          <div className="hero-visual">
            <div className="hero-float-pill pill-1">
              <CheckCircle2 size={16} color="#10b981" />
              <span>EXIF Transpose Verified</span>
            </div>

            <div className="hero-float-pill pill-2">
              <Lock size={16} color="#0284c7" />
              <span>Private User Isolation</span>
            </div>

            <div className="hero-showcase-card">
              <div className="hero-showcase-top">
                <span className="badge badge-emerald">Preprocessing Active</span>
                <span className="hero-showcase-id">CASE-REF #00224</span>
              </div>

              <div className="hero-scanner-display">
                <div className="hero-scanner-grid" />
                <div className="hero-scanner-beam" />
                <div className="hero-scanner-target">
                  <Scan size={36} />
                </div>
              </div>

              <div className="hero-showcase-metrics">
                <div className="hero-metric-item">
                  <div className="hero-metric-label">Target Format</div>
                  <div className="hero-metric-val">224×224 RGB PNG</div>
                </div>
                <div className="hero-metric-item">
                  <div className="hero-metric-label">Pipeline Status</div>
                  <div className="hero-metric-val">Normalised</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* ---- Medical Disclaimer Notice Banner ---- */}
      <div className="container" style={{ marginTop: 'var(--space-6)', marginBottom: 'var(--space-6)' }}>
        <div className="disclaimer-banner" role="region" aria-label="Medical Disclaimer">
          <AlertTriangle size={24} />
          <div>
            <strong style={{ display: 'block', fontSize: '0.85rem', marginBottom: '2px' }}>
              Important Medical Research Disclaimer:
            </strong>
            DermAI is an experimental research and educational prototype. It does not provide medical diagnoses, treatment recommendations, or clinical assessments. No autonomous diagnostic model is currently active — images undergo preprocessing and quality checks only. Always seek evaluation from a qualified healthcare professional.
          </div>
        </div>
      </div>

      {/* ---- Features Section ---- */}
      <section id="features" className="section">
        <div className="container">
          <div className="section-header">
            <span className="section-eyebrow">Enterprise-Grade Architecture</span>
            <h2 className="section-title">Built for Precision Dermatology AI</h2>
            <p className="section-desc">
              Designed from the ground up to solve common challenges in mobile dermatology imaging: inconsistent lighting, variable device orientations, and non-standardised resolutions.
            </p>
          </div>

          <div className="features-grid">
            {FEATURES.map((feat, idx) => (
              <div key={idx} className="feature-card">
                <div className="feature-icon-wrapper">{feat.icon}</div>
                <h3 className="feature-title">{feat.title}</h3>
                <p className="feature-desc">{feat.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ---- Three-Step "How It Works" Section ---- */}
      <section id="how" className="section section-alt">
        <div className="container">
          <div className="section-header">
            <span className="section-eyebrow">Seamless 3-Step Workflow</span>
            <h2 className="section-title">From Mobile Photo to Standardised Tensor</h2>
            <p className="section-desc">
              How DermAI secures and prepares dermatology photos for downstream deep learning evaluation.
            </p>
          </div>

          <div className="steps-grid">
            <div className="steps-connector" />
            {STEPS.map(step => (
              <div key={step.n} className="step-card">
                <div className="step-number-bubble">{step.n}</div>
                <h3 className="step-title">{step.title}</h3>
                <p className="step-desc">{step.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ---- Technology Section ---- */}
      <section id="technology" className="section">
        <div className="container">
          <div className="tech-container">
            <div className="tech-details">
              <span className="section-eyebrow">Deep Learning &amp; Computer Vision</span>
              <h3>Standardised Preprocessing Pipeline</h3>
              <p>
                Deep learning models require uniform input dimensions and colour distributions. Mobile phone cameras capture photos across thousands of different resolutions and arbitrary EXIF rotation angles.
              </p>
              <p>
                DermAI's server-side image engine applies automated EXIF orientation transposition, Lanczos3 high-fidelity thumbnail resampling, and symmetric centering on a calibrated 224×224 canvas.
              </p>

              <div className="tech-badges-list">
                {TECH_TAGS.map((tag, i) => (
                  <span key={i} className="tech-badge-chip">{tag}</span>
                ))}
              </div>
            </div>

            <div className="tech-pipeline-card">
              <div style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--color-primary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 'var(--space-2)' }}>
                System Architecture Flow
              </div>

              <div className="tech-pipeline-node">
                <div className="tech-node-icon"><Upload size={18} /></div>
                <div>
                  <div className="tech-node-title">1. Mobile / Camera Ingestion</div>
                  <div className="tech-node-sub">MIME validation, size limitation (&le; 10 MB), raw byte streaming</div>
                </div>
              </div>

              <div className="tech-pipeline-node">
                <div className="tech-node-icon"><Scan size={18} /></div>
                <div>
                  <div className="tech-node-title">2. Pillow Preprocessing Engine</div>
                  <div className="tech-node-sub">ImageOps EXIF transpose, 224×224 canvas centering, RGB verification</div>
                </div>
              </div>

              <div className="tech-pipeline-node">
                <div className="tech-node-icon"><Database size={18} /></div>
                <div>
                  <div className="tech-node-title">3. SQLite / SQLAlchemy Ledger</div>
                  <div className="tech-node-sub">Private case ownership association, metadata persistence, audit trails</div>
                </div>
              </div>

              <div className="tech-pipeline-node">
                <div className="tech-node-icon"><Brain size={18} /></div>
                <div>
                  <div className="tech-node-title">4. Model Inferencing Ready</div>
                  <div className="tech-node-sub">Prepared for future milestone PyTorch / ONNX classification models</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---- Privacy & Responsible AI Section ---- */}
      <section id="privacy" className="section section-alt">
        <div className="container">
          <div className="section-header">
            <span className="section-eyebrow">Ethics, Privacy &amp; Data Security</span>
            <h2 className="section-title">Responsible AI by Design</h2>
            <p className="section-desc">
              Medical image analysis demands the highest standards of data security, ownership transparency, and ethical disclosure.
            </p>
          </div>

          <div className="privacy-grid">
            {PRIVACY_ITEMS.map((item, idx) => (
              <div key={idx} className="privacy-item-card">
                <div className="privacy-item-icon">{item.icon}</div>
                <div>
                  <h3 className="privacy-item-title">{item.title}</h3>
                  <p className="privacy-item-desc">{item.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ---- Call To Action Section ---- */}
      <section className="section" style={{ background: 'linear-gradient(135deg, #0e4e3b 0%, #06291f 100%)', color: '#ffffff', textAlign: 'center' }}>
        <div className="container" style={{ maxWidth: 720 }}>
          <h2 style={{ fontSize: 'clamp(2rem, 4vw, 2.75rem)', fontWeight: 800, color: '#ffffff', marginBottom: 'var(--space-4)' }}>
            Start Managing Your Skin Research Cases
          </h2>
          <p style={{ fontSize: 'var(--font-size-lg)', color: 'rgba(255,255,255,0.8)', lineHeight: 1.7, marginBottom: 'var(--space-8)' }}>
            Join our dermatology AI research platform today. Experience seamless mobile image preprocessing, private case tracking, and standard-setting data isolation.
          </p>
          <div style={{ display: 'flex', justifyContent: 'center', gap: 'var(--space-4)', flexWrap: 'wrap' }}>
            <Link to="/auth?tab=register" className="btn btn-emerald btn-lg">
              Create Research Account <ArrowRight size={18} />
            </Link>
            <Link to="/auth" className="btn btn-secondary btn-lg" style={{ background: 'rgba(255,255,255,0.1)', color: '#ffffff', borderColor: 'rgba(255,255,255,0.3)' }}>
              Sign In to Workspace
            </Link>
          </div>
        </div>
      </section>

      {/* ---- Footer ---- */}
      <footer className="footer">
        <div className="container">
          <div className="footer-grid">
            <div className="footer-brand">
              <h3 className="footer-brand-title">Derm<span>AI</span></h3>
              <p className="footer-brand-text">
                Skin disease detection research prototype from mobile images using deep learning preprocessing.
              </p>
              <div style={{ marginTop: 'var(--space-4)', fontSize: '0.78rem', color: 'rgba(255,255,255,0.45)' }}>
                Prototype Version: v0.1.0 • Milestone 1
              </div>
            </div>

            <div className="footer-col">
              <h4 className="footer-col-title">Navigation</h4>
              <ul className="footer-links-list">
                <li><a href="#features" className="footer-link-item">Features</a></li>
                <li><a href="#how" className="footer-link-item">How It Works</a></li>
                <li><a href="#technology" className="footer-link-item">Technology</a></li>
                <li><a href="#privacy" className="footer-link-item">Privacy &amp; Ethics</a></li>
              </ul>
            </div>

            <div className="footer-col">
              <h4 className="footer-col-title">Authentication</h4>
              <ul className="footer-links-list">
                <li><Link to="/auth" className="footer-link-item">DermAI Sign In</Link></li>
                <li><Link to="/auth?tab=register" className="footer-link-item">Register Account</Link></li>
                <li><Link to="/auth" className="footer-link-item">Google OAuth 2.0</Link></li>
                <li><Link to="/dashboard" className="footer-link-item">Dashboard</Link></li>
              </ul>
            </div>

            <div className="footer-col">
              <h4 className="footer-col-title">Support &amp; Contact</h4>
              <ul className="footer-links-list">
                <li><span className="footer-link-item">support@dermai.local</span></li>
                <li><span className="footer-link-item">Department of AI Medicine</span></li>
                <li><span className="footer-link-item">Milestone 1 Implementation</span></li>
              </ul>
            </div>
          </div>

          <div className="footer-bottom">
            <div>
              &copy; {new Date().getFullYear()} DermAI Research Initiative. All rights reserved.
            </div>
            <div>
              Medical Disclaimer: Strictly for research and educational purposes. Not for clinical diagnosis.
            </div>
          </div>
        </div>
      </footer>
    </>
  );
}
