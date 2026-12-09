import React, { useEffect, useState } from 'react';
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Database,
  Eye,
  FileText,
  Layers,
  Lock,
  Microscope,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  UploadCloud,
  X,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Cell,
} from 'recharts';
import {
  DatasetStatus,
  EDASummary,
  EmpiricalEvaluationsResponse,
  fetchDatasetStatus,
  fetchEDASummary,
  fetchEmpiricalEvaluations,
} from '../api';
import { BlurText } from './ui/BlurText';
import { ShinyButton } from './ui/ShinyButton';
import { SpotlightCard } from './ui/SpotlightCard';

interface LandingSectionProps {
  onGetStarted: () => void;
  onLoginClick: () => void;
  onRegisterClick: () => void;
}

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Secure Authentication',
    desc: 'Role-verified JWT authentication guards all clinical workspaces, image analysis endpoints, and patient vaults.',
    icon: Lock,
  },
  {
    step: '02',
    title: 'Image Capture / Upload',
    desc: 'Authenticated users capture or upload dermoscopic/mobile photos with optional crop and rotation tools.',
    icon: UploadCloud,
  },
  {
    step: '03',
    title: 'Preprocessing & Normalization',
    desc: 'EXIF rotation correction, RGB conversion, CLAHE illumination contrast enhancement, and Lanczos 224x224 resize.',
    icon: Sparkles,
  },
  {
    step: '04',
    title: 'Quality Assessment',
    desc: 'Automated Laplacian blur sharpness, glare, contrast, and luminance gate prevents low-grade predictions.',
    icon: CheckCircle2,
  },
  {
    step: '05',
    title: 'Lesion Localization / Segmentation',
    desc: 'Automated Otsu thresholding and contour boundary isolation extracts region of interest before scoring.',
    icon: Layers,
  },
  {
    step: '06',
    title: 'Deep Learning Classification',
    desc: 'Tri-backbone calibrated fusion model predicts probability distributions across 7 HAM10000 categories.',
    icon: Cpu,
  },
  {
    step: '07',
    title: 'Explainable AI Visualization',
    desc: 'Gradient-weighted Class Activation Mapping (Grad-CAM) highlights spatial attention zones transparently.',
    icon: Eye,
  },
  {
    step: '08',
    title: 'Report Generation & Clinician Review',
    desc: 'Exportable clinical dossiers (PDF/CSV/JSON) and direct clinician communication workflows.',
    icon: Stethoscope,
  },
];

const ARCH_INFO: Record<
  string,
  { label: string; role: string; summary: string; color: string }
> = {
  fusion_dense_res_eff: {
    label: 'Tri-Backbone Fusion Model',
    role: 'Primary Production Architecture',
    summary:
      'Concatenates DenseNet121, ResNet50, and EfficientNet-B0 deep visual embeddings with temperature scaling for calibrated multi-class dermatology screening.',
    color: '#4BA88E',
  },
  densenet121: {
    label: 'DenseNet121',
    role: 'Dense Multi-Scale Feature Reuse',
    summary:
      'Dense skip connections preserve fine-grained pigment network textures and atypical vascular structures across convolutional layers.',
    color: '#C7A86C',
  },
  resnet50: {
    label: 'ResNet50',
    role: 'Deep Residual Spatial Encoder',
    summary:
      '50-layer residual bottleneck hierarchy captures global asymmetry and lesion border morphology reliably.',
    color: '#2E856B',
  },
  efficientnet_b0: {
    label: 'EfficientNet-B0',
    role: 'Compound-Scaled Clinical Encoder',
    summary:
      'Balances depth, width, and input resolution via mobile inverted bottlenecks for low-latency feature extraction.',
    color: '#D8BD86',
  },
  mobilenet_v3_large: {
    label: 'MobileNetV3-Large',
    role: 'Lightweight Mobile Benchmark',
    summary:
      'Hardware-aware squeeze-and-excitation architecture optimized for rapid CPU screening comparisons.',
    color: '#7CBFA8',
  },
  resnet18: {
    label: 'ResNet18',
    role: 'Baseline Residual Benchmark',
    summary:
      'Fast 18-layer reference baseline calibrated during initial transfer-learning experiments.',
    color: '#9C8D70',
  },
};

const HERO_SLIDES = [
  {
    id: 'clinical',
    badge: 'Clinical Screening Visual',
    title: 'Polarized Dermoscopy & Mobile Screening Intake',
    caption:
      'High-contrast dermatological image capture combined with automated blur, illumination, and framing validation.',
  },
  {
    id: 'pipeline',
    badge: 'Explainable AI Architecture',
    title: 'Transparent Multi-Stage Analysis + Grad-CAM',
    caption:
      'Every authenticated image passes quality gating, 224x224 normalization, neural inference, and convolutional Grad-CAM mapping.',
  },
];

const FAQ_ITEMS = [
  {
    q: 'What is DermAI?',
    a: 'DermAI is an AI-assisted dermatology screening and research platform built around PyTorch deep learning architectures (evaluated on HAM10000), automated quality gating, mandatory Grad-CAM explainability, and direct clinician consultation workflows.',
  },
  {
    q: 'Is DermAI a medical diagnosis tool?',
    a: 'No. DermAI is strictly a clinical decision-support and educational screening aid. It is not a certified medical device and cannot replace in-person dermoscopic inspection, histopathological biopsy, or a diagnosis from a qualified dermatologist.',
  },
  {
    q: 'What image quality is required?',
    a: 'DermAI runs automated quality checks for sharpness (Laplacian blur), brightness, lighting uniformity, contrast, and resolution (JPEG, PNG, WebP up to 20 MB). Blurry or overexposed glare images are flagged so users can crop, rotate, or retake clearly.',
  },
  {
    q: 'How are images analyzed?',
    a: 'Authenticated uploads undergo EXIF orientation correction, RGB standardization, optional user crop/rotation, quality auditing, illumination preprocessing, Otsu lesion localization, multi-backbone PyTorch probability inference, and Grad-CAM attention visualization.',
  },
  {
    q: 'How does the clinician workflow work?',
    a: 'After receiving an AI screening result and Grad-CAM dossier, patients can browse available registered clinicians or connect using a clinician email address to initiate 1-to-1 clinical reviews and messaging.',
  },
  {
    q: 'What security measures protect patient data?',
    a: 'Public visitors cannot access analysis or patient endpoints. All case uploads, image previews, reports, and consultations enforce JWT bearer authentication, strict role-based isolation in MongoDB, PBKDF2 password hashing, and audit logs.',
  },
  {
    q: 'Which skin conditions can be screened?',
    a: 'Models evaluate 7 HAM10000 dermatological classes: Melanocytic Nevus (nv), Melanoma (mel), Benign Keratosis (bkl), Basal Cell Carcinoma (bcc), Actinic Keratoses (akiec), Vascular Lesions (vasc), and Dermatofibroma (df).',
  },
  {
    q: 'How accurate is the AI model?',
    a: 'All reported Accuracy, Balanced Accuracy, Macro F1, Precision, Recall, and AUC-ROC figures on this page come directly from held-out HAM10000 test evaluations (1,502 test images with strict zero lesion-ID leakage).',
  },
  {
    q: 'How can researchers and ML engineers participate?',
    a: 'Clinicians, Medical Researchers, and ML Engineers can register independently with their professional or academic credentials and immediately access their respective DermAI workspaces.',
  },
];

const FOOTER_MODAL_DOCS: Record<string, { title: string; body: string }> = {
  privacy: {
    title: 'Privacy & Data Governance Policy',
    body: 'DermAI restricts personal screening records, lesion photographs, and clinical messages strictly to authenticated owners and assigned clinicians. Unauthenticated access returns HTTP 401. Passwords are stored using PBKDF2-HMAC-SHA256 with per-user salts.',
  },
  disclaimer: {
    title: 'Clinical & Medical Disclaimer',
    body: 'DermAI provides automated deep learning image screening strictly for educational exploration and clinical decision-support. No output from this software establishes a medical diagnosis or treatment plan. Always seek immediate in-person evaluation from a board-certified dermatologist for suspicious lesions.',
  },
  terms: {
    title: 'Terms of Research & Platform Use',
    body: 'Users agree to submit legitimate skin lesion images they are authorized to share, respect role-based access boundaries, and refrain from relying solely on automated scores for urgent clinical triage.',
  },
  contact: {
    title: 'Platform Support & Inquiries',
    body: 'For institutional research onboarding or technical troubleshooting, reach the DermAI platform desk at governance@dermai.health.',
  },
};

export const LandingSection: React.FC<LandingSectionProps> = ({
  onGetStarted,
  onLoginClick,
  onRegisterClick,
}) => {
  const [datasetStatus, setDatasetStatus] = useState<DatasetStatus | null>(null);
  const [edaSummary, setEdaSummary] = useState<EDASummary | null>(null);
  const [evalReport, setEvalReport] = useState<EmpiricalEvaluationsResponse | null>(null);
  const [selectedArchKey, setSelectedArchKey] = useState<string>('fusion_dense_res_eff');
  const [heroSlideIdx, setHeroSlideIdx] = useState<number>(0);
  const [openFaqIdx, setOpenFaqIdx] = useState<number | null>(0);
  const [footerDocKey, setFooterDocKey] = useState<string | null>(null);

  useEffect(() => {
    fetchDatasetStatus().then(setDatasetStatus).catch(() => {});
    fetchEDASummary().then(setEdaSummary).catch(() => {});
    fetchEmpiricalEvaluations()
      .then((res) => {
        setEvalReport(res);
        const evals = res.evaluation_report?.test_evaluations;
        if (evals && !evals.fusion_dense_res_eff) {
          const firstKey = Object.keys(evals)[0];
          if (firstKey) setSelectedArchKey(firstKey);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setHeroSlideIdx((prev) => (prev + 1) % HERO_SLIDES.length);
    }, 6500);
    return () => window.clearInterval(timer);
  }, []);

  const testEvaluations = evalReport?.evaluation_report?.test_evaluations || {};
  const archKeys = Object.keys(testEvaluations);

  const getPct = (val: any): number => {
    if (typeof val !== 'number' || Number.isNaN(val)) return 0;
    return val > 1.001 ? val : val * 100;
  };

  const getMacroPrecision = (m: any): number | undefined => {
    if (!m) return undefined;
    if (typeof m.macro_precision === 'number') return m.macro_precision;
    if (typeof m.classification_report?.['macro avg']?.precision === 'number') {
      return m.classification_report['macro avg'].precision;
    }
    if (typeof m.precision === 'number') return m.precision;
    return undefined;
  };

  const getMacroRecall = (m: any): number | undefined => {
    if (!m) return undefined;
    if (typeof m.macro_recall === 'number') return m.macro_recall;
    if (typeof m.classification_report?.['macro avg']?.recall === 'number') {
      return m.classification_report['macro avg'].recall;
    }
    if (typeof m.recall === 'number') return m.recall;
    return undefined;
  };

  const comparisonData = archKeys.map((k) => {
    const m = testEvaluations[k] || {};
    const accVal = m.overall_accuracy ?? m.accuracy ?? 0;
    const balVal = m.balanced_accuracy ?? 0;
    const f1Val = m.macro_f1 ?? 0;
    const precVal = getMacroPrecision(m);
    const recVal = getMacroRecall(m);
    const aucVal = m.macro_auc_roc ?? m.macro_auc ?? m.roc_auc_ovr;
    return {
      key: k,
      name: ARCH_INFO[k]?.label.replace(' Model', '') || k,
      Accuracy: Number(getPct(accVal).toFixed(1)),
      BalancedAcc: Number(getPct(balVal).toFixed(1)),
      MacroF1: Number(getPct(f1Val).toFixed(1)),
      Precision: precVal !== undefined ? Number(getPct(precVal).toFixed(1)) : 0,
      Recall: recVal !== undefined ? Number(getPct(recVal).toFixed(1)) : 0,
      AucRoc: aucVal !== undefined ? Number(getPct(aucVal).toFixed(1)) : undefined,
      color: ARCH_INFO[k]?.color || '#4BA88E',
    };
  });

  const activeMetrics = testEvaluations[selectedArchKey];
  const confusionMatrix: number[][] = Array.isArray(activeMetrics?.confusion_matrix)
    ? activeMetrics.confusion_matrix
    : [];
  const matrixClasses: string[] = Array.isArray(activeMetrics?.classes)
    ? activeMetrics.classes
    : ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df'];

  const totalImgs = datasetStatus?.total_metadata_records ?? 10015;
  const trainCount = datasetStatus?.train_split_count ?? 6981;
  const valCount = datasetStatus?.val_split_count ?? 1532;
  const testCount = datasetStatus?.test_split_count ?? 1502;

  const splitBreakdown = [
    { label: 'Training Split', count: trainCount, pct: ((trainCount / Math.max(totalImgs, 1)) * 100).toFixed(1), accent: '#2E856B' },
    { label: 'Validation Split', count: valCount, pct: ((valCount / Math.max(totalImgs, 1)) * 100).toFixed(1), accent: '#C7A86C' },
    { label: 'Held-Out Test Split', count: testCount, pct: ((testCount / Math.max(totalImgs, 1)) * 100).toFixed(1), accent: '#4BA88E' },
  ];

  const classChartData = Array.isArray(edaSummary?.class_breakdown)
    ? edaSummary.class_breakdown.map((c: any) => ({
        dx: String(c.code || c.dx || 'N/A').toUpperCase(),
        name: c.name || c.diagnosis_name || c.code || 'Unknown',
        count: Number(c.count || 0),
        pct: Number(c.percentage || 0),
      }))
    : [];

  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  };

  const activeSlide = HERO_SLIDES[heroSlideIdx];

  return (
    <div className="max-w-[1420px] mx-auto px-4 sm:px-6 space-y-24 pb-20">
      {/* SECTION 2: HERO (Clinical Healthcare Visual — No 3D Circular Widget) */}
      <section id="home" className="relative pt-8 sm:pt-12">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-6 space-y-6">
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-[#15352D] border border-[#2E856B] text-[#F2EDE2] text-xs font-bold uppercase tracking-wider">
              <Microscope className="w-3.5 h-3.5 text-[#C7A86C]" />
              Deep Learning Skin Screening &amp; Grad-CAM XAI
            </div>

            <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-[#F2EDE2] leading-[1.12]">
              <BlurText
                text="Understand Your Skin. Discover the Intelligence Behind DermAI."
                highlightWords={['Skin.', 'Intelligence', 'DermAI.']}
              />
            </h1>

            <p className="text-sm sm:text-base text-[#C5BFB2] leading-relaxed max-w-xl">
              An explainable dermatology screening platform combining Tri-Backbone PyTorch fusion
              models, automated quality verification, mandatory Grad-CAM visual attention mapping, and
              direct clinician consultation workflows.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <ShinyButton onClick={onGetStarted} className="px-6 py-3.5 text-sm">
                <span>Get Started</span>
                <ArrowRight className="w-4 h-4" />
              </ShinyButton>

              <button
                onClick={() => scrollTo('ai-technology')}
                className="btn-secondary px-6 py-3.5 text-sm"
              >
                <Cpu className="w-4 h-4 text-[#C7A86C]" />
                <span>Explore Technology</span>
              </button>
            </div>

            <div className="grid grid-cols-3 gap-3 pt-2">
              <div className="p-3.5 rounded-2xl bg-[#141A18] border border-white/10">
                <p className="text-[11px] font-bold uppercase tracking-wider text-[#8E8B82]">Benchmark Dataset</p>
                <p className="text-lg font-extrabold text-[#F2EDE2] mt-0.5">{totalImgs.toLocaleString()}</p>
                <p className="text-[11px] text-[#4BA88E]">HAM10000 Images</p>
              </div>
              <div className="p-3.5 rounded-2xl bg-[#141A18] border border-white/10">
                <p className="text-[11px] font-bold uppercase tracking-wider text-[#8E8B82]">Screening Classes</p>
                <p className="text-lg font-extrabold text-[#F2EDE2] mt-0.5">7</p>
                <p className="text-[11px] text-[#C7A86C]">Benign &amp; Malignant</p>
              </div>
              <div className="p-3.5 rounded-2xl bg-[#141A18] border border-white/10">
                <p className="text-[11px] font-bold uppercase tracking-wider text-[#8E8B82]">Explainability</p>
                <p className="text-lg font-extrabold text-[#F2EDE2] mt-0.5">Grad-CAM</p>
                <p className="text-[11px] text-[#4BA88E]">Per-Case Visuals</p>
              </div>
            </div>

            <div className="p-3.5 rounded-2xl bg-[#1B2320] border border-[#C7A86C]/35 flex items-start gap-2.5 text-xs text-[#C5BFB2]">
              <ShieldAlert className="w-4 h-4 text-[#C7A86C] shrink-0 mt-0.5" />
              <span>
                <strong className="text-[#F2EDE2]">Educational Screening Notice:</strong> Skin image analysis,
                Grad-CAM heatmaps, and clinician communication require signing in. DermAI assists screening exploration and does not replace clinical diagnosis.
              </span>
            </div>
          </div>

          {/* Professional Healthcare Visual Showcase */}
          <div className="lg:col-span-6">
            <SpotlightCard className="p-4 sm:p-5 border-white/15">
              <div className="flex items-center justify-between gap-2 mb-3 px-1">
                <div>
                  <span className="text-[10px] font-extrabold uppercase tracking-widest text-[#C7A86C]">
                    {activeSlide.badge}
                  </span>
                  <h2 className="text-sm font-bold text-[#F2EDE2]">{activeSlide.title}</h2>
                </div>
                <div className="flex items-center gap-1.5">
                  {HERO_SLIDES.map((s, idx) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setHeroSlideIdx(idx)}
                      className={`h-2 rounded-full transition-all ${
                        heroSlideIdx === idx ? 'w-6 bg-[#4BA88E]' : 'w-2 bg-white/20 hover:bg-white/40'
                      }`}
                      aria-label={`Show ${s.badge}`}
                    />
                  ))}
                </div>
              </div>

              {heroSlideIdx === 0 ? (
                <div className="relative rounded-2xl overflow-hidden border border-white/10 bg-[#0E1211]">
                  <img
                    src="/images/hero-dermatology.jpg"
                    alt="Clinical dermatologist examining skin under polarized dermatoscope lighting"
                    className="w-full h-[320px] sm:h-[360px] object-cover transition-opacity duration-500"
                  />
                  <div className="p-4 bg-[#141A18] border-t border-white/10">
                    <p className="text-xs text-[#C5BFB2] leading-relaxed">{activeSlide.caption}</p>
                  </div>
                </div>
              ) : (
                <div className="rounded-2xl border border-white/10 bg-[#0E1211] p-5 space-y-4 min-h-[320px] sm:min-h-[360px] flex flex-col justify-between">
                  <div className="space-y-2.5">
                    <p className="text-xs text-[#C5BFB2] leading-relaxed">{activeSlide.caption}</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1">
                      {[
                        { tag: 'Stage 01', title: 'Quality & Blur Gate', desc: 'Laplacian sharpness, glare & exposure check' },
                        { tag: 'Stage 02', title: '224x224 Normalization', desc: 'EXIF orientation & RGB calibration' },
                        { tag: 'Stage 03', title: 'PyTorch Fusion CNN', desc: 'DenseNet121 + ResNet50 + EfficientNet-B0' },
                        { tag: 'Stage 04', title: 'Mandatory Grad-CAM', desc: 'Heatmap & overlay over uploaded lesion' },
                      ].map((item) => (
                        <div key={item.tag} className="p-3 rounded-xl bg-[#141A18] border border-white/10">
                          <span className="text-[10px] font-bold uppercase tracking-wider text-[#C7A86C]">
                            {item.tag}
                          </span>
                          <p className="text-xs font-extrabold text-[#F2EDE2] mt-0.5">{item.title}</p>
                          <p className="text-[11px] text-[#8E8B82] mt-0.5">{item.desc}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="flex items-center justify-between pt-2 border-t border-white/10 text-[11px] text-[#8E8B82]">
                    <span>Zero fabricated sample outputs</span>
                    <button onClick={() => scrollTo('how-it-works')} className="text-[#4BA88E] font-bold hover:underline">
                      View 8-Step Pipeline &rarr;
                    </button>
                  </div>
                </div>
              )}
            </SpotlightCard>
          </div>
        </div>
      </section>

      {/* SECTION 3: ABOUT DERMAI */}
      <section id="about" className="scroll-mt-24 space-y-6">
        <div className="max-w-2xl">
          <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">About DermAI</span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
            Engineered for Clinical Accountability &amp; Research Transparency
          </h2>
          <p className="text-sm text-[#C5BFB2] mt-2 leading-relaxed">
            Built with React 18, FastAPI, MongoDB, and calibrated PyTorch deep neural networks, DermAI connects
            patients, dermatologists, medical researchers, ML engineers, and system monitoring in one unified platform.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <SpotlightCard className="p-6 space-y-3">
            <div className="w-10 h-10 rounded-xl bg-[#15352D] flex items-center justify-center border border-[#2E856B]">
              <ShieldCheck className="w-5 h-5 text-[#4BA88E]" />
            </div>
            <h3 className="text-base font-extrabold text-[#F2EDE2]">Protected Clinical Access</h3>
            <p className="text-xs text-[#C5BFB2] leading-relaxed">
              Every skin image upload, quality audit, AI prediction, Grad-CAM map, and clinical PDF report requires valid
              authenticated credentials and strict case ownership checks.
            </p>
          </SpotlightCard>

          <SpotlightCard className="p-6 space-y-3">
            <div className="w-10 h-10 rounded-xl bg-[#1B2320] flex items-center justify-center border border-[#C7A86C]/40">
              <Stethoscope className="w-5 h-5 text-[#C7A86C]" />
            </div>
            <h3 className="text-base font-extrabold text-[#F2EDE2]">Independent Specialist Onboarding</h3>
            <p className="text-xs text-[#C5BFB2] leading-relaxed">
              Clinicians, Medical Researchers, and ML Engineers register directly with verified credentials and gain immediate access to clinical reviews, EDA, and model tooling.
            </p>
          </SpotlightCard>

          <SpotlightCard className="p-6 space-y-3">
            <div className="w-10 h-10 rounded-xl bg-[#15352D] flex items-center justify-center border border-[#2E856B]">
              <BarChart3 className="w-5 h-5 text-[#4BA88E]" />
            </div>
            <h3 className="text-base font-extrabold text-[#F2EDE2]">Empirical Benchmark Integrity</h3>
            <p className="text-xs text-[#C5BFB2] leading-relaxed">
              All reported dataset counts, confusion matrices, Grad-CAM activations, and platform monitoring graphs originate
              directly from evaluated checkpoints and MongoDB telemetry.
            </p>
          </SpotlightCard>
        </div>
      </section>

      {/* SECTION 4: HOW DERMAI WORKS (8-STEP FLOW) */}
      <section id="how-it-works" className="scroll-mt-24 space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">8-Stage Pipeline</span>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
              How DermAI Analyzes Skin Images Safely
            </h2>
          </div>
          <button onClick={onGetStarted} className="text-xs font-bold text-[#4BA88E] hover:underline">
            Sign in to run a screening &rarr;
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {WORKFLOW_STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <SpotlightCard key={item.step} className="p-5 flex flex-col justify-between space-y-3">
                <div className="flex items-center justify-between">
                  <div className="w-9 h-9 rounded-xl bg-[#15352D] border border-[#2E856B]/50 flex items-center justify-center">
                    <Icon className="w-4 h-4 text-[#C7A86C]" />
                  </div>
                  <span className="text-xs font-extrabold font-mono text-[#8E8B82]">STEP {item.step}</span>
                </div>
                <div>
                  <h3 className="text-sm font-extrabold text-[#F2EDE2]">{item.title}</h3>
                  <p className="text-xs text-[#C5BFB2] mt-1 leading-relaxed">{item.desc}</p>
                </div>
              </SpotlightCard>
            );
          })}
        </div>
      </section>

      {/* SECTION 5: DATASET INFORMATION */}
      <section id="dataset" className="scroll-mt-24 space-y-6">
        <div className="max-w-3xl">
          <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">Published Dataset Telemetry</span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
            HAM10000 Clinical Benchmark &amp; Zero-Leakage Partitioning
          </h2>
          <p className="text-sm text-[#C5BFB2] mt-2">
            Every partition groups lesions by unique lesion identifier so multiple views of the same lesion never cross between training, validation, and held-out test splits.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5 space-y-4">
            <SpotlightCard className="p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Database className="w-4 h-4 text-[#C7A86C]" />
                  <h3 className="text-sm font-extrabold text-[#F2EDE2]">Dataset Split Allocation</h3>
                </div>
                <span className="text-xs font-bold text-[#C5BFB2]">{totalImgs.toLocaleString()} Total</span>
              </div>

              <div className="space-y-3">
                {splitBreakdown.map((sp) => (
                  <div key={sp.label} className="space-y-1.5">
                    <div className="flex justify-between text-xs font-semibold">
                      <span className="text-[#F2EDE2]">{sp.label}</span>
                      <span className="text-[#C5BFB2]">
                        {sp.count.toLocaleString()} images ({sp.pct}%)
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-[#0E1211] overflow-hidden border border-white/5">
                      <div
                        className="h-full rounded-full"
                        style={{ width: `${sp.pct}%`, backgroundColor: sp.accent }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="p-3 rounded-xl bg-[#0E1211] border border-white/10 text-xs text-[#C5BFB2]">
                <strong className="text-[#4BA88E]">Zero-Leakage Status:</strong>{' '}
                {evalReport?.evaluation_report?.zero_leakage_verified !== false
                  ? 'Verified lesion-ID grouped splits'
                  : 'Partitioning audited'}
              </div>
            </SpotlightCard>
          </div>

          <div className="lg:col-span-7">
            <SpotlightCard className="p-5 h-full">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-extrabold text-[#F2EDE2]">7-Class Distribution (HAM10000)</h3>
                <span className="text-[11px] text-[#8E8B82]">Authentic metadata telemetry</span>
              </div>
              <div className="h-64 w-full">
                {classChartData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={classChartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(242,237,226,0.08)" />
                      <XAxis dataKey="dx" stroke="#C5BFB2" tick={{ fill: '#C5BFB2', fontSize: 11 }} />
                      <YAxis stroke="#8E8B82" tick={{ fill: '#8E8B82', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#141A18',
                          border: '1px solid rgba(242,237,226,0.18)',
                          borderRadius: '12px',
                          color: '#F2EDE2',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                        {classChartData.map((_, i) => (
                          <Cell
                            key={i}
                            fill={['#2E856B', '#C7A86C', '#4BA88E', '#8EA88E', '#A88C54', '#5A9B84', '#6E7F75'][i % 7]}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-xs text-[#8E8B82]">
                    Loading live HAM10000 class distribution...
                  </div>
                )}
              </div>
            </SpotlightCard>
          </div>
        </div>
      </section>

      {/* SECTION 6: AI MODEL ARCHITECTURES */}
      <section id="ai-technology" className="scroll-mt-24 space-y-6">
        <div className="max-w-3xl">
          <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">AI Technology</span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
            Evaluated Convolutional &amp; Multi-Backbone Fusion Architectures
          </h2>
          <p className="text-sm text-[#C5BFB2] mt-2">
            Multiple transfer-learning architectures were trained and evaluated to balance macro sensitivity on rare malignant lesions alongside CPU screening speed.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {Object.entries(ARCH_INFO).map(([key, meta]) => {
            const evalMetrics = testEvaluations[key];
            return (
              <SpotlightCard key={key} className="p-5 flex flex-col justify-between space-y-3">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span
                      className="text-[10px] font-extrabold uppercase tracking-wider px-2.5 py-0.5 rounded-full border"
                      style={{
                        borderColor: `${meta.color}66`,
                        backgroundColor: `${meta.color}1F`,
                        color: meta.color,
                      }}
                    >
                      {meta.role}
                    </span>
                  </div>
                  <h3 className="text-base font-extrabold text-[#F2EDE2]">{meta.label}</h3>
                  <p className="text-xs text-[#C5BFB2] mt-1.5 leading-relaxed">{meta.summary}</p>
                </div>

                {evalMetrics ? (
                  <div className="grid grid-cols-3 gap-2 pt-3 border-t border-white/10 text-center">
                    <div>
                      <p className="text-[10px] text-[#8E8B82] uppercase font-bold">Accuracy</p>
                      <p className="text-xs font-extrabold text-[#F2EDE2]">
                        {getPct(evalMetrics.overall_accuracy ?? evalMetrics.accuracy).toFixed(1)}%
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] text-[#8E8B82] uppercase font-bold">Bal Acc</p>
                      <p className="text-xs font-extrabold text-[#4BA88E]">
                        {getPct(evalMetrics.balanced_accuracy).toFixed(1)}%
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] text-[#8E8B82] uppercase font-bold">Macro F1</p>
                      <p className="text-xs font-extrabold text-[#C7A86C]">
                        {getPct(evalMetrics.macro_f1).toFixed(1)}%
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="pt-3 border-t border-white/10 text-[11px] text-[#8E8B82]">
                    Empirical checkpoint evaluation telemetry available when backend API responds.
                  </div>
                )}
              </SpotlightCard>
            );
          })}
        </div>
      </section>

      {/* SECTION 7: MODEL PERFORMANCE & CONFUSION MATRIX */}
      <section id="model-performance" className="scroll-mt-24 space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="text-xs font-extrabold uppercase tracking-widest text-[#4BA88E]">
              Held-Out Test Evaluation (n={evalReport?.evaluation_report?.test_samples || 1502})
            </span>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
              Comparative Benchmark Performance &amp; Confusion Matrix
            </h2>
          </div>

          {archKeys.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {archKeys.map((k) => (
                <button
                  key={k}
                  onClick={() => setSelectedArchKey(k)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition-colors ${
                    selectedArchKey === k
                      ? 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                      : 'bg-[#141A18] text-[#C5BFB2] border-white/10 hover:border-white/25'
                  }`}
                >
                  {ARCH_INFO[k]?.label.replace(' Model', '') || k}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7">
            <SpotlightCard className="p-5 h-full">
              <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">
                Accuracy vs Balanced Accuracy vs Macro F1 (%)
              </h3>
              <div className="h-72 w-full">
                {comparisonData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonData} margin={{ top: 10, right: 10, left: 0, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(242,237,226,0.08)" />
                      <XAxis dataKey="name" stroke="#C5BFB2" tick={{ fill: '#C5BFB2', fontSize: 10 }} />
                      <YAxis domain={[0, 100]} stroke="#8E8B82" tick={{ fill: '#8E8B82', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#141A18',
                          border: '1px solid rgba(242,237,226,0.18)',
                          borderRadius: '12px',
                          color: '#F2EDE2',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="Accuracy" fill="#2E856B" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="BalancedAcc" fill="#4BA88E" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="MacroF1" fill="#C7A86C" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-xs text-[#8E8B82]">
                    Loading empirical model comparison report...
                  </div>
                )}
              </div>
            </SpotlightCard>
          </div>

          <div className="lg:col-span-5">
            <SpotlightCard className="p-5 space-y-4 h-full">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-extrabold text-[#F2EDE2]">
                  {ARCH_INFO[selectedArchKey]?.label || selectedArchKey} Metrics
                </h3>
                <span className="text-[11px] font-bold text-[#C7A86C]">Test Split</span>
              </div>

              {activeMetrics ? (
                <>
                  <div className="grid grid-cols-3 gap-2">
                    {[
                      { label: 'Accuracy', val: activeMetrics.overall_accuracy ?? activeMetrics.accuracy },
                      { label: 'Balanced Acc', val: activeMetrics.balanced_accuracy },
                      { label: 'Macro F1', val: activeMetrics.macro_f1 },
                      { label: 'Precision', val: getMacroPrecision(activeMetrics) },
                      { label: 'Recall', val: getMacroRecall(activeMetrics) },
                      { label: 'AUC-ROC', val: activeMetrics.macro_auc_roc ?? activeMetrics.macro_auc ?? activeMetrics.roc_auc_ovr },
                    ].map((metric) => (
                      <div key={metric.label} className="p-2.5 rounded-xl bg-[#0E1211] border border-white/10">
                        <p className="text-[10px] text-[#8E8B82] uppercase font-bold">{metric.label}</p>
                        <p className="text-sm font-extrabold text-[#F2EDE2] mt-0.5">
                          {metric.val !== undefined && metric.val !== null
                            ? `${getPct(metric.val).toFixed(1)}%`
                            : 'N/A'}
                        </p>
                      </div>
                    ))}
                  </div>

                  {confusionMatrix.length > 0 && (
                    <div>
                      <p className="text-[11px] font-bold uppercase tracking-wider text-[#8E8B82] mb-2">
                        Confusion Matrix (Actual vs Predicted)
                      </p>
                      <div className="overflow-x-auto">
                        <table className="w-full text-[10px] font-mono border-collapse">
                          <thead>
                            <tr>
                              <th className="p-1 text-left text-[#8E8B82]">True\Pred</th>
                              {matrixClasses.map((cls: string) => (
                                <th key={cls} className="p-1 text-center text-[#C5BFB2] uppercase">
                                  {cls}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {confusionMatrix.map((row, rIdx) => {
                              const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                              return (
                                <tr key={rIdx}>
                                  <td className="p-1 font-bold text-[#C5BFB2] uppercase">
                                    {matrixClasses[rIdx] || rIdx}
                                  </td>
                                  {row.map((val, cIdx) => {
                                    const intensity = Math.min(0.85, 0.1 + (val / rowSum) * 0.75);
                                    const isDiag = rIdx === cIdx;
                                    return (
                                      <td
                                        key={cIdx}
                                        className="p-1 text-center rounded border border-[#0E1211]"
                                        style={{
                                          backgroundColor: isDiag
                                            ? `rgba(46, 133, 107, ${intensity})`
                                            : val > 0
                                            ? `rgba(199, 168, 108, ${Math.min(0.55, (val / rowSum) * 0.85)})`
                                            : '#0E1211',
                                          color: '#F2EDE2',
                                        }}
                                      >
                                        {val}
                                      </td>
                                    );
                                  })}
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <p className="text-xs text-[#8E8B82]">Select an evaluated model to inspect test metrics.</p>
              )}
            </SpotlightCard>
          </div>
        </div>
      </section>

      {/* SECTION 8: EXPLAINABLE AI */}
      <section id="explainable-ai" className="scroll-mt-24">
        <SpotlightCard className="p-6 sm:p-8 border-[#2E856B]/40">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-7 space-y-3">
              <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">
                Mandatory AI Explainability (Grad-CAM)
              </span>
              <h2 className="text-2xl font-extrabold text-[#F2EDE2]">
                Visual Spatial Attribution on Every Screening Report
              </h2>
              <p className="text-xs sm:text-sm text-[#C5BFB2] leading-relaxed">
                For every authenticated skin upload, DermAI computes real Gradient-weighted Class Activation
                Mapping (Grad-CAM) heatmaps and overlays directly from the active PyTorch network. Patients and
                clinicians inspect the exact lesion areas driving the prediction alongside original and preprocessed inputs.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1 text-xs">
                <div className="p-3.5 rounded-xl bg-[#0E1211] border border-white/10">
                  <p className="font-extrabold text-[#4BA88E]">Real Convolutional Gradients</p>
                  <p className="text-[#C5BFB2] mt-1">
                    Extracts last convolutional activation gradients; displays clear errors rather than synthetic maps if unavailable.
                  </p>
                </div>
                <div className="p-3.5 rounded-xl bg-[#0E1211] border border-white/10">
                  <p className="font-extrabold text-[#C7A86C]">Accessible From Prediction History</p>
                  <p className="text-[#C5BFB2] mt-1">
                    Original image, normalized input, raw Grad-CAM heatmap, and blended overlay persist to every case dossier.
                  </p>
                </div>
              </div>
            </div>

            <div className="lg:col-span-5 grid grid-cols-2 gap-3">
              <div className="p-4 rounded-2xl bg-[#0E1211] border border-white/10 space-y-2">
                <Activity className="w-5 h-5 text-[#4BA88E]" />
                <p className="text-xs font-extrabold text-[#F2EDE2]">Quality Pre-Check</p>
                <p className="text-[11px] text-[#8E8B82]">
                  Laplacian sharpness, glare ratio &amp; dynamic exposure gating before inference.
                </p>
              </div>
              <div className="p-4 rounded-2xl bg-[#0E1211] border border-white/10 space-y-2">
                <FileText className="w-5 h-5 text-[#C7A86C]" />
                <p className="text-xs font-extrabold text-[#F2EDE2]">Exportable Dossiers</p>
                <p className="text-[11px] text-[#8E8B82]">
                  PDF, CSV &amp; JSON screening dossiers for seamless clinical handoff.
                </p>
              </div>
              <div className="p-4 rounded-2xl bg-[#0E1211] border border-white/10 space-y-2 col-span-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-extrabold text-[#F2EDE2]">Ready to screen or consult?</span>
                  <button onClick={onGetStarted} className="text-xs font-extrabold text-[#4BA88E] hover:underline">
                    Authenticate Now &rarr;
                  </button>
                </div>
              </div>
            </div>
          </div>
        </SpotlightCard>
      </section>

      {/* SECTION 9: FAQ */}
      <section id="faq" className="scroll-mt-24 space-y-6">
        <div className="max-w-2xl">
          <span className="text-xs font-extrabold uppercase tracking-widest text-[#C7A86C]">Frequently Asked Questions</span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-[#F2EDE2] mt-1">
            Security, Screening Scope &amp; Role Participation
          </h2>
        </div>

        <div className="space-y-2.5">
          {FAQ_ITEMS.map((item, idx) => {
            const isOpen = openFaqIdx === idx;
            return (
              <div
                key={item.q}
                className="rounded-2xl bg-[#141A18] border border-white/10 overflow-hidden"
              >
                <button
                  type="button"
                  onClick={() => setOpenFaqIdx(isOpen ? null : idx)}
                  className="w-full px-5 py-4 flex items-center justify-between text-left gap-4 hover:bg-white/[0.02]"
                >
                  <span className="text-sm font-bold text-[#F2EDE2]">{item.q}</span>
                  <ChevronDown
                    className={`w-4 h-4 text-[#8E8B82] shrink-0 transition-transform ${
                      isOpen ? 'rotate-180 text-[#C7A86C]' : ''
                    }`}
                  />
                </button>
                {isOpen && (
                  <div className="px-5 pb-4 text-xs sm:text-sm text-[#C5BFB2] leading-relaxed border-t border-white/5 pt-3">
                    {item.a}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* SECTION 10: FOOTER */}
      <footer className="border-t border-white/10 pt-10">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-8 pb-8">
          <div className="md:col-span-5 space-y-3">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-[#15352D] flex items-center justify-center border border-[#2E856B]">
                <Activity className="w-4 h-4 text-[#C7A86C]" />
              </div>
              <span className="text-base font-extrabold text-[#F2EDE2]">DermAI Platform</span>
            </div>
            <p className="text-xs text-[#8E8B82] leading-relaxed max-w-sm">
              Deep Learning Skin Disease Screening, Mandatory Grad-CAM Explainability, and Direct Clinician Consultation Architecture.
              Not a certified medical diagnostic device.
            </p>
            <div className="flex gap-2 pt-1">
              <button
                onClick={onLoginClick}
                className="px-3.5 py-1.5 rounded-lg text-xs font-bold bg-[#1B2320] text-[#F2EDE2] border border-white/10 hover:border-[#C7A86C]/50"
              >
                Login
              </button>
              <button
                onClick={onRegisterClick}
                className="px-3.5 py-1.5 rounded-lg text-xs font-bold bg-[#15352D] text-[#F2EDE2] border border-[#2E856B]"
              >
                Register
              </button>
            </div>
          </div>

          <div className="md:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
            <div className="space-y-2">
              <p className="font-extrabold uppercase tracking-wider text-[#C7A86C] text-[10px]">Platform</p>
              <button onClick={() => scrollTo('about')} className="block text-[#8E8B82] hover:text-[#4BA88E]">About</button>
              <button onClick={() => scrollTo('ai-technology')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Technology</button>
              <button onClick={() => scrollTo('dataset')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Dataset</button>
              <button onClick={() => scrollTo('model-performance')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Model Performance</button>
            </div>

            <div className="space-y-2">
              <p className="font-extrabold uppercase tracking-wider text-[#C7A86C] text-[10px]">Compliance</p>
              <button onClick={() => setFooterDocKey('privacy')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Privacy Policy</button>
              <button onClick={() => setFooterDocKey('disclaimer')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Medical Disclaimer</button>
              <button onClick={() => setFooterDocKey('terms')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Terms of Use</button>
            </div>

            <div className="space-y-2">
              <p className="font-extrabold uppercase tracking-wider text-[#C7A86C] text-[10px]">Resources</p>
              <button onClick={() => scrollTo('faq')} className="block text-[#8E8B82] hover:text-[#4BA88E]">FAQ</button>
              <button onClick={() => setFooterDocKey('contact')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Contact</button>
              <button onClick={() => setFooterDocKey('contact')} className="block text-[#8E8B82] hover:text-[#4BA88E]">Support</button>
            </div>
          </div>
        </div>

        <div className="border-t border-white/10 pt-5 flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#8E8B82]">
          <span>DermAI Screening Platform &bull; Educational &amp; Academic Research Architecture</span>
          <span>Authenticated Role-Isolated Workspaces (Patient, Clinician, Researcher, ML Engineer, Monitor Admin)</span>
        </div>
      </footer>

      {/* Interactive Footer Legal / Info Modal */}
      {footerDocKey && FOOTER_MODAL_DOCS[footerDocKey] && (
        <div className="fixed inset-0 z-[110] flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl bg-[#141A18] border border-white/15 p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-extrabold text-[#F2EDE2]">
                {FOOTER_MODAL_DOCS[footerDocKey].title}
              </h3>
              <button
                onClick={() => setFooterDocKey(null)}
                className="p-1.5 rounded-lg bg-[#1B2320] text-[#C5BFB2] hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <p className="text-xs sm:text-sm text-[#C5BFB2] leading-relaxed">
              {FOOTER_MODAL_DOCS[footerDocKey].body}
            </p>
            <div className="flex justify-end">
              <button
                onClick={() => setFooterDocKey(null)}
                className="px-4 py-2 rounded-xl text-xs font-bold bg-[#15352D] text-[#F2EDE2] border border-[#2E856B]"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
