import React, { useState, useEffect } from 'react';
import {
  Lock,
  Mail,
  User as UserIcon,
  AlertCircle,
  RefreshCw,
  X,
  Activity,
  CheckCircle2,
  KeyRound,
  ArrowLeft,
  ShieldCheck,
  Eye,
  EyeOff,
  Stethoscope,
  Building2,
  Phone,
  Award,
  FlaskConical,
  Cpu,
  FileUp,
  UserCheck,
} from 'lucide-react';
import {
  loginUser,
  registerPatient,
  registerClinician,
  registerResearcher,
  registerMLEngineer,
  uploadVerificationDocument,
  forgotPassword,
  resetPassword,
  User,
  LoginPortal,
} from '../api';
import { DermaCellularVisual } from './ui/DermaCellularVisual';
import { ShinyButton } from './ui/ShinyButton';

interface AuthModalProps {
  isOpen: boolean;
  onClose: () => void;
  onAuthSuccess: (user: User) => void;
  initialPortal?: LoginPortal;
  initialMode?: 'login' | 'register';
}

type AuthMode =
  | 'login'
  | 'register_patient'
  | 'register_clinician'
  | 'register_researcher'
  | 'register_ml_engineer'
  | 'forgot_password'
  | 'reset_password';

interface PortalCardConfig {
  id: LoginPortal;
  title: string;
  subtitle: string;
  badge: string;
  icon: React.ComponentType<{ className?: string }>;
  accentClass: string;
}

const LOGIN_PORTALS: PortalCardConfig[] = [
  {
    id: 'patient',
    title: 'Patient Portal',
    subtitle: 'Skin screening, Grad-CAM XAI & care chat',
    badge: 'Patient',
    icon: UserIcon,
    accentClass: 'border-[#2E856B] bg-[#15352D]',
  },
  {
    id: 'clinician',
    title: 'Clinician Portal',
    subtitle: 'Patient requests, reviews & messaging',
    badge: 'Clinician',
    icon: Stethoscope,
    accentClass: 'border-[#2E856B] bg-[#15352D]',
  },
  {
    id: 'research',
    title: 'Research & ML Portal',
    subtitle: 'Dataset EDA, training & model deployment',
    badge: 'Research / ML',
    icon: FlaskConical,
    accentClass: 'border-[#C7A86C]/65 bg-[#15352D]',
  },
  {
    id: 'admin',
    title: 'Administrator',
    subtitle: 'Platform monitoring, analytics & audit logs',
    badge: 'Monitor',
    icon: ShieldCheck,
    accentClass: 'border-[#C7A86C]/65 bg-[#15352D]',
  },
];

const REGISTER_ROLES: Array<{
  mode: AuthMode;
  label: string;
  sublabel: string;
  icon: React.ComponentType<{ className?: string }>;
  approvalNote: string;
}> = [
  {
    mode: 'register_patient',
    label: 'Patient',
    sublabel: 'Skin screening & consultations',
    icon: UserIcon,
    approvalNote: 'Immediate access',
  },
  {
    mode: 'register_clinician',
    label: 'Clinician',
    sublabel: 'Medical license verified fields',
    icon: Stethoscope,
    approvalNote: 'Immediate access',
  },
  {
    mode: 'register_researcher',
    label: 'Medical Researcher',
    sublabel: 'Academic dataset & eval access',
    icon: FlaskConical,
    approvalNote: 'Immediate access',
  },
  {
    mode: 'register_ml_engineer',
    label: 'ML Engineer',
    sublabel: 'Model registry & deployment',
    icon: Cpu,
    approvalNote: 'Immediate access',
  },
];

export const AuthModal: React.FC<AuthModalProps> = ({
  isOpen,
  onClose,
  onAuthSuccess,
  initialPortal = 'patient',
  initialMode = 'login',
}) => {
  const [selectedPortal, setSelectedPortal] = useState<LoginPortal>(initialPortal);
  const [mode, setMode] = useState<AuthMode>(initialMode === 'register' ? 'register_patient' : 'login');

  // Shared credentials
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);

  // Patient fields
  const [fullName, setFullName] = useState('');
  const [phone, setPhone] = useState('');
  const [age, setAge] = useState('');
  const [gender, setGender] = useState('Prefer not to say');
  const [medicalHistory, setMedicalHistory] = useState('');
  const [consentAccepted, setConsentAccepted] = useState(false);

  // Clinician fields
  const [medicalQualification, setMedicalQualification] = useState('');
  const [specialization, setSpecialization] = useState('Dermatology');
  const [medicalRegistrationNumber, setMedicalRegistrationNumber] = useState('');
  const [yearsOfExperience, setYearsOfExperience] = useState('');
  const [clinicName, setClinicName] = useState('');

  // Researcher & ML Engineer fields
  const [educationalQualification, setEducationalQualification] = useState('');
  const [institution, setInstitution] = useState('');
  const [researchSpecialization, setResearchSpecialization] = useState('');
  const [researchInterests, setResearchInterests] = useState('');
  const [technicalSkills, setTechnicalSkills] = useState('');
  const [organization, setOrganization] = useState('');

  // Optional credential verification file for Clinician / Researcher / ML Engineer
  const [credentialDocFile, setCredentialDocFile] = useState<File | null>(null);

  // Password reset
  const [resetToken, setResetToken] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [showNewPassword, setShowNewPassword] = useState(false);

  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen) {
      setSelectedPortal(initialPortal);
      setMode(initialMode === 'register' ? 'register_patient' : 'login');
      setError(null);
      setSuccessMessage(null);
    }
  }, [isOpen, initialPortal, initialMode]);

  if (!isOpen) return null;

  const resetFeedback = () => {
    setError(null);
    setSuccessMessage(null);
  };

  const validateSharedCredentials = (emailVal: string, pwd: string, confirmPwd: string) => {
    if (!emailVal.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailVal.trim())) {
      throw new Error('Please enter a valid email address.');
    }
    if (pwd.length < 6) {
      throw new Error('Password must be at least 6 characters long.');
    }
    if (pwd !== confirmPwd) {
      throw new Error('Passwords do not match.');
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    resetFeedback();
    setLoading(true);

    try {
      if (mode === 'login') {
        if (!email.trim() || !password) {
          throw new Error('Please enter both your email address and password.');
        }
        const authData = await loginUser(email.trim(), password, selectedPortal);
        onAuthSuccess(authData.user);
        onClose();
      } else if (mode === 'register_patient') {
        if (fullName.trim().length < 2) throw new Error('Please enter your full name.');
        if (phone.trim().length < 7) throw new Error('Please enter a valid contact phone number.');
        const parsedAge = Number(age);
        if (!age || Number.isNaN(parsedAge) || parsedAge < 1 || parsedAge > 120) {
          throw new Error('Please enter a valid age between 1 and 120.');
        }
        if (!consentAccepted) {
          throw new Error('Please confirm educational skin screening & privacy consent to continue.');
        }
        validateSharedCredentials(email, password, confirmPassword);

        const authData = await registerPatient({
          full_name: fullName.trim(),
          email: email.trim(),
          phone: phone.trim(),
          age: parsedAge,
          gender,
          medical_history: medicalHistory.trim() || undefined,
          consent: consentAccepted,
          password,
          confirm_password: confirmPassword,
        });
        onAuthSuccess(authData.user);
        onClose();
      } else if (mode === 'register_clinician') {
        if (fullName.trim().length < 2) throw new Error('Please enter your full legal name.');
        if (phone.trim().length < 7) throw new Error('Please enter a valid clinical contact phone.');
        if (medicalQualification.trim().length < 2) throw new Error('Please enter your medical qualification.');
        if (specialization.trim().length < 2) throw new Error('Please enter your specialization.');
        if (medicalRegistrationNumber.trim().length < 3) throw new Error('Please enter your medical registration number.');
        const parsedYears = Number(yearsOfExperience);
        if (yearsOfExperience === '' || Number.isNaN(parsedYears) || parsedYears < 0 || parsedYears > 75) {
          throw new Error('Please enter valid years of clinical experience.');
        }
        if (clinicName.trim().length < 2) throw new Error('Please enter your hospital or clinic name.');
        validateSharedCredentials(email, password, confirmPassword);

        const authData = await registerClinician({
          full_name: fullName.trim(),
          email: email.trim(),
          phone: phone.trim(),
          medical_qualification: medicalQualification.trim(),
          specialization: specialization.trim(),
          medical_registration_number: medicalRegistrationNumber.trim(),
          years_of_experience: parsedYears,
          clinic_name: clinicName.trim(),
          verification_document_name: credentialDocFile?.name,
          password,
          confirm_password: confirmPassword,
        });
        if (credentialDocFile) {
          try {
            await uploadVerificationDocument(credentialDocFile);
          } catch {
            // non-fatal; account exists in pending state
          }
        }
        onAuthSuccess(authData.user);
        onClose();
      } else if (mode === 'register_researcher') {
        if (fullName.trim().length < 2) throw new Error('Please enter your full name.');
        if (educationalQualification.trim().length < 2) throw new Error('Please enter your educational qualification.');
        if (institution.trim().length < 2) throw new Error('Please enter your institution or university.');
        if (researchSpecialization.trim().length < 2) throw new Error('Please enter your research specialization.');
        validateSharedCredentials(email, password, confirmPassword);

        const authData = await registerResearcher({
          full_name: fullName.trim(),
          email: email.trim(),
          phone: phone.trim() || undefined,
          educational_qualification: educationalQualification.trim(),
          institution: institution.trim(),
          research_specialization: researchSpecialization.trim(),
          research_interests: researchInterests.trim() || undefined,
          verification_document_name: credentialDocFile?.name,
          password,
          confirm_password: confirmPassword,
        });
        if (credentialDocFile) {
          try {
            await uploadVerificationDocument(credentialDocFile);
          } catch {
            // non-fatal
          }
        }
        onAuthSuccess(authData.user);
        onClose();
      } else if (mode === 'register_ml_engineer') {
        if (fullName.trim().length < 2) throw new Error('Please enter your full name.');
        if (educationalQualification.trim().length < 2) throw new Error('Please enter your educational qualification.');
        if (technicalSkills.trim().length < 2) throw new Error('Please list your technical skills (e.g., PyTorch, Computer Vision).');
        const parsedYears = Number(yearsOfExperience);
        if (yearsOfExperience === '' || Number.isNaN(parsedYears) || parsedYears < 0 || parsedYears > 60) {
          throw new Error('Please enter valid years of engineering experience.');
        }
        if (organization.trim().length < 2) throw new Error('Please enter your organization or lab.');
        validateSharedCredentials(email, password, confirmPassword);

        const skillsArr = technicalSkills
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);

        const authData = await registerMLEngineer({
          full_name: fullName.trim(),
          email: email.trim(),
          phone: phone.trim() || undefined,
          educational_qualification: educationalQualification.trim(),
          technical_skills: skillsArr,
          years_of_experience: parsedYears,
          organization: organization.trim(),
          verification_document_name: credentialDocFile?.name,
          password,
          confirm_password: confirmPassword,
        });
        if (credentialDocFile) {
          try {
            await uploadVerificationDocument(credentialDocFile);
          } catch {
            // non-fatal
          }
        }
        onAuthSuccess(authData.user);
        onClose();
      } else if (mode === 'forgot_password') {
        if (!email.trim()) throw new Error('Please enter your registered email address.');
        const res = await forgotPassword(email.trim());
        setSuccessMessage(res.message);
        if (res.reset_token) setResetToken(res.reset_token);
        setMode('reset_password');
      } else if (mode === 'reset_password') {
        if (!resetToken.trim() || !newPassword) throw new Error('Please enter reset token and new password.');
        if (newPassword.length < 6) throw new Error('New password must be at least 6 characters.');
        const res = await resetPassword(resetToken.trim(), newPassword);
        setSuccessMessage(res.message + ' Sign in with your new password.');
        setMode('login');
        setPassword('');
      }
    } catch (err: any) {
      setError(err.message || 'Authentication error. Please review your entries.');
    } finally {
      setLoading(false);
    }
  };

  const isRegisterMode = mode.startsWith('register_');

  const inputClass =
    'w-full bg-[#0B0F0E] border border-white/15 rounded-xl px-3.5 py-2.5 text-sm text-[#F1F5F3] placeholder-[#7F9188] focus:outline-none focus:border-[#2BB686] transition-colors';

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center p-4 bg-[#070A09]/85 backdrop-blur-md animate-in fade-in duration-200 overflow-y-auto">
      <div className="relative w-full max-w-5xl bg-[#121816] border border-white/15 rounded-3xl shadow-2xl overflow-hidden grid grid-cols-1 lg:grid-cols-12 my-4">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 z-20 p-2 rounded-full bg-[#18211E] hover:bg-white/10 text-[#B7C4BD] hover:text-white transition-colors border border-white/10"
          aria-label="Close authentication modal"
        >
          <X className="w-5 h-5" />
        </button>

        {/* Left Side: Dark Cellular Narrative & Security Governance */}
        <div className="hidden lg:flex lg:col-span-4 relative flex-col justify-between bg-gradient-to-br from-[#0E1614] via-[#121D19] to-[#172822] p-7 border-r border-white/10 overflow-hidden">
          <div className="absolute inset-0 opacity-35 pointer-events-none">
            <DermaCellularVisual />
          </div>

          <div className="relative z-10 flex items-center gap-3">
            <div className="p-2.5 bg-gradient-to-br from-[#173F35] to-[#2BB686] rounded-xl shadow-lg border border-[#3DD3A1]/30">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <h3 className="text-base font-extrabold text-[#F1F5F3]">DermAI Security</h3>
              <p className="text-[10px] font-bold text-[#3DD3A1] uppercase tracking-widest">
                Authenticated Clinical Vault
              </p>
            </div>
          </div>

          <div className="relative z-10 space-y-4 my-6">
            <div className="p-4 rounded-2xl bg-[#0E1211] border border-white/10 space-y-2">
              <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#15352D] text-[#C7A86C] text-[10px] font-bold uppercase tracking-wider border border-[#2E856B]">
                <ShieldCheck className="w-3.5 h-3.5" /> Role-Isolated Security
              </div>
              <h4 className="text-sm font-extrabold text-[#F2EDE2]">
                {isRegisterMode ? 'Independent Role Registration' : '5 Clinical & Monitoring Portals'}
              </h4>
              <p className="text-xs text-[#C5BFB2] leading-relaxed">
                {isRegisterMode
                  ? 'Patients, Clinicians, Medical Researchers, and ML Engineers register directly with role eligibility validation and gain immediate workspace access.'
                  : 'All lesion uploads, Grad-CAM explainability visualizations, consultations, and model deployments remain protected behind authenticated MongoDB access controls.'}
              </p>
            </div>

            <div className="space-y-2 text-[11px] font-medium text-[#C5BFB2]">
              <div className="p-3 rounded-xl bg-[#0E1211]/85 border border-white/10 flex items-center gap-2.5">
                <UserCheck className="w-4 h-4 text-[#4BA88E] shrink-0" />
                <span>Direct access for Clinicians, Researchers &amp; ML Engineers</span>
              </div>
              <div className="p-3 rounded-xl bg-[#0E1211]/85 border border-white/10 flex items-center gap-2.5">
                <Lock className="w-4 h-4 text-[#C7A86C] shrink-0" />
                <span>Administrator portal restricted from public self-registration</span>
              </div>
            </div>
          </div>

          <div className="relative z-10 text-[11px] text-[#7F9188] border-t border-white/10 pt-3">
            Administrator accounts cannot be self-registered publicly. Sign in directly if you are the platform Administrator.
          </div>
        </div>

        {/* Right Side: Interactive Portals & Tailored Forms */}
        <div className="lg:col-span-8 p-6 sm:p-8 flex flex-col justify-between bg-[#121816] max-h-[88vh] overflow-y-auto">
          <div>
            {mode === 'login' ? (
              <div className="mb-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <h2 className="text-xl sm:text-2xl font-extrabold text-[#F1F5F3] tracking-tight">
                      Sign In to DermAI
                    </h2>
                    <p className="text-xs text-[#7F9188]">
                      Choose your designated workspace portal below.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setMode('register_patient');
                      resetFeedback();
                    }}
                    className="text-xs font-extrabold text-[#3DD3A1] hover:underline"
                  >
                    Create Account / Register &rarr;
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {LOGIN_PORTALS.map((portal) => {
                    const Icon = portal.icon;
                    const active = selectedPortal === portal.id;
                    return (
                      <button
                        key={portal.id}
                        type="button"
                        onClick={() => {
                          setSelectedPortal(portal.id);
                          resetFeedback();
                        }}
                        className={`text-left p-3.5 rounded-2xl border transition-all ${
                          active ? portal.accentClass : 'bg-[#0B0F0E] border-white/10 hover:border-white/25'
                        }`}
                      >
                        <div className="flex items-center justify-between mb-1">
                          <div className="flex items-center gap-2">
                            <Icon className="w-4 h-4 text-[#F1F5F3]" />
                            <span className="text-xs font-extrabold text-[#F1F5F3]">{portal.title}</span>
                          </div>
                          <span className="text-[9px] font-extrabold uppercase tracking-wider px-2 py-0.5 rounded-full bg-white/10 text-[#B7C4BD]">
                            {portal.badge}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#7F9188]">{portal.subtitle}</p>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="mb-5">
                <button
                  type="button"
                  onClick={() => {
                    setMode('login');
                    resetFeedback();
                  }}
                  className="inline-flex items-center gap-1.5 text-xs font-bold text-[#7F9188] hover:text-[#3DD3A1] mb-3"
                >
                  <ArrowLeft className="w-3.5 h-3.5" /> Back to Sign In
                </button>

                {isRegisterMode && (
                  <>
                    <h2 className="text-xl font-extrabold text-[#F1F5F3] tracking-tight mb-1">
                      Register for DermAI Workspace Access
                    </h2>
                    <p className="text-xs text-[#7F9188] mb-3">
                      Select your role. Administrator accounts cannot be self-registered.
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mb-4">
                      {REGISTER_ROLES.map((r) => {
                        const Icon = r.icon;
                        const active = mode === r.mode;
                        return (
                          <button
                            key={r.mode}
                            type="button"
                            onClick={() => {
                              setMode(r.mode);
                              resetFeedback();
                            }}
                            className={`p-2.5 rounded-xl border text-left transition-all ${
                              active
                                ? 'bg-[#173F35]/60 border-[#2BB686] text-[#F1F5F3]'
                                : 'bg-[#0B0F0E] border-white/10 text-[#B7C4BD] hover:border-white/25'
                            }`}
                          >
                            <div className="flex items-center gap-1.5 mb-1">
                              <Icon className="w-3.5 h-3.5 text-[#3DD3A1]" />
                              <span className="text-xs font-extrabold">{r.label}</span>
                            </div>
                            <p className="text-[10px] text-[#7F9188] leading-tight">{r.approvalNote}</p>
                          </button>
                        );
                      })}
                    </div>
                  </>
                )}

                {mode === 'forgot_password' && (
                  <h2 className="text-xl font-extrabold text-[#F1F5F3]">Recover Account Access</h2>
                )}
                {mode === 'reset_password' && (
                  <h2 className="text-xl font-extrabold text-[#F1F5F3]">Reset Password</h2>
                )}
              </div>
            )}

            {error && (
              <div className="mb-4 p-3 rounded-xl bg-[#4E1B26]/50 border border-[#CF566E]/50 flex items-start gap-2.5 text-xs text-[#F59AAA]">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span className="font-semibold">{error}</span>
              </div>
            )}

            {successMessage && (
              <div className="mb-4 p-3 rounded-xl bg-[#173F35]/50 border border-[#2BB686]/50 flex items-start gap-2.5 text-xs text-[#5CE1B5]">
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span className="font-semibold">{successMessage}</span>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-3.5">
              {mode === 'login' && (
                <>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase tracking-wider mb-1">
                      Email Address
                    </label>
                    <div className="relative">
                      <Mail className="w-4 h-4 text-[#7F9188] absolute left-3.5 top-3" />
                      <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        placeholder={
                          selectedPortal === 'admin'
                            ? 'admin@dermai.health'
                            : selectedPortal === 'clinician'
                            ? 'clinician@hospital.org'
                            : 'name@example.com'
                        }
                        required
                        className={`${inputClass} pl-10`}
                      />
                    </div>
                  </div>
                  <div>
                    <div className="flex items-center justify-between mb-1">
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase tracking-wider">
                        Password
                      </label>
                      <button
                        type="button"
                        onClick={() => {
                          setMode('forgot_password');
                          resetFeedback();
                        }}
                        className="text-[11px] font-bold text-[#3DD3A1] hover:underline"
                      >
                        Forgot Password?
                      </button>
                    </div>
                    <div className="relative">
                      <Lock className="w-4 h-4 text-[#7F9188] absolute left-3.5 top-3" />
                      <input
                        type={showPassword ? 'text' : 'password'}
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        placeholder="Enter password"
                        required
                        className={`${inputClass} pl-10 pr-10`}
                      />
                      <button
                        type="button"
                        onClick={() => setShowPassword(!showPassword)}
                        className="absolute right-3 top-2.5 text-[#7F9188] hover:text-white"
                      >
                        {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      </button>
                    </div>
                  </div>
                </>
              )}

              {/* PATIENT REGISTRATION */}
              {mode === 'register_patient' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Full Name *</label>
                      <input
                        type="text"
                        value={fullName}
                        onChange={(e) => setFullName(e.target.value)}
                        placeholder="e.g., Jordan Taylor"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Contact Phone *</label>
                      <div className="relative">
                        <Phone className="w-3.5 h-3.5 text-[#7F9188] absolute left-3 top-3" />
                        <input
                          type="tel"
                          value={phone}
                          onChange={(e) => setPhone(e.target.value)}
                          placeholder="+1 555 234 5678"
                          required
                          className={`${inputClass} pl-9`}
                        />
                      </div>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Age *</label>
                      <input
                        type="number"
                        min={1}
                        max={120}
                        value={age}
                        onChange={(e) => setAge(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Gender</label>
                      <select value={gender} onChange={(e) => setGender(e.target.value)} className={inputClass}>
                        <option value="Female">Female</option>
                        <option value="Male">Male</option>
                        <option value="Other">Other</option>
                        <option value="Prefer not to say">Prefer not to say</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Email *</label>
                      <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                      Relevant Medical History (Optional)
                    </label>
                    <input
                      type="text"
                      value={medicalHistory}
                      onChange={(e) => setMedicalHistory(e.target.value)}
                      placeholder="Prior skin history, allergies, sun sensitivity, or family melanoma history"
                      className={inputClass}
                    />
                  </div>
                </>
              )}

              {/* CLINICIAN REGISTRATION */}
              {mode === 'register_clinician' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Full Legal Name *</label>
                      <input
                        type="text"
                        value={fullName}
                        onChange={(e) => setFullName(e.target.value)}
                        placeholder="Dr. Sarah Chen, MD"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Work Email *</label>
                      <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Qualification *</label>
                      <div className="relative">
                        <Award className="w-3.5 h-3.5 text-[#7F9188] absolute left-3 top-3" />
                        <input
                          type="text"
                          value={medicalQualification}
                          onChange={(e) => setMedicalQualification(e.target.value)}
                          placeholder="MBBS, MD"
                          required
                          className={`${inputClass} pl-9`}
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Specialization *</label>
                      <input
                        type="text"
                        value={specialization}
                        onChange={(e) => setSpecialization(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Experience (Yrs) *</label>
                      <input
                        type="number"
                        min={0}
                        max={75}
                        value={yearsOfExperience}
                        onChange={(e) => setYearsOfExperience(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Medical Reg. # *</label>
                      <input
                        type="text"
                        value={medicalRegistrationNumber}
                        onChange={(e) => setMedicalRegistrationNumber(e.target.value)}
                        placeholder="MCI-2026-4410"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Hospital / Clinic *</label>
                      <div className="relative">
                        <Building2 className="w-3.5 h-3.5 text-[#7F9188] absolute left-3 top-3" />
                        <input
                          type="text"
                          value={clinicName}
                          onChange={(e) => setClinicName(e.target.value)}
                          required
                          className={`${inputClass} pl-9`}
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Phone *</label>
                      <input
                        type="tel"
                        value={phone}
                        onChange={(e) => setPhone(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                </>
              )}

              {/* MEDICAL RESEARCHER REGISTRATION */}
              {mode === 'register_researcher' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Full Name *</label>
                      <input
                        type="text"
                        value={fullName}
                        onChange={(e) => setFullName(e.target.value)}
                        placeholder="Dr. Alan Vance, PhD"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Institutional Email *</label>
                      <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Educational Qualification *</label>
                      <input
                        type="text"
                        value={educationalQualification}
                        onChange={(e) => setEducationalQualification(e.target.value)}
                        placeholder="PhD / MSc Medical Imaging"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Institution *</label>
                      <input
                        type="text"
                        value={institution}
                        onChange={(e) => setInstitution(e.target.value)}
                        placeholder="Dermatology Research Institute"
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Research Specialization *</label>
                      <input
                        type="text"
                        value={researchSpecialization}
                        onChange={(e) => setResearchSpecialization(e.target.value)}
                        placeholder="Skin Oncology / Dermoscopy EDA"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Research Interests</label>
                      <input
                        type="text"
                        value={researchInterests}
                        onChange={(e) => setResearchInterests(e.target.value)}
                        placeholder="Calibration, rare-class sensitivity"
                        className={inputClass}
                      />
                    </div>
                  </div>
                </>
              )}

              {/* ML ENGINEER REGISTRATION */}
              {mode === 'register_ml_engineer' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Full Name *</label>
                      <input
                        type="text"
                        value={fullName}
                        onChange={(e) => setFullName(e.target.value)}
                        placeholder="Elena Rostova"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Work Email *</label>
                      <input
                        type="email"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Qualification *</label>
                      <input
                        type="text"
                        value={educationalQualification}
                        onChange={(e) => setEducationalQualification(e.target.value)}
                        placeholder="M.S. Machine Learning"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Organization *</label>
                      <input
                        type="text"
                        value={organization}
                        onChange={(e) => setOrganization(e.target.value)}
                        placeholder="MedAI Systems Lab"
                        required
                        className={inputClass}
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Experience (Yrs) *</label>
                      <input
                        type="number"
                        min={0}
                        max={60}
                        value={yearsOfExperience}
                        onChange={(e) => setYearsOfExperience(e.target.value)}
                        required
                        className={inputClass}
                      />
                    </div>
                  </div>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                      Technical Skills (comma-separated) *
                    </label>
                    <input
                      type="text"
                      value={technicalSkills}
                      onChange={(e) => setTechnicalSkills(e.target.value)}
                      placeholder="PyTorch, Computer Vision, Grad-CAM, FastAPI"
                      required
                      className={inputClass}
                    />
                  </div>
                </>
              )}

              {/* Shared Verification Doc for Privileged Roles */}
              {(mode === 'register_clinician' ||
                mode === 'register_researcher' ||
                mode === 'register_ml_engineer') && (
                <div>
                  <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                    Verification Document (License / Institutional Letter - PDF or Image, Optional)
                  </label>
                  <label className="flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-[#0B0F0E] border border-dashed border-white/20 hover:border-[#2BB686] cursor-pointer text-xs text-[#B7C4BD]">
                    <FileUp className="w-4 h-4 text-[#3DD3A1]" />
                    <span className="truncate">
                      {credentialDocFile ? credentialDocFile.name : 'Choose PDF, JPG, or PNG verification document...'}
                    </span>
                    <input
                      type="file"
                      accept=".pdf,.jpg,.jpeg,.png,.webp"
                      className="hidden"
                      onChange={(e) => setCredentialDocFile(e.target.files?.[0] || null)}
                    />
                  </label>
                </div>
              )}

              {/* Shared Passwords in ALL Registration Modes */}
              {isRegisterMode && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Password *</label>
                    <div className="relative">
                      <input
                        type={showPassword ? 'text' : 'password'}
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        placeholder="Min 6 characters"
                        required
                        className={`${inputClass} pr-10`}
                      />
                      <button
                        type="button"
                        onClick={() => setShowPassword(!showPassword)}
                        className="absolute right-3 top-2.5 text-[#7F9188] hover:text-white"
                      >
                        {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      </button>
                    </div>
                  </div>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                      Confirm Password *
                    </label>
                    <div className="relative">
                      <input
                        type={showConfirmPassword ? 'text' : 'password'}
                        value={confirmPassword}
                        onChange={(e) => setConfirmPassword(e.target.value)}
                        required
                        className={`${inputClass} pr-10`}
                      />
                      <button
                        type="button"
                        onClick={() => setShowConfirmPassword(!showConfirmPassword)}
                        className="absolute right-3 top-2.5 text-[#7F9188] hover:text-white"
                      >
                        {showConfirmPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {mode === 'register_patient' && (
                <label className="flex items-start gap-2.5 text-xs text-[#B7C4BD] cursor-pointer pt-1">
                  <input
                    type="checkbox"
                    checked={consentAccepted}
                    onChange={(e) => setConsentAccepted(e.target.checked)}
                    className="mt-0.5 rounded border-white/25 bg-[#0B0F0E] text-[#2BB686] focus:ring-[#2BB686]"
                  />
                  <span>
                    I acknowledge DermAI provides educational AI skin screening (not a clinical diagnosis) and consent to encrypted storage of my screening records.
                  </span>
                </label>
              )}

              {/* FORGOT / RESET PASSWORD */}
              {mode === 'forgot_password' && (
                <div>
                  <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                    Registered Email Address
                  </label>
                  <input
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    required
                    className={inputClass}
                  />
                </div>
              )}

              {mode === 'reset_password' && (
                <>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">Reset Token</label>
                    <div className="relative">
                      <KeyRound className="w-4 h-4 text-[#7F9188] absolute left-3 top-3" />
                      <input
                        type="text"
                        value={resetToken}
                        onChange={(e) => setResetToken(e.target.value)}
                        required
                        className={`${inputClass} pl-10`}
                      />
                    </div>
                  </div>
                  <div>
                    <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">New Password</label>
                    <div className="relative">
                      <input
                        type={showNewPassword ? 'text' : 'password'}
                        value={newPassword}
                        onChange={(e) => setNewPassword(e.target.value)}
                        required
                        className={`${inputClass} pr-10`}
                      />
                      <button
                        type="button"
                        onClick={() => setShowNewPassword(!showNewPassword)}
                        className="absolute right-3 top-2.5 text-[#7F9188]"
                      >
                        {showNewPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      </button>
                    </div>
                  </div>
                </>
              )}

              <div className="pt-2">
                <ShinyButton type="submit" disabled={loading} className="w-full py-3">
                  {loading && <RefreshCw className="w-4 h-4 animate-spin" />}
                  {mode === 'login'
                    ? `Sign In as ${LOGIN_PORTALS.find((p) => p.id === selectedPortal)?.title.replace(' Portal', '') || 'User'}`
                    : mode === 'register_patient'
                    ? 'Create Patient Account'
                    : mode === 'register_clinician'
                    ? 'Submit Clinician Application'
                    : mode === 'register_researcher'
                    ? 'Submit Researcher Application'
                    : mode === 'register_ml_engineer'
                    ? 'Submit ML Engineer Application'
                    : mode === 'forgot_password'
                    ? 'Send Reset Token'
                    : 'Update Password'}
                </ShinyButton>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
};
