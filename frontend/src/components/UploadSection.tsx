import React, { useState, useRef, useEffect } from 'react';
import {
  UploadCloud,
  Camera,
  CheckCircle,
  AlertCircle,
  RefreshCw,
  ShieldCheck,
  RotateCcw,
  Sparkles,
  Trash2,
  FileText,
  Cpu,
  Lock,
  AlertTriangle,
  Crop,
  RotateCw,
} from 'lucide-react';
import {
  uploadImage,
  precheckImageQuality,
  ImageQualityPrecheckResponse,
  UploadResponse,
  User,
} from '../api';

interface UploadProps {
  currentUser: User | null;
  onCaseCreated: (caseId: string | number) => void;
  onNavigate: (tab: string) => void;
  onOpenAuth: () => void;
}

type InputMethod = 'upload' | 'camera';

const BODY_SITES = [
  'Back',
  'Face & Neck',
  'Upper Arm / Shoulder',
  'Forearm & Hand',
  'Chest & Abdomen',
  'Thigh & Leg',
  'Foot / Soles',
  'Scalp',
  'Other / Unspecified',
];

export const UploadSection: React.FC<UploadProps> = ({
  currentUser,
  onCaseCreated,
  onNavigate,
  onOpenAuth,
}) => {
  const [inputMethod, setInputMethod] = useState<InputMethod>('upload');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileDetails, setFileDetails] = useState<{ name: string; size: string; dimensions?: string } | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');

  // Authentic user-entered clinical details (no fake prefilled defaults)
  const [anatomicalSite, setAnatomicalSite] = useState<string>('Other / Unspecified');
  const [patientAge, setPatientAge] = useState<string>('');
  const [patientSex, setPatientSex] = useState<string>('unknown');
  const [clinicalNotes, setClinicalNotes] = useState<string>('');

  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [analysisStep, setAnalysisStep] = useState<number>(1);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [qualityCheck, setQualityCheck] = useState<ImageQualityPrecheckResponse | null>(null);
  const [checkingQuality, setCheckingQuality] = useState<boolean>(false);
  const [overridePoorQuality, setOverridePoorQuality] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const isSubmittingRef = useRef<boolean>(false);
  const previewUrlRef = useRef<string | null>(null);

  const stopCameraStream = () => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    setIsCameraActive(false);
  };

  useEffect(() => {
    return () => {
      stopCameraStream();
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
    };
  }, []);

  const assignPreviewFile = (file: File) => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setSelectedFile(file);
    setPreviewUrl(nextUrl);
    setFileDetails({
      name: file.name,
      size: `${(file.size / (1024 * 1024)).toFixed(2)} MB`,
    });
    setQualityCheck(null);
    setOverridePoorQuality(false);
    setCheckingQuality(true);
    precheckImageQuality(file)
      .then((res) => {
        setQualityCheck(res);
        setFileDetails((prev) =>
          prev ? { ...prev, dimensions: `${res.dimensions.width}×${res.dimensions.height} px (${res.format})` } : prev
        );
      })
      .catch((err: any) => {
        setUploadError(err.message || 'Image failed format/quality validation.');
      })
      .finally(() => {
        setCheckingQuality(false);
      });
  };

  const startCamera = async () => {
    setCameraError(null);
    stopCameraStream();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError('Camera access is not supported in this browser. Please use "Upload File" instead.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      mediaStreamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setIsCameraActive(true);
      }
    } catch (err) {
      console.warn('Camera access failed:', err);
      setCameraError('Unable to open camera. Please allow browser camera permission or upload an image file.');
    }
  };

  const captureCameraPhoto = () => {
    if (!videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (blob) {
          const file = new File([blob], `camera_scan_${Date.now()}.jpg`, { type: 'image/jpeg' });
          assignPreviewFile(file);
          stopCameraStream();
          setInputMethod('upload');
        }
      },
      'image/jpeg',
      0.95
    );
  };

  const handleFileChange = (file: File) => {
    setUploadError(null);
    const validFormats = ['image/jpeg', 'image/png', 'image/webp'];
    if (!validFormats.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|webp)$/i)) {
      setUploadError('Unsupported format. Please select a JPEG, PNG, or WEBP photo.');
      return;
    }

    if (file.size > 20 * 1024 * 1024) {
      setUploadError('Image size exceeds the 20MB limit. Please choose a smaller photo.');
      return;
    }

    assignPreviewFile(file);
  };

  const applyCanvasTransform = async (mode: 'rotate90' | 'crop_square' | 'crop_tight') => {
    if (!selectedFile || !previewUrl) return;
    const img = new Image();
    img.src = previewUrl;
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Failed to load preview for editing.'));
    });

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (mode === 'rotate90') {
      canvas.width = img.naturalHeight;
      canvas.height = img.naturalWidth;
      ctx.translate(canvas.width / 2, canvas.height / 2);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
    } else {
      const ratio = mode === 'crop_tight' ? 0.72 : 0.85;
      const side = Math.round(Math.min(img.naturalWidth, img.naturalHeight) * ratio);
      const sx = Math.round((img.naturalWidth - side) / 2);
      const sy = Math.round((img.naturalHeight - side) / 2);
      canvas.width = side;
      canvas.height = side;
      ctx.drawImage(img, sx, sy, side, side, 0, 0, side, side);
    }

    const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, 'image/jpeg', 0.94));
    if (!blob) return;
    const baseName = selectedFile.name.replace(/\.[^.]+$/, '');
    const editedFile = new File([blob], `${baseName}_${mode}.jpg`, { type: 'image/jpeg' });
    assignPreviewFile(editedFile);
  };

  const handleRemovePhoto = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setFileDetails(null);
    setQualityCheck(null);
    setOverridePoorQuality(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const isQualityBlocked =
    qualityCheck !== null &&
    qualityCheck.image_quality.can_proceed_to_ai === false &&
    !overridePoorQuality;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isSubmittingRef.current || isAnalyzing) {
      return;
    }
    if (!selectedFile) {
      setUploadError('Please select or capture a photo of the skin lesion to analyze.');
      return;
    }
    if (isQualityBlocked) {
      setUploadError('Image quality is insufficient for reliable screening. Please capture a clearer photo or acknowledge the quality warning.');
      return;
    }

    isSubmittingRef.current = true;
    setIsAnalyzing(true);
    setUploadError(null);
    setUploadProgress(0);
    setAnalysisStep(1); // State 1: Image uploading

    let timers: Array<ReturnType<typeof setTimeout>> = [];
    const clearStageTimers = () => {
      timers.forEach((t) => clearTimeout(t));
      timers = [];
    };

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('enforce_quality_gate', overridePoorQuality ? 'false' : 'true');
      if (patientAge.trim()) formData.append('patient_age', patientAge.trim());
      if (patientSex) formData.append('patient_sex', patientSex);
      if (anatomicalSite) formData.append('anatomical_site', anatomicalSite);
      if (clinicalNotes.trim()) formData.append('clinical_notes', clinicalNotes.trim());

      let serverStagesStarted = false;
      const res: UploadResponse = await uploadImage(formData, (pct) => {
        setUploadProgress(pct);
        if (pct >= 100 && !serverStagesStarted) {
          serverStagesStarted = true;
          setAnalysisStep(2); // 2. Validating image
          timers.push(setTimeout(() => setAnalysisStep(3), 150)); // 3. Preprocessing image
          timers.push(setTimeout(() => setAnalysisStep(4), 380)); // 4. AI analysis
          timers.push(setTimeout(() => setAnalysisStep(5), 720)); // 5. Generating results
        }
      });

      clearStageTimers();
      setAnalysisStep(5); // Complete / Results ready

      setTimeout(() => {
        isSubmittingRef.current = false;
        setIsAnalyzing(false);
        onCaseCreated(res.case_id);
        onNavigate('results');
      }, 280);
    } catch (err: any) {
      clearStageTimers();
      isSubmittingRef.current = false;
      setUploadError(err.message || 'Analysis failed. Please verify the FastAPI backend is running.');
      setIsAnalyzing(false);
    }
  };

  const stepsInfo = [
    { num: 1, label: 'Uploading image', desc: uploadProgress > 0 ? `Sending original photo (${uploadProgress}%)` : 'Transferring original image to FastAPI' },
    { num: 2, label: 'Validating image', desc: 'Verifying magic bytes, format & pixel bounds' },
    { num: 3, label: 'Preprocessing image', desc: 'EXIF rotation, quality check, 224×224 resize & contours' },
    { num: 4, label: 'AI analysis', desc: 'Running PyTorch fusion network forward pass' },
    { num: 5, label: 'Generating results', desc: 'Computing calibrated confidence, Grad-CAM & MongoDB record' },
  ];

  const fieldStyle: React.CSSProperties = {
    width: '100%',
    padding: '10px 14px',
    borderRadius: '10px',
    border: '1px solid var(--border-subtle)',
    background: 'var(--bg-surface-subtle)',
    color: 'var(--text-primary)',
    fontSize: '0.88rem',
    marginTop: '4px',
    outline: 'none',
  };

  return (
    <div style={{ maxWidth: '1060px', margin: '0 auto', padding: '0.5rem 0 3rem 0', position: 'relative', zIndex: 1 }}>
      {/* Header */}
      <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
        <span className="badge badge-lilac" style={{ marginBottom: '10px' }}>
          Clinical Image Analysis
        </span>
        <h1 style={{ fontSize: '2.25rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '0.45rem' }}>
          Analyze Skin Lesion
        </h1>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.96rem', maxWidth: '620px', margin: '0 auto' }}>
          Upload a clear smartphone photograph or capture one with your camera for quality assessment, lesion contour localization, and PyTorch deep learning screening.
        </p>
      </div>

      {/* Sign-in Prompt for Saving Personal History */}
      {!currentUser && (
        <div
          className="card-glass"
          style={{
            padding: '1rem 1.35rem',
            marginBottom: '1.5rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '1rem',
            borderColor: 'var(--accent-lavender-border)',
            background: 'var(--accent-lavender)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '0.86rem', color: 'var(--text-primary)' }}>
            <Lock size={17} color="var(--accent-primary)" />
            <span>
              <strong>Sign in to save your private history:</strong> Creating an account links every screening and PDF report strictly to your personal patient dashboard.
            </span>
          </div>
          <button type="button" onClick={onOpenAuth} className="btn-primary" style={{ padding: '7px 15px', fontSize: '0.82rem' }}>
            Sign In / Register
          </button>
        </div>
      )}

      {/* Main Grid */}
      <form onSubmit={handleSubmit} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(330px, 1fr))', gap: '1.75rem' }}>
        {/* Left: Upload / Camera */}
        <div className="card-glass" style={{ padding: '1.75rem', display: 'flex', flexDirection: 'column', gap: '1.25rem', borderRadius: '22px' }}>
          <div style={{ display: 'flex', gap: '8px', background: 'var(--bg-surface-subtle)', padding: '5px', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
            <button
              type="button"
              onClick={() => {
                setInputMethod('upload');
                stopCameraStream();
              }}
              className={`btn-subtab ${inputMethod === 'upload' ? 'btn-subtab-active' : ''}`}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '7px' }}
            >
              <UploadCloud size={16} /> Upload File
            </button>
            <button
              type="button"
              onClick={() => {
                setInputMethod('camera');
                startCamera();
              }}
              className={`btn-subtab ${inputMethod === 'camera' ? 'btn-subtab-active' : ''}`}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '7px' }}
            >
              <Camera size={16} /> Live Camera
            </button>
          </div>

          {inputMethod === 'upload' && (
            <div>
              {!previewUrl ? (
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    if (e.dataTransfer.files?.[0]) handleFileChange(e.dataTransfer.files[0]);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className="upload-dropzone-glow"
                  style={{
                    borderColor: isDragging ? 'var(--accent-primary)' : 'var(--border-strong)',
                    background: isDragging ? 'var(--accent-lavender)' : 'var(--bg-surface-subtle)',
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      if (e.target.files?.[0]) handleFileChange(e.target.files[0]);
                    }}
                  />
                  <div className="upload-icon-pulse">
                    <UploadCloud size={34} />
                  </div>
                  <div style={{ fontSize: '1.02rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '12px' }}>
                    {isDragging ? 'Drop Image to Upload' : 'Drag & Drop or Click to Select'}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                    Close-up smartphone or dermoscopy photo
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'center', gap: '8px', marginTop: '14px', flexWrap: 'wrap' }}>
                    {['JPEG', 'PNG', 'WEBP', 'Max 20MB'].map((fmt) => (
                      <span
                        key={fmt}
                        style={{
                          fontSize: '0.72rem',
                          fontWeight: 600,
                          padding: '3px 9px',
                          borderRadius: '6px',
                          background: 'var(--bg-surface)',
                          border: '1px solid var(--border-subtle)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        {fmt}
                      </span>
                    ))}
                  </div>
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
                  <div
                    style={{
                      position: 'relative',
                      borderRadius: '16px',
                      overflow: 'hidden',
                      border: '1px solid var(--border-strong)',
                      background: '#171E1A',
                      minHeight: '220px',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      padding: '0.5rem',
                    }}
                  >
                    <img
                      src={previewUrl}
                      alt="Uploaded skin lesion preview"
                      onLoad={(e) => {
                        const img = e.currentTarget;
                        if (img.naturalWidth && img.naturalHeight) {
                          setFileDetails((prev) =>
                            prev ? { ...prev, dimensions: `${img.naturalWidth}×${img.naturalHeight} px` } : prev
                          );
                        }
                      }}
                      style={{
                        width: 'auto',
                        height: 'auto',
                        maxWidth: '100%',
                        maxHeight: '360px',
                        objectFit: 'contain',
                        display: 'block',
                        borderRadius: '10px',
                        imageOrientation: 'from-image',
                      }}
                    />
                    <div style={{ position: 'absolute', top: '12px', right: '12px' }}>
                      <button
                        type="button"
                        onClick={handleRemovePhoto}
                        className="btn-glass-icon"
                        title="Remove photo"
                        aria-label="Remove selected photo"
                      >
                        <Trash2 size={16} color="#B84A39" />
                      </button>
                    </div>
                  </div>

                  {fileDetails && (
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', padding: '10px 14px', background: 'var(--bg-surface-subtle)', borderRadius: '10px', fontSize: '0.82rem', gap: '8px' }}>
                      <span style={{ fontWeight: 600, color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '190px' }}>
                        {fileDetails.name}
                      </span>
                      <span style={{ color: 'var(--text-secondary)' }}>
                        {fileDetails.dimensions ? `${fileDetails.dimensions} • ` : ''}{fileDetails.size}
                      </span>
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        style={{ background: 'transparent', border: 'none', color: 'var(--accent-primary)', fontWeight: 700, cursor: 'pointer', fontSize: '0.82rem' }}
                      >
                        Replace
                      </button>
                      <button
                        type="button"
                        onClick={() => applyCanvasTransform('rotate90')}
                        title="Rotate image 90 degrees"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', padding: '4px 10px', borderRadius: '8px', background: '#18211E', border: '1px solid rgba(255,255,255,0.12)', color: '#F1F5F3', fontWeight: 700, cursor: 'pointer', fontSize: '0.78rem' }}
                      >
                        <RotateCw size={13} /> Rotate 90°
                      </button>
                      <button
                        type="button"
                        onClick={() => applyCanvasTransform('crop_square')}
                        title="Center square crop (85%)"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', padding: '4px 10px', borderRadius: '8px', background: '#18211E', border: '1px solid rgba(255,255,255,0.12)', color: '#F1F5F3', fontWeight: 700, cursor: 'pointer', fontSize: '0.78rem' }}
                      >
                        <Crop size={13} /> Square Crop
                      </button>
                      <button
                        type="button"
                        onClick={() => applyCanvasTransform('crop_tight')}
                        title="Tight lesion zoom crop (72%)"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', padding: '4px 10px', borderRadius: '8px', background: '#173F35', border: '1px solid rgba(43,182,134,0.4)', color: '#5CE1B5', fontWeight: 700, cursor: 'pointer', fontSize: '0.78rem' }}
                      >
                        <Crop size={13} /> Focus Lesion
                      </button>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        style={{ display: 'none' }}
                        onChange={(e) => {
                          if (e.target.files?.[0]) handleFileChange(e.target.files[0]);
                        }}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {inputMethod === 'camera' && (
            <div>
              {cameraError ? (
                <div style={{ padding: '1.75rem', textAlign: 'center', background: 'rgba(184, 74, 57, 0.08)', borderRadius: '14px', border: '1px solid rgba(184, 74, 57, 0.28)' }}>
                  <AlertCircle size={30} color="var(--color-malignant)" style={{ margin: '0 auto 10px auto' }} />
                  <div style={{ fontWeight: 700, color: 'var(--text-primary)', marginBottom: '4px' }}>Camera Unavailable</div>
                  <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>{cameraError}</p>
                  <button type="button" onClick={() => setInputMethod('upload')} className="btn-secondary">
                    Switch to File Upload
                  </button>
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', alignItems: 'center' }}>
                  <div style={{ width: '100%', maxHeight: '320px', borderRadius: '16px', overflow: 'hidden', background: '#171E1A', position: 'relative' }}>
                    <video ref={videoRef} autoPlay playsInline muted style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                    <canvas ref={canvasRef} style={{ display: 'none' }} />
                    {!isCameraActive && (
                      <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#F4F2EC', fontSize: '0.84rem' }}>
                        Initializing camera...
                      </div>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                    <button type="button" onClick={captureCameraPhoto} className="btn-primary">
                      <Camera size={16} /> Capture Photo
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setFacingMode(facingMode === 'environment' ? 'user' : 'environment');
                        startCamera();
                      }}
                      className="btn-secondary"
                    >
                      <RotateCcw size={15} /> Switch Lens
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {uploadError && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', padding: '12px 14px', background: 'rgba(184, 74, 57, 0.1)', border: '1px solid rgba(184, 74, 57, 0.3)', borderRadius: '10px', color: 'var(--color-malignant)', fontSize: '0.84rem' }}>
              <AlertCircle size={17} style={{ flexShrink: 0 }} />
              <span>{uploadError}</span>
            </div>
          )}

          {/* Live Automated Image Quality Assessment */}
          {checkingQuality && (
            <div className="p-3 rounded-xl bg-[#F7F5EF] border border-[#E7E8E1] text-xs text-[#4F5851] flex items-center gap-2">
              <RefreshCw className="w-4 h-4 animate-spin text-[#173F35]" />
              <span>Evaluating focus sharpness, brightness, glare, contrast, and resolution...</span>
            </div>
          )}

          {qualityCheck && (
            <div
              className={`p-3.5 rounded-2xl border text-xs space-y-2 ${
                qualityCheck.image_quality.can_proceed_to_ai
                  ? 'bg-[#F4FAF5] border-[#A8BBA5] text-[#173F35]'
                  : 'bg-[#FDF2EF] border-[#D98C78] text-[#8E3A25]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-extrabold inline-flex items-center gap-1.5">
                  {qualityCheck.image_quality.can_proceed_to_ai ? (
                    <CheckCircle className="w-4 h-4" />
                  ) : (
                    <AlertTriangle className="w-4 h-4" />
                  )}
                  Pre-Analysis Quality: {qualityCheck.image_quality.overall_quality}
                </span>
                <span className="font-mono font-bold">
                  {qualityCheck.dimensions.width}×{qualityCheck.dimensions.height}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-1.5 text-[11px] bg-white/80 p-2 rounded-xl border border-black/5 text-[#28332F]">
                <div>
                  <span className="text-[#76827C] block">Focus</span>
                  <strong>{qualityCheck.image_quality.blur_status}</strong>
                </div>
                <div>
                  <span className="text-[#76827C] block">Exposure</span>
                  <strong>{qualityCheck.image_quality.exposure_status}</strong>
                </div>
                <div>
                  <span className="text-[#76827C] block">Contrast</span>
                  <strong>{qualityCheck.image_quality.contrast_status}</strong>
                </div>
              </div>

              {!qualityCheck.image_quality.can_proceed_to_ai && (
                <div className="space-y-2 pt-1">
                  <p className="leading-snug font-semibold">
                    {qualityCheck.image_quality.recapture_message}
                  </p>
                  <label className="inline-flex items-center gap-2 cursor-pointer text-[11px] font-bold text-[#28332F]">
                    <input
                      type="checkbox"
                      checked={overridePoorQuality}
                      onChange={(e) => setOverridePoorQuality(e.target.checked)}
                    />
                    <span>I understand the quality warning and want to analyze anyway</span>
                  </label>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Clinical Presentation */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <div className="card-glass" style={{ padding: '1.75rem', borderRadius: '22px' }}>
            <h3 style={{ fontSize: '1.12rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '1.15rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <FileText size={18} color="var(--accent-primary)" />
              Lesion Context (Optional)
            </h3>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div>
                <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Body Location (Anatomical Site)</label>
                <select value={anatomicalSite} onChange={(e) => setAnatomicalSite(e.target.value)} style={fieldStyle}>
                  {BODY_SITES.map((site) => (
                    <option key={site} value={site}>
                      {site}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
                <div>
                  <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Patient Age (Optional)</label>
                  <input
                    type="number"
                    min="1"
                    max="120"
                    placeholder="e.g. 34"
                    value={patientAge}
                    onChange={(e) => setPatientAge(e.target.value)}
                    style={fieldStyle}
                  />
                </div>
                <div>
                  <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Sex</label>
                  <select value={patientSex} onChange={(e) => setPatientSex(e.target.value)} style={fieldStyle}>
                    <option value="unknown">Prefer not to specify</option>
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                    <option value="other">Other</option>
                  </select>
                </div>
              </div>

              <div>
                <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Symptoms or Notes (Optional)</label>
                <textarea
                  rows={3}
                  placeholder="e.g. Duration, itching, border or color changes..."
                  value={clinicalNotes}
                  onChange={(e) => setClinicalNotes(e.target.value)}
                  style={{ ...fieldStyle, resize: 'none' }}
                />
              </div>

              <div style={{ display: 'flex', gap: '10px', marginTop: '6px', flexWrap: 'wrap' }}>
                <button
                  type="submit"
                  disabled={!selectedFile || isAnalyzing || checkingQuality || isQualityBlocked}
                  aria-busy={isAnalyzing}
                  className="btn-primary"
                  style={{ flex: '1 1 200px', padding: '13px', fontSize: '0.96rem' }}
                >
                  {isAnalyzing ? <RefreshCw size={17} className="spin" /> : <Sparkles size={17} />}
                  <span>
                    {isQualityBlocked
                      ? 'Improve Photo Quality or Acknowledge Warning'
                      : isAnalyzing
                        ? (stepsInfo.find((s) => s.num === analysisStep)?.label || 'Processing...')
                        : 'Analyze Skin Image'}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => {
                    handleRemovePhoto();
                    setAnatomicalSite('Other / Unspecified');
                    setPatientAge('');
                    setPatientSex('unknown');
                    setClinicalNotes('');
                    setUploadError(null);
                    stopCameraStream();
                  }}
                  className="btn-secondary"
                  style={{ padding: '13px 16px', fontSize: '0.88rem' }}
                >
                  <Trash2 size={16} /> Clear Analysis
                </button>
              </div>
            </div>
          </div>

          <div className="card-glass" style={{ padding: '1.2rem', borderRadius: '18px', display: 'flex', gap: '12px', alignItems: 'center' }}>
            <div style={{ width: '40px', height: '40px', borderRadius: '10px', background: 'var(--accent-lavender)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
              <ShieldCheck size={20} />
            </div>
            <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              <strong style={{ color: 'var(--text-primary)' }}>Automated Pipeline:</strong> Images undergo EXIF orientation correction, quality auditing, 224×224 Lanczos standardization, Otsu contour segmentation, and Grad-CAM attribution.
            </div>
          </div>
        </div>
      </form>

      {/* Progress Modal */}
      {isAnalyzing && (
        <div className="analysis-progress-overlay">
          <div className="card-glass analysis-progress-box">
            <div className="analysis-radar-animation">
              <div className="radar-circle-outer" />
              <div className="radar-circle-inner" />
              <Cpu size={30} color="var(--accent-primary)" style={{ zIndex: 2 }} />
            </div>

            <h3 style={{ fontSize: '1.3rem', fontWeight: 800, marginTop: '1.25rem', color: 'var(--text-primary)' }}>
              {stepsInfo.find((s) => s.num === analysisStep)?.label || 'Analyzing Skin Image...'}
            </h3>
            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: '4px', marginBottom: '0.9rem' }}>
              {stepsInfo.find((s) => s.num === analysisStep)?.desc || 'Running quality audit, contour localization, PyTorch inference, and Grad-CAM.'}
            </p>

            {/* Stage progress bar */}
            <div style={{ width: '100%', height: '6px', background: 'var(--bg-surface-subtle)', borderRadius: '999px', overflow: 'hidden', marginBottom: '1.2rem' }}>
              <div
                style={{
                  width: `${Math.round((analysisStep / stepsInfo.length) * 100)}%`,
                  height: '100%',
                  background: 'var(--accent-primary)',
                  transition: 'width 0.25s ease',
                }}
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '9px', textAlign: 'left', width: '100%' }}>
              {stepsInfo.map((s) => {
                const isComplete = analysisStep > s.num;
                const isCurrent = analysisStep === s.num;
                return (
                  <div
                    key={s.num}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '12px',
                      padding: '10px 14px',
                      borderRadius: '12px',
                      background: isCurrent
                        ? 'var(--accent-lavender)'
                        : isComplete
                        ? 'rgba(46, 125, 91, 0.1)'
                        : 'var(--bg-surface-subtle)',
                      border: isCurrent
                        ? '1px solid var(--accent-primary)'
                        : isComplete
                        ? '1px solid rgba(46, 125, 91, 0.3)'
                        : '1px solid transparent',
                    }}
                  >
                    <div
                      style={{
                        width: '24px',
                        height: '24px',
                        borderRadius: '50%',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        fontSize: '0.75rem',
                        fontWeight: 700,
                        flexShrink: 0,
                        background: isComplete ? 'var(--color-benign)' : isCurrent ? 'var(--accent-primary)' : 'var(--border-strong)',
                        color: '#FFFFFF',
                      }}
                    >
                      {isComplete ? <CheckCircle size={14} /> : isCurrent ? <RefreshCw size={12} className="spin" /> : s.num}
                    </div>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: '0.84rem', fontWeight: 700, color: isCurrent ? 'var(--accent-primary)' : isComplete ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                        {s.label}
                      </div>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>{s.desc}</div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
