import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  ArrowLeftRight,
  Calendar,
  GitCompare,
  Layers,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { SkinCase, fetchCases, resolveAuthImageUrl } from '../api';
import { SpotlightCard } from './ui/SpotlightCard';

interface ImageComparisonSectionProps {
  onSelectCase?: (c: SkinCase) => void;
}

export const ImageComparisonSection: React.FC<ImageComparisonSectionProps> = ({
  onSelectCase,
}) => {
  const [cases, setCases] = useState<SkinCase[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [leftCaseId, setLeftCaseId] = useState<string>('');
  const [rightCaseId, setRightCaseId] = useState<string>('');
  const [sliderPos, setSliderPos] = useState<number>(50);
  const [imageLayer, setImageLayer] = useState<'original' | 'processed' | 'gradcam'>('original');

  useEffect(() => {
    setLoading(true);
    fetchCases()
      .then((list) => {
        const withImg = (list || []).filter((c) => c.images && c.images.length > 0);
        setCases(withImg);
        if (withImg.length >= 2) {
          setLeftCaseId(withImg[1].case_id);
          setRightCaseId(withImg[0].case_id);
        } else if (withImg.length === 1) {
          setLeftCaseId(withImg[0].case_id);
          setRightCaseId(withImg[0].case_id);
        }
      })
      .catch((err: any) => setError(err.message || 'Unable to load previous screening records.'))
      .finally(() => setLoading(false));
  }, []);

  const leftCase = cases.find((c) => c.case_id === leftCaseId);
  const rightCase = cases.find((c) => c.case_id === rightCaseId);

  const getLayerUrl = (c?: SkinCase): string | undefined => {
    const img = c?.images?.[0];
    if (!img) return undefined;
    if (imageLayer === 'gradcam' && img.gradcam_overlay) {
      return resolveAuthImageUrl(`/api/cases/image/${img.gradcam_overlay}`);
    }
    if (imageLayer === 'processed' && img.processed_filename) {
      return resolveAuthImageUrl(`/api/cases/image/${img.processed_filename}`);
    }
    return resolveAuthImageUrl(`/api/cases/image/${img.filename}`);
  };

  const leftUrl = getLayerUrl(leftCase);
  const rightUrl = getLayerUrl(rightCase);

  const leftPred = leftCase?.predictions?.[0];
  const rightPred = rightCase?.predictions?.[0];

  const formatDate = (iso?: string) =>
    iso ? new Date(iso).toLocaleDateString(undefined, { dateStyle: 'medium' }) : 'Unknown date';

  const confPct = (score?: number) =>
    typeof score === 'number' ? `${(score * 100).toFixed(1)}%` : 'N/A';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="text-xs font-extrabold uppercase tracking-widest text-[#3DD3A1]">
            Side-by-Side Image Comparison
          </span>
          <h2 className="text-2xl font-extrabold text-[#F1F5F3] mt-0.5">
            Visual Scan Comparison Tool
          </h2>
          <p className="text-xs text-[#B7C4BD] mt-1">
            Compare two stored skin lesion images, recording dates, and screening outputs side by side.
          </p>
        </div>

        <div className="flex items-center gap-1.5 bg-[#121816] p-1 rounded-xl border border-white/10">
          {(['original', 'processed', 'gradcam'] as const).map((layer) => (
            <button
              key={layer}
              onClick={() => setImageLayer(layer)}
              className={`px-3 py-1.5 rounded-lg text-xs font-bold capitalize transition-colors ${
                imageLayer === layer
                  ? 'bg-[#173F35] text-white border border-[#2BB686]/40'
                  : 'text-[#B7C4BD] hover:text-white'
              }`}
            >
              {layer === 'gradcam' ? 'Grad-CAM' : layer}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-2xl bg-[#4E1B26]/40 border border-[#CF566E]/40 text-xs text-[#F59AAA] flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <SpotlightCard className="p-10 text-center text-xs text-[#7F9188]">
          Loading stored screening cases from MongoDB...
        </SpotlightCard>
      ) : cases.length < 2 ? (
        <SpotlightCard className="p-8 text-center space-y-2">
          <GitCompare className="w-8 h-8 text-[#3DD3A1] mx-auto" />
          <h3 className="text-sm font-extrabold text-[#F1F5F3]">At Least Two Screening Images Required</h3>
          <p className="text-xs text-[#B7C4BD] max-w-md mx-auto">
            Upload and analyze at least two skin lesion scans under your account to unlock side-by-side slider comparison. Currently stored scans with images: {cases.length}.
          </p>
        </SpotlightCard>
      ) : (
        <>
          {/* Case Selectors */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <SpotlightCard className="p-4 space-y-2">
              <label className="block text-[11px] font-bold uppercase tracking-wider text-[#7F9188]">
                Previous Scan (Baseline / Left)
              </label>
              <select
                value={leftCaseId}
                onChange={(e) => setLeftCaseId(e.target.value)}
                className="w-full bg-[#0B0F0E] border border-white/15 rounded-xl px-3.5 py-2.5 text-sm text-[#F1F5F3]"
              >
                {cases.map((c) => (
                  <option key={c.case_id} value={c.case_id}>
                    {c.case_id} &bull; {c.predictions?.[0]?.predicted_name || 'Scan'} ({formatDate(c.created_at)})
                  </option>
                ))}
              </select>
            </SpotlightCard>

            <SpotlightCard className="p-4 space-y-2">
              <label className="block text-[11px] font-bold uppercase tracking-wider text-[#7F9188]">
                Selected Comparison Scan (Right)
              </label>
              <select
                value={rightCaseId}
                onChange={(e) => setRightCaseId(e.target.value)}
                className="w-full bg-[#0B0F0E] border border-white/15 rounded-xl px-3.5 py-2.5 text-sm text-[#F1F5F3]"
              >
                {cases.map((c) => (
                  <option key={c.case_id} value={c.case_id}>
                    {c.case_id} &bull; {c.predictions?.[0]?.predicted_name || 'Scan'} ({formatDate(c.created_at)})
                  </option>
                ))}
              </select>
            </SpotlightCard>
          </div>

          {/* Interactive Comparison Slider */}
          <SpotlightCard className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-extrabold text-[#F1F5F3]">
                <ArrowLeftRight className="w-4 h-4 text-[#3DD3A1]" />
                <span>Interactive Overlay Comparison Slider ({sliderPos}%)</span>
              </div>
              <input
                type="range"
                min={5}
                max={95}
                value={sliderPos}
                onChange={(e) => setSliderPos(Number(e.target.value))}
                className="w-48 accent-[#2BB686]"
                aria-label="Image comparison split slider"
              />
            </div>

            <div className="relative w-full max-w-2xl mx-auto aspect-[4/3] rounded-2xl overflow-hidden bg-[#0B0F0E] border border-white/15 select-none">
              {rightUrl ? (
                <img
                  src={rightUrl}
                  alt={`Comparison scan ${rightCase?.case_id}`}
                  className="absolute inset-0 w-full h-full object-contain"
                />
              ) : (
                <div className="absolute inset-0 flex items-center justify-center text-xs text-[#7F9188]">
                  Layer image unavailable for {rightCase?.case_id}
                </div>
              )}

              {leftUrl && (
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
                >
                  <img
                    src={leftUrl}
                    alt={`Baseline scan ${leftCase?.case_id}`}
                    className="w-full h-full object-contain bg-[#0B0F0E]"
                  />
                </div>
              )}

              <div
                className="absolute top-0 bottom-0 w-0.5 bg-[#3DD3A1] shadow-[0_0_12px_rgba(61,211,161,0.9)] pointer-events-none"
                style={{ left: `${sliderPos}%` }}
              >
                <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-7 h-7 rounded-full bg-[#173F35] border-2 border-[#3DD3A1] flex items-center justify-center shadow-lg">
                  <ArrowLeftRight className="w-3.5 h-3.5 text-white" />
                </div>
              </div>

              <span className="absolute bottom-3 left-3 px-2.5 py-1 rounded-lg bg-black/75 border border-white/15 text-[11px] font-bold text-[#F1F5F3]">
                {leftCase?.case_id} ({formatDate(leftCase?.created_at)})
              </span>
              <span className="absolute bottom-3 right-3 px-2.5 py-1 rounded-lg bg-black/75 border border-white/15 text-[11px] font-bold text-[#3DD3A1]">
                {rightCase?.case_id} ({formatDate(rightCase?.created_at)})
              </span>
            </div>
          </SpotlightCard>

          {/* Side-by-Side Predictions & Metadata Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              { label: 'Previous / Baseline Scan', c: leftCase, pred: leftPred, url: leftUrl },
              { label: 'New / Selected Scan', c: rightCase, pred: rightPred, url: rightUrl },
            ].map((slot) => (
              <SpotlightCard key={slot.label} className="p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-extrabold uppercase tracking-wider text-[#7F9188]">
                    {slot.label}
                  </span>
                  <span className="text-xs font-mono text-[#3DD3A1]">{slot.c?.case_id}</span>
                </div>

                {slot.url && (
                  <div className="h-44 rounded-xl bg-[#0B0F0E] border border-white/10 overflow-hidden flex items-center justify-center">
                    <img src={slot.url} alt={slot.c?.case_id} className="h-full w-full object-contain" />
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 rounded-xl bg-[#0B0F0E] border border-white/10">
                    <p className="text-[10px] text-[#7F9188] uppercase font-bold">Prediction</p>
                    <p className="font-extrabold text-[#F1F5F3] mt-0.5 truncate">
                      {slot.pred?.predicted_name || slot.pred?.status || 'Unavailable'}
                    </p>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#0B0F0E] border border-white/10">
                    <p className="text-[10px] text-[#7F9188] uppercase font-bold">Confidence</p>
                    <p className="font-extrabold text-[#3DD3A1] mt-0.5">
                      {confPct(slot.pred?.confidence_score)}
                    </p>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#0B0F0E] border border-white/10">
                    <p className="text-[10px] text-[#7F9188] uppercase font-bold">Recorded Date</p>
                    <p className="font-bold text-[#B7C4BD] mt-0.5 flex items-center gap-1">
                      <Calendar className="w-3 h-3" /> {formatDate(slot.c?.created_at)}
                    </p>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#0B0F0E] border border-white/10">
                    <p className="text-[10px] text-[#7F9188] uppercase font-bold">Body Site</p>
                    <p className="font-bold text-[#B7C4BD] mt-0.5 capitalize">
                      {slot.c?.anatomical_site || 'Unspecified'}
                    </p>
                  </div>
                </div>

                {slot.c && onSelectCase && (
                  <button
                    onClick={() => onSelectCase(slot.c!)}
                    className="w-full py-2 rounded-xl text-xs font-bold bg-[#18211E] text-[#F1F5F3] border border-white/10 hover:border-[#2BB686]/50"
                  >
                    Open Full Dossier ({slot.c.case_id}) &rarr;
                  </button>
                )}
              </SpotlightCard>
            ))}
          </div>

          <div className="p-4 rounded-2xl bg-[#18211E] border border-[#CFA15F]/35 flex items-start gap-2.5 text-xs text-[#E6C387]">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
            <span>
              <strong>Clinical Comparison Notice:</strong> Side-by-side visual review helps you and your clinician
              inspect recorded photographs side by side. Differences in lighting, zoom, or predicted probability scores do{' '}
              <strong>not</strong> automatically confirm clinical progression or improvement.
            </span>
          </div>
        </>
      )}
    </div>
  );
};
