import React, { useEffect, useState } from 'react';
import { AlertCircle, Bot, Loader2, Send, ShieldAlert, ShieldCheck } from 'lucide-react';
import { askHealthAssistant, fetchAssistantStatus, SkinCase } from '../api';

interface AnalysisAssistantPanelProps {
  activeCase: SkinCase;
  resolvedName: string;
  resolvedCategory: string;
  resolvedUrgency: string;
  confidenceScore: number | null;
  topPredictions: Array<{ code: string; name: string; pct: string }>;
  taxonomyDescription?: string;
  recommendationsList: string[];
}

interface QAEntry {
  id: string;
  question: string;
  answer: string;
  provider?: string | null;
}

export const AnalysisAssistantPanel: React.FC<AnalysisAssistantPanelProps> = ({
  activeCase,
  resolvedName,
  resolvedCategory,
  resolvedUrgency,
  confidenceScore,
  topPredictions,
  taxonomyDescription,
  recommendationsList,
}) => {
  const [assistantStatus, setAssistantStatus] = useState<{
    checked: boolean;
    available: boolean;
    provider: string | null;
    model: string | null;
    message: string;
  }>({
    checked: false,
    available: false,
    provider: null,
    model: null,
    message: 'Checking backend AI provider availability...',
  });

  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [qaHistory, setQaHistory] = useState<QAEntry[]>([]);

  useEffect(() => {
    fetchAssistantStatus()
      .then((res) =>
        setAssistantStatus({
          checked: true,
          available: res.available,
          provider: res.provider,
          model: res.model,
          message: res.message,
        })
      )
      .catch(() =>
        setAssistantStatus({
          checked: true,
          available: false,
          provider: null,
          model: null,
          message: 'DermAI Health Assistant status could not be verified.',
        })
      );
  }, []);

  const prediction = activeCase.predictions?.[0];
  const quality = activeCase.image_quality?.[0];
  const confPct = confidenceScore !== null ? `${(confidenceScore * 100).toFixed(1)}%` : 'Unavailable';

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || !assistantStatus.available) return;
    setAsking(true);
    setAskError(null);
    const qText = question.trim();
    try {
      const res = await askHealthAssistant({ question: qText, case_id: activeCase.case_id });
      if (!res.available || !res.answer) {
        setAssistantStatus((prev) => ({
          ...prev,
          available: false,
          message: res.message || 'Backend AI provider is currently unavailable.',
        }));
      } else {
        setQaHistory((prev) => [
          ...prev,
          { id: `${Date.now()}`, question: qText, answer: res.answer!, provider: res.provider },
        ]);
        setQuestion('');
      }
    } catch (err: any) {
      setAskError(err.message || 'Could not reach DermAI Health Assistant.');
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Deterministic Stored Screening Summary */}
      <div className="rounded-2xl bg-[#121816] border border-white/10 p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-[#3DD3A1]" />
            <h4 className="text-sm font-extrabold text-[#F1F5F3]">
              Stored Screening Context ({activeCase.case_id})
            </h4>
          </div>
          <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-[#173F35]/60 text-[#5CE1B5] border border-[#2BB686]/35">
            {prediction?.model_name || 'PyTorch Classifier'} &bull; {confPct}
          </span>
        </div>

        <p className="text-xs text-[#B7C4BD] leading-relaxed">
          Primary screening output: <strong className="text-[#F1F5F3]">{resolvedName}</strong> ({resolvedCategory},{' '}
          urgency: <span className="text-[#E6C387] font-semibold">{resolvedUrgency}</span>). Image quality:{' '}
          <strong className="text-[#F1F5F3]">{quality?.overall_quality || 'Recorded'}</strong>.
          {taxonomyDescription ? ` ${taxonomyDescription}` : ''}
        </p>

        {topPredictions.length > 1 && (
          <p className="text-[11px] text-[#7F9188]">
            Alternative top differentials considered:{' '}
            {topPredictions
              .slice(1)
              .map((p) => `${p.name} (${p.pct}%)`)
              .join(' • ')}
          </p>
        )}

        {recommendationsList.length > 0 && (
          <ul className="space-y-1 text-xs text-[#B7C4BD] list-disc pl-4">
            {recommendationsList.slice(0, 3).map((rec, i) => (
              <li key={i}>{rec}</li>
            ))}
          </ul>
        )}
      </div>

      {/* Live Backend AI Provider Health Assistant */}
      <div className="rounded-2xl bg-[#121816] border border-white/15 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-[#173F35] border border-[#2BB686]/40 flex items-center justify-center">
              <Bot className="w-4 h-4 text-[#3DD3A1]" />
            </div>
            <div>
              <h4 className="text-sm font-extrabold text-[#F1F5F3]">DermAI Health Assistant</h4>
              <p className="text-[11px] text-[#7F9188]">
                {assistantStatus.available
                  ? `Connected via ${assistantStatus.provider} (${assistantStatus.model})`
                  : 'Genuine Backend LLM Integration'}
              </p>
            </div>
          </div>

          <span
            className={`text-[10px] font-extrabold uppercase tracking-wider px-2.5 py-1 rounded-full border ${
              assistantStatus.available
                ? 'bg-[#173F35]/60 text-[#5CE1B5] border-[#2BB686]/40'
                : 'bg-[#4E1B26]/50 text-[#F59AAA] border-[#CF566E]/40'
            }`}
          >
            {assistantStatus.checked
              ? assistantStatus.available
                ? 'Provider Connected'
                : 'Unavailable (Unconfigured)'
              : 'Checking...'}
          </span>
        </div>

        {assistantStatus.checked && !assistantStatus.available ? (
          <div className="p-4 rounded-xl bg-[#0B0F0E] border border-[#CF566E]/35 flex items-start gap-3 text-xs text-[#F59AAA]">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-bold">Live Conversational Assistant Unavailable</p>
              <p className="text-[#B7C4BD] leading-relaxed">{assistantStatus.message}</p>
            </div>
          </div>
        ) : (
          <>
            {qaHistory.length > 0 && (
              <div className="space-y-2.5 max-h-60 overflow-y-auto pr-1">
                {qaHistory.map((item) => (
                  <div key={item.id} className="space-y-1.5">
                    <div className="p-3 rounded-xl bg-[#18211E] border border-white/10 text-xs text-[#F1F5F3]">
                      <span className="font-bold text-[#3DD3A1]">You:</span> {item.question}
                    </div>
                    <div className="p-3 rounded-xl bg-[#0B0F0E] border border-[#2BB686]/25 text-xs text-[#B7C4BD] whitespace-pre-wrap leading-relaxed">
                      <span className="font-bold text-[#5CE1B5]">Assistant:</span> {item.answer}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {askError && (
              <div className="p-2.5 rounded-xl bg-[#4E1B26]/40 border border-[#CF566E]/40 text-xs text-[#F59AAA] flex items-center gap-2">
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{askError}</span>
              </div>
            )}

            <form onSubmit={handleAsk} className="flex gap-2">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={!assistantStatus.available || asking}
                placeholder="Ask a question about this screening result..."
                className="flex-1 bg-[#0B0F0E] border border-white/15 rounded-xl px-3.5 py-2.5 text-xs text-[#F1F5F3] placeholder-[#7F9188] focus:outline-none focus:border-[#2BB686]"
              />
              <button
                type="submit"
                disabled={!assistantStatus.available || asking || !question.trim()}
                className="px-4 py-2.5 rounded-xl bg-[#173F35] hover:bg-[#1E5345] text-white text-xs font-bold border border-[#2BB686]/40 disabled:opacity-50 inline-flex items-center gap-1.5"
              >
                {asking ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
                <span>Ask</span>
              </button>
            </form>
          </>
        )}
      </div>
    </div>
  );
};
