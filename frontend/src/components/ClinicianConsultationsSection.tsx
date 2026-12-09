import React, { useState, useEffect, useCallback } from 'react';
import {
  Stethoscope,
  ShieldAlert,
  Clock,
  CheckCircle2,
  Calendar,
  AlertCircle,
  MessageSquare,
  FileText,
  RefreshCw,
  UserCheck,
  Sparkles,
  Camera,
  Building2,
  Users,
  Search,
  FolderOpen,
  ThumbsUp,
  XCircle,
  UploadCloud,
  Mail,
} from 'lucide-react';
import {
  ConsultationRecord,
  SkinCase,
  VerifiedClinicianItem,
  User,
  fetchConsultations,
  fetchCases,
  fetchVerifiedClinicians,
  connectClinicianByEmail,
  respondToConsultationRequest,
  submitClinicianReview,
  uploadAndAnalyzeImage,
  sendConsultationMessage,
  getImageUrl,
} from '../api';
import { ConsultationChatPanel } from './ConsultationChatPanel';

export type WorkspaceSubModule =
  | 'patient_requests'
  | 'patient_cases'
  | 'assigned_patients'
  | 'consultations'
  | 'messages'
  | 'followups'
  | 'my_clinician';

interface ClinicianConsultationsSectionProps {
  currentUser: User | null;
  initialModule?: WorkspaceSubModule;
  onSelectCase: (caseId: string) => void;
  onNavigate: (tab: string) => void;
  onRefreshCases?: () => void;
}

const STATUS_BADGE: Record<string, { label: string; classes: string }> = {
  pending_review: { label: 'Pending Review', classes: 'bg-[#FDF7ED] text-[#946218] border-[#E8D5B2]' },
  in_review: { label: 'Active Review', classes: 'bg-[#EDF3EE] text-[#173F35] border-[#C5D4C6]' },
  additional_images_requested: {
    label: 'Additional Images Requested',
    classes: 'bg-[#FDF2EF] text-[#B6493A] border-[#E8BEB4]',
  },
  completed: { label: 'Completed', classes: 'bg-[#EDF3EE] text-[#173F35] border-[#A8BBA5]' },
  declined: { label: 'Declined', classes: 'bg-[#F7F5EF] text-[#76827C] border-[#E7E8E1]' },
};

export const ClinicianConsultationsSection: React.FC<ClinicianConsultationsSectionProps> = ({
  currentUser,
  initialModule = 'consultations',
  onSelectCase,
  onNavigate,
  onRefreshCases,
}) => {
  const [moduleTab, setModuleTab] = useState<WorkspaceSubModule>(initialModule);
  const [consultations, setConsultations] = useState<ConsultationRecord[]>([]);
  const [assignedCases, setAssignedCases] = useState<SkinCase[]>([]);
  const [verifiedClinicians, setVerifiedClinicians] = useState<VerifiedClinicianItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [consultationGroup, setConsultationGroup] = useState<'pending' | 'active' | 'completed' | 'all'>('all');
  const [followupGroup, setFollowupGroup] = useState<'upcoming' | 'due' | 'completed'>('upcoming');
  const [searchQuery, setSearchQuery] = useState('');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [busyRespondId, setBusyRespondId] = useState<string | null>(null);

  // Clinician review form state
  const [observations, setObservations] = useState('');
  const [recommendations, setRecommendations] = useState('');
  const [requestAdditionalImages, setRequestAdditionalImages] = useState(false);
  const [inPersonRecommended, setInPersonRecommended] = useState(false);
  const [followUpDate, setFollowUpDate] = useState('');
  const [reviewStatus, setReviewStatus] = useState<string>('completed');
  const [submitting, setSubmitting] = useState(false);
  const [submitMessage, setSubmitMessage] = useState<string | null>(null);
  const [uploadingPhoto, setUploadingPhoto] = useState(false);
  const extraPhotoInputRef = React.useRef<HTMLInputElement | null>(null);

  // Patient Email-Based Connect With a Clinician state
  const [connectCaseId, setConnectCaseId] = useState('');
  const [connectEmail, setConnectEmail] = useState('');
  const [connectNotes, setConnectNotes] = useState('');
  const [connectBusy, setConnectBusy] = useState(false);
  const [connectStatusMsg, setConnectStatusMsg] = useState<string | null>(null);

  const handleConnectByEmail = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!connectCaseId.trim()) {
      setError('Please select a skin analysis case to attach to your consultation request.');
      return;
    }
    if (!connectEmail.trim() || !connectEmail.includes('@')) {
      setError('Please enter a valid verified clinician email address.');
      return;
    }
    setConnectBusy(true);
    setError(null);
    setConnectStatusMsg(null);
    try {
      const res = await connectClinicianByEmail({
        case_id: connectCaseId,
        clinician_email: connectEmail.trim(),
        patient_notes: connectNotes.trim() || undefined,
      });
      setConnectStatusMsg(
        `Connection request (${res.consultation_id}) sent to ${connectEmail.trim()}. Messaging unlocks once accepted.`
      );
      setConnectEmail('');
      setConnectNotes('');
      await loadWorkspaceData();
      if (res.consultation_id) setSelectedId(res.consultation_id);
      if (onRefreshCases) onRefreshCases();
    } catch (err: any) {
      setError(err.message || 'Unable to connect with clinician.');
    } finally {
      setConnectBusy(false);
    }
  };

  const handleUploadExtraPhoto = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !selected) return;
    setUploadingPhoto(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('case_id', selected.case_id);
      await uploadAndAnalyzeImage(fd);
      await sendConsultationMessage(
        selected.consultation_id,
        `Uploaded an additional skin image (${file.name}) attached to case ${selected.case_id} for review.`
      );
      await loadWorkspaceData();
      if (onRefreshCases) onRefreshCases();
    } catch (err: any) {
      setError(err.message || 'Unable to upload additional image.');
    } finally {
      setUploadingPhoto(false);
      if (extraPhotoInputRef.current) extraPhotoInputRef.current.value = '';
    }
  };

  useEffect(() => {
    setModuleTab(initialModule);
  }, [initialModule]);

  const isClinician = currentUser?.role === 'dermatologist';

  const loadWorkspaceData = useCallback(async () => {
    if (!currentUser) {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const [consRes, casesRes, clinRes] = await Promise.allSettled([
        fetchConsultations(),
        fetchCases(),
        !isClinician ? fetchVerifiedClinicians() : Promise.resolve([] as VerifiedClinicianItem[]),
      ]);
      if (consRes.status === 'fulfilled') {
        setConsultations(consRes.value);
        setSelectedId((prev) => {
          if (prev && consRes.value.some((c) => c.consultation_id === prev)) return prev;
          return consRes.value[0]?.consultation_id || null;
        });
      }
      if (casesRes.status === 'fulfilled') {
        setAssignedCases(casesRes.value);
        setConnectCaseId((prev) => prev || casesRes.value[0]?.case_id || '');
      }
      if (clinRes.status === 'fulfilled') setVerifiedClinicians(clinRes.value);
      setError(null);
    } catch (err: any) {
      setError(err.message || 'Unable to load clinical workspace data.');
    } finally {
      setLoading(false);
    }
  }, [currentUser, isClinician]);

  useEffect(() => {
    loadWorkspaceData();
  }, [loadWorkspaceData]);

  const selected = consultations.find((c) => c.consultation_id === selectedId) || null;

  useEffect(() => {
    if (selected) {
      setObservations(selected.observations || '');
      setRecommendations(selected.recommendations || '');
      setRequestAdditionalImages(Boolean(selected.request_additional_images));
      setInPersonRecommended(Boolean(selected.in_person_recommended));
      setFollowUpDate(selected.follow_up_date || '');
      setReviewStatus(selected.status === 'pending_review' ? 'completed' : selected.status === 'declined' ? 'in_review' : selected.status);
      setSubmitMessage(null);
    }
  }, [selected?.consultation_id]);

  // Real counts from MongoDB consultations
  const pendingCons = consultations.filter(
    (c) => c.status === 'pending_review' || c.status === 'additional_images_requested'
  );
  const activeCons = consultations.filter((c) => c.status === 'in_review');
  const completedCons = consultations.filter((c) => c.status === 'completed');
  const totalUnreadMsgs = consultations.reduce((sum, c) => sum + (c.unread_messages_count || 0), 0);

  const todayStr = new Date().toISOString().slice(0, 10);
  const followupsUpcoming = consultations.filter(
    (c) => Boolean(c.follow_up_date) && String(c.follow_up_date) > todayStr && c.status !== 'completed'
  );
  const followupsDue = consultations.filter(
    (c) => Boolean(c.follow_up_date) && String(c.follow_up_date) <= todayStr && c.status !== 'completed'
  );
  const followupsCompleted = consultations.filter(
    (c) => Boolean(c.follow_up_date) && c.status === 'completed'
  );

  // Assigned Patients derived strictly from consultations assigned/visible to this clinician
  const assignedPatientsMap = new Map<
    string,
    {
      patient_user_id: string;
      full_name: string;
      email?: string;
      age?: number;
      sex?: string;
      consultations: ConsultationRecord[];
    }
  >();
  consultations.forEach((c) => {
    if (!c.clinician_user_id && currentUser?.role === 'dermatologist') return;
    const pid = c.patient_user_id;
    const existing = assignedPatientsMap.get(pid);
    if (existing) {
      existing.consultations.push(c);
    } else {
      assignedPatientsMap.set(pid, {
        patient_user_id: pid,
        full_name: c.patient_info?.full_name || 'Patient',
        email: c.patient_info?.email,
        age: c.patient_info?.age,
        sex: (c.patient_info as any)?.sex || c.patient_info?.gender,
        consultations: [c],
      });
    }
  });
  const assignedPatients = Array.from(assignedPatientsMap.values());

  // Patient's assigned clinicians derived strictly from consultations
  const myCliniciansMap = new Map<string, { info: VerifiedClinicianItem; consultations: ConsultationRecord[] }>();
  consultations.forEach((c) => {
    if (c.clinician_info?.id) {
      const existing = myCliniciansMap.get(c.clinician_info.id);
      if (existing) existing.consultations.push(c);
      else myCliniciansMap.set(c.clinician_info.id, { info: c.clinician_info, consultations: [c] });
    }
  });
  const myAssignedClinicians = Array.from(myCliniciansMap.values());

  const handleRespondRequest = async (consultationId: string, decision: 'accept' | 'decline') => {
    let reason: string | undefined;
    if (decision === 'decline') {
      const entered = window.prompt('Please provide a reason for declining this review request:');
      if (entered === null || !entered.trim()) return;
      reason = entered.trim();
    }
    setBusyRespondId(consultationId);
    setError(null);
    try {
      const updated = await respondToConsultationRequest(consultationId, decision, reason);
      setConsultations((prev) => prev.map((c) => (c.consultation_id === updated.consultation_id ? updated : c)));
      setSelectedId(updated.consultation_id);
      if (decision === 'accept') {
        setModuleTab('consultations');
      }
      if (onRefreshCases) onRefreshCases();
    } catch (err: any) {
      setError(err.message || 'Action failed.');
    } finally {
      setBusyRespondId(null);
    }
  };

  const handleSaveReview = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected || !observations.trim()) return;
    setSubmitting(true);
    setSubmitMessage(null);
    setError(null);
    try {
      const updated = await submitClinicianReview(selected.consultation_id, {
        observations: observations.trim(),
        recommendations: recommendations.trim() || undefined,
        request_additional_images: requestAdditionalImages,
        in_person_recommended: inPersonRecommended,
        follow_up_date: followUpDate.trim() || undefined,
        status: reviewStatus,
      });
      setConsultations((prev) =>
        prev.map((c) => (c.consultation_id === updated.consultation_id ? updated : c))
      );
      setSubmitMessage('Clinical assessment submitted to MongoDB and patient notified.');
      if (onRefreshCases) onRefreshCases();
    } catch (err: any) {
      setError(err.message || 'Failed to submit clinical review.');
    } finally {
      setSubmitting(false);
    }
  };

  const activeConsultationList =
    consultationGroup === 'pending'
      ? pendingCons
      : consultationGroup === 'active'
        ? activeCons
        : consultationGroup === 'completed'
          ? completedCons
          : consultations;

  const filteredCases = assignedCases.filter((c) => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return true;
    const pred = c.predictions?.[0]?.predicted_name || c.predictions?.[0]?.predicted_class || '';
    return (
      (c.case_id || '').toLowerCase().includes(q) ||
      (c.patient_id || '').toLowerCase().includes(q) ||
      pred.toLowerCase().includes(q)
    );
  });

  const pred = selected?.predictions?.[0];
  const img = selected?.images?.[0];
  const quality = selected?.image_quality?.[0];

  const clinicianTabs: Array<{ id: WorkspaceSubModule; label: string; count?: number }> = [
    { id: 'patient_requests', label: 'Patient Requests', count: pendingCons.length },
    { id: 'assigned_patients', label: 'My Patients', count: assignedPatients.length },
    { id: 'patient_cases', label: 'Case Reviews', count: assignedCases.length },
    { id: 'consultations', label: 'Consultations', count: consultations.length },
    { id: 'messages', label: 'Messages', count: totalUnreadMsgs },
    { id: 'followups', label: 'Follow-ups', count: followupsUpcoming.length + followupsDue.length },
  ];

  const patientTabs: Array<{ id: WorkspaceSubModule; label: string; count?: number }> = [
    { id: 'consultations', label: 'Clinical Reviews', count: consultations.length },
    { id: 'my_clinician', label: 'My Clinician', count: myAssignedClinicians.length },
    { id: 'messages', label: 'Messages', count: totalUnreadMsgs },
    { id: 'followups', label: 'Follow-up Reminders', count: followupsUpcoming.length + followupsDue.length },
  ];

  const subTabs = isClinician ? clinicianTabs : patientTabs;

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* Header & Real MongoDB Stats */}
      <div className="bg-white border border-[#E7E8E1] rounded-3xl p-6 shadow-sm space-y-5">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider bg-[#EDF3EE] text-[#173F35] mb-1.5">
              <Stethoscope className="w-3.5 h-3.5" />
              {isClinician ? 'Verified Clinician Workspace' : 'Patient Clinical Care & Messaging'}
            </span>
            <h1 className="text-2xl font-extrabold text-[#28332F] tracking-tight">
              {isClinician
                ? 'Patient Requests, Case Reviews & Consultations'
                : 'Clinical Reviews, My Clinician & Direct Messages'}
            </h1>
            <p className="text-xs text-[#54615B] mt-0.5">
              {isClinician
                ? 'Manage patient review requests, submit physician observations separately from AI outputs, message patients, and track follow-ups.'
                : 'Communicate 1-to-1 with your assigned dermatologist, review observations, and track follow-up reminders.'}
            </p>
          </div>
          <button
            type="button"
            onClick={loadWorkspaceData}
            className="self-start px-3.5 py-2 rounded-xl border border-[#E7E8E1] bg-[#F7F5EF] hover:bg-[#EDF3EE] text-xs font-bold text-[#28332F] inline-flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>

        {/* Metrics Row */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          {isClinician ? (
            <>
              <div className="p-3 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1]">
                <span className="text-[10px] font-bold text-[#76827C] block">MY PATIENTS</span>
                <p className="text-xl font-extrabold text-[#173F35] mt-0.5">{assignedPatients.length}</p>
              </div>
              <div className="p-3 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1]">
                <span className="text-[10px] font-bold text-[#76827C] block">ASSIGNED CASES</span>
                <p className="text-xl font-extrabold text-[#28332F] mt-0.5">{assignedCases.length}</p>
              </div>
            </>
          ) : (
            <div className="p-3 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1]">
              <span className="text-[10px] font-bold text-[#76827C] block">MY CLINICIANS</span>
              <p className="text-xl font-extrabold text-[#173F35] mt-0.5">{myAssignedClinicians.length}</p>
            </div>
          )}
          <div className="p-3 rounded-2xl bg-[#FDF7ED] border border-[#E8D5B2]">
            <span className="text-[10px] font-bold text-[#946218] block">PENDING</span>
            <p className="text-xl font-extrabold text-[#946218] mt-0.5">{pendingCons.length}</p>
          </div>
          <div className="p-3 rounded-2xl bg-[#EDF3EE] border border-[#C5D4C6]">
            <span className="text-[10px] font-bold text-[#173F35] block">ACTIVE</span>
            <p className="text-xl font-extrabold text-[#173F35] mt-0.5">{activeCons.length}</p>
          </div>
          <div className="p-3 rounded-2xl bg-white border border-[#E7E8E1]">
            <span className="text-[10px] font-bold text-[#76827C] block">COMPLETED</span>
            <p className="text-xl font-extrabold text-[#173F35] mt-0.5">{completedCons.length}</p>
          </div>
          <div className="p-3 rounded-2xl bg-white border border-[#E7E8E1]">
            <span className="text-[10px] font-bold text-[#76827C] block">UNREAD MSGS / FOLLOW-UPS</span>
            <p className="text-xl font-extrabold text-[#D98B79] mt-0.5">
              {totalUnreadMsgs} / {followupsUpcoming.length + followupsDue.length}
            </p>
          </div>
        </div>

        {/* Sub-navigation */}
        <div className="flex flex-wrap gap-1.5 pt-2 border-t border-[#E7E8E1]">
          {subTabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setModuleTab(t.id)}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold border transition-all inline-flex items-center gap-1.5 ${
                moduleTab === t.id
                  ? 'bg-[#173F35] text-white border-[#173F35]'
                  : 'bg-[#F7F5EF] text-[#28332F] border-[#E7E8E1] hover:border-[#A8BBA5]'
              }`}
            >
              <span>{t.label}</span>
              {t.count !== undefined && t.count > 0 && (
                <span
                  className={`px-1.5 py-0.5 rounded-full text-[10px] font-extrabold ${
                    moduleTab === t.id ? 'bg-white text-[#173F35]' : 'bg-[#D98B79]/25 text-[#9E3F29]'
                  }`}
                >
                  {t.count}
                </span>
              )}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="p-3.5 rounded-2xl bg-[#FDF2EF] border border-[#D98B79] text-xs text-[#8E3A25] flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* VIEW: PATIENT REQUESTS TABLE (CLINICIAN) */}
      {isClinician && moduleTab === 'patient_requests' && (
        <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto space-y-4">
          <h2 className="text-base font-extrabold text-[#28332F]">
            Clinical Review Requests ({consultations.length})
          </h2>
          {consultations.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#76827C]">No clinical review requests available.</div>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>Case ID</th>
                  <th>Patient</th>
                  <th>Analysis Date</th>
                  <th>AI Prediction</th>
                  <th>Request Date</th>
                  <th>Status</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {consultations.map((c) => {
                  const p = c.predictions?.[0];
                  const badge = STATUS_BADGE[c.status] || {
                    label: c.status,
                    classes: 'bg-[#F7F5EF] text-[#54615B] border-[#E7E8E1]',
                  };
                  const busy = busyRespondId === c.consultation_id;
                  return (
                    <tr key={c.consultation_id}>
                      <td className="font-mono font-bold text-[#173F35]">{c.case_id}</td>
                      <td className="font-bold">{c.patient_info?.full_name || 'Patient'}</td>
                      <td>{c.case?.created_at ? new Date(c.case.created_at).toLocaleDateString() : '—'}</td>
                      <td>{p?.predicted_name || p?.predicted_class || 'N/A'}</td>
                      <td>{new Date(c.created_at).toLocaleDateString()}</td>
                      <td>
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${badge.classes}`}>
                          {badge.label}
                        </span>
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <div className="inline-flex items-center gap-1.5 justify-end">
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedId(c.consultation_id);
                              setModuleTab('consultations');
                            }}
                            className="px-2.5 py-1.5 rounded-xl bg-[#F7F5EF] hover:bg-[#EDF3EE] border border-[#E7E8E1] text-[#173F35] font-bold inline-flex items-center gap-1"
                          >
                            <FolderOpen className="w-3.5 h-3.5" /> Open Case
                          </button>
                          {c.status === 'pending_review' && (
                            <>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => handleRespondRequest(c.consultation_id, 'accept')}
                                className="px-2.5 py-1.5 rounded-xl bg-[#173F35] text-white font-bold inline-flex items-center gap-1 disabled:opacity-50"
                              >
                                <ThumbsUp className="w-3.5 h-3.5" /> Accept
                              </button>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => handleRespondRequest(c.consultation_id, 'decline')}
                                className="px-2.5 py-1.5 rounded-xl bg-[#FDF2EF] text-[#B6493A] border border-[#E8BEB4] font-bold inline-flex items-center gap-1 disabled:opacity-50"
                              >
                                <XCircle className="w-3.5 h-3.5" /> Decline
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* VIEW: CASE REVIEWS TABLE (CLINICIAN) */}
      {isClinician && moduleTab === 'patient_cases' && (
        <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h2 className="text-base font-extrabold text-[#28332F]">
                Assigned Cases &amp; Reviews ({filteredCases.length})
              </h2>
              <p className="text-xs text-[#76827C]">
                Only cases assigned to you or open in your clinical review queue are shown.
              </p>
            </div>
            <div className="relative w-full sm:w-72">
              <Search className="w-4 h-4 text-[#76827C] absolute left-3 top-2.5" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search case ID, patient, or prediction..."
                className="w-full bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl pl-9 pr-3 py-2 text-xs text-[#28332F] focus:outline-none focus:border-[#173F35]"
              />
            </div>
          </div>

          {filteredCases.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#76827C]">No assigned cases available.</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="table-custom w-full text-xs">
                <thead>
                  <tr>
                    <th>Case ID</th>
                    <th>Patient</th>
                    <th>Analysis Date</th>
                    <th>AI Prediction</th>
                    <th>Confidence</th>
                    <th>Review Status</th>
                    <th style={{ textAlign: 'right' }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredCases.map((c) => {
                    const p = c.predictions?.[0];
                    const con = c.consultations?.[0];
                    const matchedCon = consultations.find((co) => co.case_id === c.case_id);
                    return (
                      <tr key={c.case_id}>
                        <td className="font-mono font-bold text-[#173F35]">{c.case_id}</td>
                        <td>{matchedCon?.patient_info?.full_name || c.patient_id || 'Patient'}</td>
                        <td>{new Date(c.created_at).toLocaleDateString()}</td>
                        <td className="font-semibold">{p?.predicted_name || p?.predicted_class || c.status}</td>
                        <td className="font-mono font-bold">
                          {p?.confidence_score != null ? `${(Number(p.confidence_score) * 100).toFixed(1)}%` : 'N/A'}
                        </td>
                        <td className="capitalize">{(con?.status || 'unrequested').replace(/_/g, ' ')}</td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            type="button"
                            onClick={() => {
                              if (matchedCon) {
                                setSelectedId(matchedCon.consultation_id);
                                setModuleTab('consultations');
                              } else {
                                onSelectCase(c.case_id);
                              }
                            }}
                            className="px-3 py-1.5 rounded-xl bg-[#173F35] hover:bg-[#102D26] text-white text-[11px] font-bold inline-flex items-center gap-1"
                          >
                            <FolderOpen className="w-3.5 h-3.5" /> Open Case
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* VIEW: MY PATIENTS (CLINICIAN) */}
      {isClinician && moduleTab === 'assigned_patients' && (
        <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm space-y-4">
          <h2 className="text-base font-extrabold text-[#28332F]">
            My Assigned Patients ({assignedPatients.length})
          </h2>
          {assignedPatients.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#76827C]">
              No patients assigned yet. Accept a review request from Patient Requests to get started.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {assignedPatients.map((pat) => {
                const latest = pat.consultations[0];
                const latestPred = latest.predictions?.[0]?.predicted_name || latest.predictions?.[0]?.predicted_class || 'N/A';
                return (
                  <div key={pat.patient_user_id} className="p-4 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] space-y-2.5">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2.5">
                        <div className="w-9 h-9 rounded-xl bg-[#173F35] text-white flex items-center justify-center font-bold text-xs">
                          {pat.full_name.charAt(0).toUpperCase()}
                        </div>
                        <div>
                          <div className="text-sm font-extrabold text-[#28332F]">{pat.full_name}</div>
                          <div className="text-[11px] text-[#76827C]">
                            Latest Case: <span className="font-mono">{latest.case_id}</span>
                          </div>
                        </div>
                      </div>
                      <Users className="w-4 h-4 text-[#173F35]" />
                    </div>
                    <div className="text-xs text-[#54615B] space-y-0.5">
                      <div>Latest Analysis: <strong>{latestPred}</strong></div>
                      <div>Review Status: <strong className="capitalize">{latest.status.replace(/_/g, ' ')}</strong></div>
                      <div>
                        Last Communication:{' '}
                        <strong>
                          {latest.latest_message?.created_at
                            ? new Date(latest.latest_message.created_at).toLocaleString()
                            : new Date(latest.updated_at || latest.created_at).toLocaleDateString()}
                        </strong>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedId(latest.consultation_id);
                        setModuleTab('consultations');
                      }}
                      className="w-full py-2 rounded-xl bg-white hover:bg-[#EDF3EE] border border-[#E7E8E1] text-xs font-bold text-[#173F35]"
                    >
                      Open Patient
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* VIEW: MY CLINICIAN & EMAIL CONNECT (PATIENT) */}
      {!isClinician && (moduleTab === 'my_clinician' || moduleTab === 'consultations') && (
        <div className="bg-[#121816] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-2xl space-y-5 text-[#F1F5F3]">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <span className="text-[10px] font-extrabold uppercase tracking-widest text-[#3DD3A1]">
                Direct Verified Clinician Outreach
              </span>
              <h2 className="text-base font-extrabold text-[#F1F5F3]">
                Connect With a Clinician by Email
              </h2>
              <p className="text-xs text-[#B7C4BD]">
                Enter an administrator-approved dermatologist email address to share a screening case and start 1-to-1 consultation.
              </p>
            </div>
          </div>

          {connectStatusMsg && (
            <div className="p-3 rounded-xl bg-[#173F35]/50 border border-[#2BB686]/45 text-xs text-[#5CE1B5] font-semibold">
              {connectStatusMsg}
            </div>
          )}

          <form onSubmit={handleConnectByEmail} className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
            <div className="md:col-span-3">
              <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                Select Screening Case *
              </label>
              <select
                value={connectCaseId}
                onChange={(e) => setConnectCaseId(e.target.value)}
                required
                className="w-full bg-[#0B0F0E] border border-white/15 rounded-xl px-3 py-2.5 text-xs text-[#F1F5F3]"
              >
                {assignedCases.length === 0 ? (
                  <option value="">No uploaded cases yet</option>
                ) : (
                  assignedCases.map((c) => (
                    <option key={c.case_id} value={c.case_id}>
                      {c.case_id} ({c.predictions?.[0]?.predicted_name || c.status})
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="md:col-span-4">
              <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                Clinician Email Address *
              </label>
              <div className="relative">
                <Mail className="w-3.5 h-3.5 text-[#7F9188] absolute left-3 top-3" />
                <input
                  type="email"
                  value={connectEmail}
                  onChange={(e) => setConnectEmail(e.target.value)}
                  placeholder="doctor@hospital.org"
                  required
                  className="w-full bg-[#0B0F0E] border border-white/15 rounded-xl pl-9 pr-3 py-2.5 text-xs text-[#F1F5F3] placeholder-[#7F9188]"
                />
              </div>
            </div>

            <div className="md:col-span-3">
              <label className="block text-[11px] font-bold text-[#7F9188] uppercase mb-1">
                Notes for Clinician (Optional)
              </label>
              <input
                type="text"
                value={connectNotes}
                onChange={(e) => setConnectNotes(e.target.value)}
                placeholder="Symptoms, itchiness, duration..."
                className="w-full bg-[#0B0F0E] border border-white/15 rounded-xl px-3 py-2.5 text-xs text-[#F1F5F3] placeholder-[#7F9188]"
              />
            </div>

            <div className="md:col-span-2">
              <button
                type="submit"
                disabled={connectBusy || assignedCases.length === 0}
                className="w-full py-2.5 px-3 rounded-xl bg-[#173F35] hover:bg-[#1E5345] border border-[#2BB686]/45 text-white text-xs font-extrabold disabled:opacity-50"
              >
                {connectBusy ? 'Sending...' : 'Connect'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* VIEW: MY CLINICIAN (PATIENT) */}
      {!isClinician && moduleTab === 'my_clinician' && (
        <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm space-y-5">
          <div>
            <h2 className="text-base font-extrabold text-[#28332F]">My Assigned Clinician</h2>
            <p className="text-xs text-[#76827C]">
              Verified dermatologists assigned to your clinical review requests.
            </p>
          </div>

          {myAssignedClinicians.length === 0 ? (
            <div className="p-6 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] space-y-4">
              <p className="text-sm font-bold text-[#28332F]">No clinician assigned to your account yet.</p>
              <p className="text-xs text-[#54615B]">
                Open any AI skin analysis and click &ldquo;Request Clinical Review&rdquo; to connect with a verified dermatologist.
              </p>
              {verifiedClinicians.length > 0 && (
                <div>
                  <div className="text-[11px] font-bold uppercase text-[#76827C] mb-2">
                    Verified Dermatologists Available on DermAI ({verifiedClinicians.length})
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                    {verifiedClinicians.map((vc) => (
                      <div key={vc.id} className="p-3.5 rounded-xl bg-white border border-[#E7E8E1] text-xs space-y-1">
                        <div className="font-extrabold text-[#28332F]">{vc.full_name}</div>
                        <div className="text-[#173F35] font-semibold">{vc.specialization || 'Dermatology'}</div>
                        <div className="text-[#76827C]">{vc.medical_qualification} • {vc.clinic_name}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              <button
                type="button"
                onClick={() => onNavigate('history')}
                className="px-4 py-2 rounded-xl bg-[#173F35] text-white text-xs font-bold"
              >
                Select Analysis to Request Review
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {myAssignedClinicians.map(({ info, consultations: cList }) => (
                <div key={info.id} className="p-5 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <span className="inline-block px-2 py-0.5 rounded-full text-[10px] font-bold bg-[#EDF3EE] text-[#173F35] mb-1">
                        Verified Clinician
                      </span>
                      <h3 className="text-base font-extrabold text-[#28332F]">{info.full_name}</h3>
                      <p className="text-xs font-semibold text-[#173F35]">{info.specialization || 'Dermatology'}</p>
                    </div>
                    <UserCheck className="w-5 h-5 text-[#173F35]" />
                  </div>
                  <div className="text-xs text-[#54615B] space-y-1">
                    <div>Qualification: <strong>{info.medical_qualification || 'Verified MD'}</strong></div>
                    <div>Clinic / Hospital: <strong>{info.clinic_name || 'Clinical Partner'}</strong></div>
                    <div>Active / Past Reviews With You: <strong>{cList.length}</strong></div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedId(cList[0].consultation_id);
                      setModuleTab('messages');
                    }}
                    className="w-full py-2.5 rounded-xl bg-[#173F35] text-white text-xs font-bold inline-flex items-center justify-center gap-1.5"
                  >
                    <MessageSquare className="w-4 h-4" /> Message {info.full_name}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* VIEW: DEDICATED MESSAGES WORKSPACE (BOTH PATIENT & CLINICIAN) */}
      {moduleTab === 'messages' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-4 space-y-2.5">
            <h3 className="text-xs font-extrabold uppercase tracking-wider text-[#76827C] px-1">
              {isClinician ? 'Patient Conversations' : 'Clinician Conversations'} ({consultations.length})
            </h3>
            {consultations.length === 0 ? (
              <div className="bg-white border border-[#E7E8E1] rounded-2xl p-6 text-center text-xs text-[#76827C]">
                No active consultations to message yet.
              </div>
            ) : (
              consultations.map((c) => {
                const badge = STATUS_BADGE[c.status] || {
                  label: c.status,
                  classes: 'bg-[#F7F5EF] text-[#54615B] border-[#E7E8E1]',
                };
                return (
                  <button
                    key={c.consultation_id}
                    type="button"
                    onClick={() => setSelectedId(c.consultation_id)}
                    className={`w-full text-left p-4 rounded-2xl border transition-all space-y-1.5 ${
                      selectedId === c.consultation_id
                        ? 'bg-[#EDF3EE] border-[#173F35] shadow-xs'
                        : 'bg-white border-[#E7E8E1] hover:border-[#A8BBA5]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-extrabold text-[#28332F] truncate">
                        {isClinician
                          ? c.patient_info?.full_name || 'Patient'
                          : c.clinician_info?.full_name || 'Assigned Dermatologist'}
                      </span>
                      {(c.unread_messages_count || 0) > 0 && (
                        <span className="px-2 py-0.5 rounded-full bg-[#D98B79] text-white text-[10px] font-bold">
                          {c.unread_messages_count} unread
                        </span>
                      )}
                    </div>
                    {!isClinician && c.clinician_info?.specialization && (
                      <div className="text-[11px] text-[#54615B]">{c.clinician_info.specialization}</div>
                    )}
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-mono font-bold text-[#173F35]">Case {c.case_id}</span>
                      <span className={`px-2 py-0.5 rounded-full text-[9px] font-bold border ${badge.classes}`}>
                        {badge.label}
                      </span>
                    </div>
                    {c.latest_message && (
                      <p className="text-[11px] text-[#54615B] line-clamp-1 pt-0.5">
                        <strong>{c.latest_message.sender_name}:</strong> {c.latest_message.body}
                      </p>
                    )}
                    <div className="text-[10px] text-[#76827C]">
                      {new Date(c.latest_message?.created_at || c.updated_at || c.created_at).toLocaleString()}
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="lg:col-span-8 space-y-4">
            {selected ? (
              <>
                <div className="bg-white border border-[#E7E8E1] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div>
                    <div className="font-extrabold text-[#28332F] text-sm">
                      {isClinician
                        ? `Patient: ${selected.patient_info?.full_name || 'Patient'}`
                        : `Clinician: ${selected.clinician_info?.full_name || 'Pending Assignment'}`}
                    </div>
                    <div className="text-[#54615B]">
                      Case <span className="font-mono font-bold text-[#173F35]">{selected.case_id}</span>
                      {selected.follow_up_date ? ` • Follow-up: ${selected.follow_up_date}` : ''}
                    </div>
                    {selected.recommendations && (
                      <div className="mt-1 text-[#173F35] font-semibold">
                        Recommendations: {selected.recommendations}
                      </div>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {!isClinician && (
                      <>
                        <input
                          ref={extraPhotoInputRef}
                          type="file"
                          accept="image/jpeg,image/png,image/webp"
                          className="hidden"
                          onChange={handleUploadExtraPhoto}
                        />
                        <button
                          type="button"
                          disabled={uploadingPhoto}
                          onClick={() => extraPhotoInputRef.current?.click()}
                          className={`px-3 py-1.5 rounded-xl font-bold inline-flex items-center gap-1 ${
                            selected.request_additional_images
                              ? 'bg-[#D98B79] text-white'
                              : 'bg-[#EDF3EE] border border-[#A8BBA5] text-[#173F35]'
                          }`}
                        >
                          <UploadCloud className="w-3.5 h-3.5" />
                          {uploadingPhoto ? 'Uploading Photo...' : 'Send Additional Image'}
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      onClick={() => onSelectCase(selected.case_id)}
                      className="px-3 py-1.5 rounded-xl bg-[#F7F5EF] border border-[#E7E8E1] text-[#173F35] font-bold"
                    >
                      Open Case Dossier
                    </button>
                  </div>
                </div>

                <ConsultationChatPanel
                  consultationId={selected.consultation_id}
                  currentUser={currentUser}
                  onMessageSent={loadWorkspaceData}
                />
              </>
            ) : (
              <div className="bg-white border border-[#E7E8E1] rounded-2xl p-10 text-center text-xs text-[#76827C]">
                Select a conversation on the left to inspect message history and send messages.
              </div>
            )}
          </div>
        </div>
      )}

      {/* VIEW: FOLLOW-UPS / REMINDERS */}
      {moduleTab === 'followups' && (
        <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-extrabold text-[#28332F]">
              {isClinician ? 'Clinical Follow-ups Schedule' : 'Follow-up Reminders'}
            </h2>
            <div className="flex gap-1.5">
              {[
                { id: 'upcoming', label: `Upcoming (${followupsUpcoming.length})` },
                { id: 'due', label: `Due / Overdue (${followupsDue.length})` },
                { id: 'completed', label: `Completed (${followupsCompleted.length})` },
              ].map((fg) => (
                <button
                  key={fg.id}
                  type="button"
                  onClick={() => setFollowupGroup(fg.id as any)}
                  className={`px-3 py-1 rounded-full text-xs font-bold border ${
                    followupGroup === fg.id
                      ? 'bg-[#173F35] text-white border-[#173F35]'
                      : 'bg-[#F7F5EF] text-[#28332F] border-[#E7E8E1]'
                  }`}
                >
                  {fg.label}
                </button>
              ))}
            </div>
          </div>

          {(() => {
            const list =
              followupGroup === 'due'
                ? followupsDue
                : followupGroup === 'completed'
                  ? followupsCompleted
                  : followupsUpcoming;
            if (list.length === 0) {
              return (
                <div className="py-10 text-center text-xs text-[#76827C]">
                  No {followupGroup} follow-ups scheduled.
                </div>
              );
            }
            return (
              <div className="space-y-2.5">
                {list.map((c) => (
                  <div
                    key={c.consultation_id}
                    className="p-4 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] flex flex-wrap items-center justify-between gap-3"
                  >
                    <div>
                      <div className="text-xs font-mono font-bold text-[#173F35]">{c.case_id}</div>
                      <div className="text-sm font-extrabold text-[#28332F]">
                        {isClinician ? c.patient_info?.full_name : c.clinician_info?.full_name || 'Clinician Review'} — Date:{' '}
                        {c.follow_up_date}
                      </div>
                      <div className="text-xs text-[#54615B]">
                        {c.recommendations || c.observations || 'Follow-up evaluation scheduled'}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedId(c.consultation_id);
                        setModuleTab('consultations');
                      }}
                      className="px-3.5 py-2 rounded-xl bg-[#173F35] text-white text-xs font-bold"
                    >
                      Open Consultation
                    </button>
                  </div>
                ))}
              </div>
            );
          })()}
        </div>
      )}

      {/* VIEW: CONSULTATIONS / CASE REVIEW WORKSPACE */}
      {moduleTab === 'consultations' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Queue */}
          <div className="lg:col-span-4 space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: 'all', label: `All (${consultations.length})` },
                { id: 'pending', label: `Pending (${pendingCons.length})` },
                { id: 'active', label: `Active (${activeCons.length})` },
                { id: 'completed', label: `Completed (${completedCons.length})` },
              ].map((grp) => (
                <button
                  key={grp.id}
                  type="button"
                  onClick={() => setConsultationGroup(grp.id as any)}
                  className={`px-3 py-1 rounded-full text-[11px] font-bold border ${
                    consultationGroup === grp.id
                      ? 'bg-[#173F35] text-white border-[#173F35]'
                      : 'bg-white text-[#54615B] border-[#E7E8E1]'
                  }`}
                >
                  {grp.label}
                </button>
              ))}
            </div>

            {loading ? (
              <div className="bg-white border border-[#E7E8E1] rounded-2xl p-8 text-center text-xs text-[#76827C]">
                <RefreshCw className="w-5 h-5 animate-spin mx-auto mb-2 text-[#173F35]" />
                Loading consultations...
              </div>
            ) : activeConsultationList.length === 0 ? (
              <div className="bg-white border border-[#E7E8E1] rounded-2xl p-8 text-center space-y-2">
                <Stethoscope className="w-8 h-8 text-[#A8BBA5] mx-auto" />
                <p className="text-sm font-bold text-[#28332F]">No clinical review requests available.</p>
                <p className="text-xs text-[#76827C]">
                  {isClinician
                    ? 'Requested patient reviews will appear here.'
                    : 'Open any skin analysis result and click "Request Clinical Review" to connect with a dermatologist.'}
                </p>
                {!isClinician && (
                  <button
                    type="button"
                    onClick={() => onNavigate('history')}
                    className="mt-2 px-4 py-2 rounded-xl bg-[#173F35] text-white text-xs font-bold"
                  >
                    Open My Cases
                  </button>
                )}
              </div>
            ) : (
              <div className="space-y-2.5">
                {activeConsultationList.map((item) => {
                  const badge = STATUS_BADGE[item.status] || {
                    label: item.status,
                    classes: 'bg-[#F7F5EF] text-[#54615B] border-[#E7E8E1]',
                  };
                  const active = selectedId === item.consultation_id;
                  const pName = item.predictions?.[0]?.predicted_name || item.predictions?.[0]?.predicted_class || 'Pending AI';
                  return (
                    <button
                      key={item.consultation_id}
                      type="button"
                      onClick={() => setSelectedId(item.consultation_id)}
                      className={`w-full text-left p-4 rounded-2xl border transition-all ${
                        active
                          ? 'bg-[#EDF3EE] border-[#173F35] shadow-sm'
                          : 'bg-white border-[#E7E8E1] hover:border-[#A8BBA5]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-1.5">
                        <span className="text-[11px] font-mono font-bold text-[#173F35]">{item.case_id}</span>
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${badge.classes}`}>
                          {badge.label}
                        </span>
                      </div>
                      <p className="text-sm font-extrabold text-[#28332F] truncate">
                        {isClinician
                          ? item.patient_info?.full_name || 'Patient Case'
                          : item.clinician_info?.full_name || 'Assigned Dermatology Review'}
                      </p>
                      <p className="text-xs text-[#54615B] mt-0.5 truncate">AI Screening: {pName}</p>
                      <div className="flex items-center justify-between mt-2 text-[11px] text-[#76827C]">
                        <span>{new Date(item.created_at).toLocaleDateString()}</span>
                        {(item.unread_messages_count || 0) > 0 && (
                          <span className="px-2 py-0.5 rounded-full bg-[#D98B79] text-white text-[10px] font-bold">
                            {item.unread_messages_count} unread msg
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Right Detailed Case Review & Messaging */}
          <div className="lg:col-span-8">
            {!selected ? (
              <div className="bg-white border border-[#E7E8E1] rounded-3xl p-12 text-center text-sm text-[#76827C]">
                Select a consultation to view patient details, AI outputs, clinical review controls, and private messages.
              </div>
            ) : (
              <div className="space-y-5">
                <div className="bg-white border border-[#E7E8E1] rounded-3xl p-5 sm:p-6 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-[#E7E8E1]">
                    <div>
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="px-2.5 py-0.5 rounded-lg bg-[#F7F5EF] border border-[#E7E8E1] font-mono text-xs font-bold text-[#173F35]">
                          {selected.case_id}
                        </span>
                        <span className="text-xs text-[#76827C]">
                          Requested {new Date(selected.created_at).toLocaleString()}
                        </span>
                      </div>
                      <h2 className="text-lg font-extrabold text-[#28332F] mt-1">
                        {isClinician
                          ? `Patient: ${selected.patient_info?.full_name || 'Patient'}`
                          : `Clinician: ${selected.clinician_info?.full_name || 'Pending Assignment'}`}
                      </h2>
                      {isClinician && selected.patient_info && (
                        <p className="text-xs text-[#54615B]">
                          Age: {selected.patient_info.age ?? 'N/A'} | Sex: {(selected.patient_info as any).sex || 'N/A'} | Site:{' '}
                          {selected.case?.anatomical_site || 'Not specified'} | Notes:{' '}
                          {selected.case?.clinical_notes || 'None'}
                        </p>
                      )}
                      {!isClinician && selected.clinician_info && (
                        <p className="text-xs text-[#54615B] flex items-center gap-2 mt-0.5">
                          <UserCheck className="w-3.5 h-3.5 text-[#173F35]" />
                          <span>
                            {selected.clinician_info.medical_qualification || 'Verified Clinician'} •{' '}
                            {selected.clinician_info.specialization || 'Dermatology'} •{' '}
                            <Building2 className="w-3 h-3 inline" /> {selected.clinician_info.clinic_name || 'Clinical Partner'}
                          </span>
                        </p>
                      )}
                    </div>

                    <div className="flex flex-wrap gap-2">
                      {isClinician && selected.status === 'pending_review' && (
                        <button
                          type="button"
                          onClick={() => handleRespondRequest(selected.consultation_id, 'accept')}
                          className="px-3.5 py-2 rounded-xl bg-[#173F35] text-white text-xs font-bold inline-flex items-center gap-1.5"
                        >
                          <ThumbsUp className="w-3.5 h-3.5" /> Accept Review
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onSelectCase(selected.case_id)}
                        className="px-3.5 py-2 rounded-xl bg-[#F7F5EF] hover:bg-[#EDF3EE] border border-[#E7E8E1] text-xs font-bold text-[#173F35] inline-flex items-center gap-1.5"
                      >
                        <FileText className="w-3.5 h-3.5" /> Open Full XAI Dossier
                      </button>
                    </div>
                  </div>

                  {selected.patient_notes && (
                    <div className="p-3.5 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1]">
                      <span className="text-[10px] font-extrabold uppercase tracking-wider text-[#76827C] block mb-1">
                        Patient Context Notes
                      </span>
                      <p className="text-xs text-[#28332F]">{selected.patient_notes}</p>
                    </div>
                  )}

                  {selected.status === 'declined' && selected.decline_reason && (
                    <div className="p-3.5 rounded-2xl bg-[#FDF2EF] border border-[#D98B79] text-xs text-[#8E3A25]">
                      <strong>Review Request Declined:</strong> {selected.decline_reason}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* AI ANALYSIS (SEPARATE FROM CLINICIAN REVIEW) */}
                    <div className="p-4 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#173F35]">
                          <Sparkles className="w-3.5 h-3.5" /> AI Analysis Output
                        </span>
                        <span className="text-[10px] font-bold text-[#76827C]">
                          {pred?.model_name || 'PyTorch'} ({pred?.model_version || 'v2'})
                        </span>
                      </div>
                      <p className="text-sm font-extrabold text-[#28332F]">
                        {pred?.predicted_name || pred?.predicted_class || 'Awaiting Analysis'}
                      </p>
                      <div className="text-xs text-[#54615B] flex flex-wrap gap-3">
                        <span>
                          Confidence:{' '}
                          <strong>
                            {pred?.confidence_score != null ? `${(Number(pred.confidence_score) * 100).toFixed(1)}%` : 'N/A'}
                          </strong>
                        </span>
                        <span>
                          Quality: <strong>{quality?.overall_quality || 'N/A'}</strong>
                        </span>
                      </div>
                      {Array.isArray(pred?.top_3_predictions) && pred.top_3_predictions.length > 0 && (
                        <div className="text-[11px] text-[#54615B] bg-white p-2 rounded-xl border border-[#E7E8E1]">
                          <strong className="block text-[10px] text-[#76827C] uppercase">Top 3 Predictions</strong>
                          {pred.top_3_predictions.slice(0, 3).map((t: any, idx: number) => (
                            <div key={idx} className="flex justify-between">
                              <span>#{idx + 1} {t.name || t.class}</span>
                              <span className="font-mono font-bold">
                                {t.percentage != null ? `${Number(t.percentage).toFixed(1)}%` : `${(Number(t.probability || 0) * 100).toFixed(1)}%`}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                      {img && (
                        <div className="grid grid-cols-2 gap-2 pt-1">
                          {(img.filename || img.original_image) && (
                            <div className="rounded-xl overflow-hidden border border-[#E7E8E1] bg-white">
                              <img
                                src={getImageUrl(img.filename || img.original_image)}
                                alt="Original"
                                className="w-full h-24 object-cover"
                              />
                              <div className="text-[10px] font-bold text-center py-1 text-[#76827C]">Original</div>
                            </div>
                          )}
                          {img.processed_filename && (
                            <div className="rounded-xl overflow-hidden border border-[#E7E8E1] bg-white">
                              <img
                                src={getImageUrl(img.processed_filename)}
                                alt="Preprocessed"
                                className="w-full h-24 object-cover"
                              />
                              <div className="text-[10px] font-bold text-center py-1 text-[#76827C]">224×224 Input</div>
                            </div>
                          )}
                          {img.gradcam_heatmap && (
                            <div className="rounded-xl overflow-hidden border border-[#E7E8E1] bg-white">
                              <img
                                src={getImageUrl(img.gradcam_heatmap)}
                                alt="Grad-CAM Heatmap"
                                className="w-full h-24 object-cover"
                              />
                              <div className="text-[10px] font-bold text-center py-1 text-[#173F35]">Grad-CAM Heatmap</div>
                            </div>
                          )}
                          {img.gradcam_overlay && (
                            <div className="rounded-xl overflow-hidden border border-[#E7E8E1] bg-white">
                              <img
                                src={getImageUrl(img.gradcam_overlay)}
                                alt="Grad-CAM Overlay"
                                className="w-full h-24 object-cover"
                              />
                              <div className="text-[10px] font-bold text-center py-1 text-[#173F35]">Grad-CAM Overlay</div>
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    {/* CLINICIAN REVIEW */}
                    <div className="p-4 rounded-2xl bg-white border border-[#A8BBA5] space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#173F35]">
                          <Stethoscope className="w-3.5 h-3.5" /> Clinician Review &amp; Assessment
                        </span>
                        {selected.reviewed_at && (
                          <span className="text-[10px] text-[#76827C]">
                            Reviewed {new Date(selected.reviewed_at).toLocaleDateString()}
                          </span>
                        )}
                      </div>

                      {isClinician ? (
                        <form onSubmit={handleSaveReview} className="space-y-2.5">
                          <div>
                            <label className="block text-[10px] font-bold uppercase text-[#76827C] mb-1">
                              Clinical Observations *
                            </label>
                            <textarea
                              rows={3}
                              required
                              value={observations}
                              onChange={(e) => setObservations(e.target.value)}
                              placeholder="Enter clinical examination findings separately from AI screening..."
                              className="w-full bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl px-3 py-2 text-xs text-[#28332F] focus:outline-none focus:border-[#173F35] focus:bg-white"
                            />
                          </div>
                          <div>
                            <label className="block text-[10px] font-bold uppercase text-[#76827C] mb-1">
                              Recommendations
                            </label>
                            <textarea
                              rows={2}
                              value={recommendations}
                              onChange={(e) => setRecommendations(e.target.value)}
                              placeholder="Care recommendations, precautions, or treatment guidance..."
                              className="w-full bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl px-3 py-2 text-xs text-[#28332F] focus:outline-none focus:border-[#173F35] focus:bg-white"
                            />
                          </div>
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            <div>
                              <label className="block text-[10px] font-bold uppercase text-[#76827C] mb-1">
                                Follow-up Date
                              </label>
                              <input
                                type="date"
                                value={followUpDate}
                                onChange={(e) => setFollowUpDate(e.target.value)}
                                className="w-full bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl px-2.5 py-1.5 text-xs text-[#28332F]"
                              />
                            </div>
                            <div>
                              <label className="block text-[10px] font-bold uppercase text-[#76827C] mb-1">
                                Review Status
                              </label>
                              <select
                                value={reviewStatus}
                                onChange={(e) => setReviewStatus(e.target.value)}
                                className="w-full bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl px-2.5 py-1.5 text-xs text-[#28332F]"
                              >
                                <option value="in_review">Active Consultation</option>
                                <option value="additional_images_requested">Additional Image Requested</option>
                                <option value="completed">Review Completed</option>
                              </select>
                            </div>
                          </div>
                          <div className="flex flex-wrap gap-4 pt-1 text-xs text-[#28332F]">
                            <label className="inline-flex items-center gap-1.5 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={requestAdditionalImages}
                                onChange={(e) => setRequestAdditionalImages(e.target.checked)}
                              />
                              <span>Request additional image</span>
                            </label>
                            <label className="inline-flex items-center gap-1.5 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={inPersonRecommended}
                                onChange={(e) => setInPersonRecommended(e.target.checked)}
                              />
                              <span>In-person consultation recommended</span>
                            </label>
                          </div>

                          {submitMessage && (
                            <div className="p-2 rounded-xl bg-[#EDF3EE] text-[#173F35] text-xs font-bold flex items-center gap-1.5">
                              <CheckCircle2 className="w-4 h-4 shrink-0" /> {submitMessage}
                            </div>
                          )}

                          <button
                            type="submit"
                            disabled={submitting || !observations.trim()}
                            className="w-full py-2.5 rounded-xl bg-[#173F35] hover:bg-[#102D26] text-white text-xs font-bold disabled:opacity-50"
                          >
                            {submitting ? 'Submitting Review...' : 'Submit Clinical Review'}
                          </button>
                        </form>
                      ) : (
                        <div className="space-y-3 text-xs">
                          {selected.observations ? (
                            <>
                              <div className="p-3 rounded-xl bg-[#EDF3EE] border border-[#A8BBA5]">
                                <span className="text-[10px] font-bold uppercase text-[#173F35] block mb-1">
                                  Clinician Observations
                                </span>
                                <p className="text-[#28332F] leading-relaxed">{selected.observations}</p>
                              </div>
                              {selected.recommendations && (
                                <div className="p-3 rounded-xl bg-[#F7F5EF] border border-[#E7E8E1]">
                                  <span className="text-[10px] font-bold uppercase text-[#76827C] block mb-1">
                                    Medical Recommendations
                                  </span>
                                  <p className="text-[#28332F] leading-relaxed">{selected.recommendations}</p>
                                </div>
                              )}
                              <div className="flex flex-wrap gap-2">
                                {selected.follow_up_date && (
                                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#EDF3EE] text-[#173F35] font-bold">
                                    <Calendar className="w-3.5 h-3.5" /> Follow-up: {selected.follow_up_date}
                                  </span>
                                )}
                                {selected.request_additional_images && (
                                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FDF7ED] text-[#946218] font-bold">
                                    <Camera className="w-3.5 h-3.5" /> Additional Image Requested
                                  </span>
                                )}
                                {selected.in_person_recommended && (
                                  <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#FDF2EF] text-[#B6493A] font-bold">
                                    In-Person Clinic Visit Recommended
                                  </span>
                                )}
                              </div>
                            </>
                          ) : (
                            <div className="p-4 rounded-xl bg-[#F7F5EF] border border-[#E7E8E1] text-[#54615B] flex items-center gap-2">
                              <Clock className="w-4 h-4 text-[#946218] shrink-0" />
                              <span>Awaiting verified dermatologist review. You will be notified upon update.</span>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Previous Relevant Analyses for this Patient */}
                  {isClinician && (() => {
                    const priorCases = assignedCases.filter(
                      (c) => c.user_id === selected.patient_user_id && c.case_id !== selected.case_id
                    );
                    if (priorCases.length === 0) return null;
                    return (
                      <div className="p-4 rounded-2xl bg-[#F7F5EF] border border-[#E7E8E1] space-y-2">
                        <div className="text-[11px] font-extrabold uppercase tracking-wider text-[#173F35]">
                          Previous Relevant Analyses ({priorCases.length})
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {priorCases.slice(0, 4).map((pc) => {
                            const p0 = pc.predictions?.[0];
                            return (
                              <button
                                key={pc.case_id}
                                type="button"
                                onClick={() => onSelectCase(pc.case_id)}
                                className="text-left p-2.5 rounded-xl bg-white border border-[#E7E8E1] hover:border-[#173F35] text-xs flex items-center justify-between gap-2"
                              >
                                <div>
                                  <span className="font-mono font-bold text-[#173F35] block">{pc.case_id}</span>
                                  <span className="text-[#54615B]">
                                    {p0?.predicted_name || p0?.predicted_class || pc.status}
                                  </span>
                                </div>
                                <span className="text-[10px] text-[#76827C]">
                                  {new Date(pc.created_at).toLocaleDateString()}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })()}
                </div>

                {/* Integrated 1-to-1 Messaging */}
                <ConsultationChatPanel
                  consultationId={selected.consultation_id}
                  currentUser={currentUser}
                  onMessageSent={loadWorkspaceData}
                />
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
