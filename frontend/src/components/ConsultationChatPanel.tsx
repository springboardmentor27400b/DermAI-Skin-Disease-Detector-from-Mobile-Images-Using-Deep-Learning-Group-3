import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Send, MessageSquare, RefreshCw, AlertCircle, Lock } from 'lucide-react';
import {
  ChatMessage,
  User,
  fetchConsultationMessages,
  sendConsultationMessage,
} from '../api';

interface ConsultationChatPanelProps {
  consultationId: string;
  currentUser: User | null;
  onMessageSent?: () => void;
}

export const ConsultationChatPanel: React.FC<ConsultationChatPanelProps> = ({
  consultationId,
  currentUser,
  onMessageSent,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState('');
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const loadMessages = useCallback(async () => {
    try {
      const res = await fetchConsultationMessages(consultationId);
      setMessages(res.messages || []);
      setError(null);
    } catch (err: any) {
      setError(err.message || 'Unable to load consultation conversation.');
    } finally {
      setLoading(false);
    }
  }, [consultationId]);

  useEffect(() => {
    setLoading(true);
    loadMessages();
    const timer = setInterval(loadMessages, 8000);
    return () => clearInterval(timer);
  }, [loadMessages]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages.length]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = draft.trim();
    if (!clean || sending) return;
    setSending(true);
    setError(null);
    try {
      const created = await sendConsultationMessage(consultationId, clean);
      setMessages((prev) => [...prev, created]);
      setDraft('');
      if (onMessageSent) onMessageSent();
    } catch (err: any) {
      setError(err.message || 'Failed to send message.');
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="bg-white border border-[#E7E8E1] rounded-2xl overflow-hidden flex flex-col">
      {/* Header */}
      <div className="px-4 py-3 bg-[#F7F5EF] border-b border-[#E7E8E1] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <MessageSquare className="w-4 h-4 text-[#173F35]" />
          <h4 className="text-xs font-extrabold text-[#28332F] uppercase tracking-wider">
            Private Patient–Clinician Conversation
          </h4>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1 text-[10px] font-bold text-[#76827C]">
            <Lock className="w-3 h-3 text-[#173F35]" /> 1-to-1 Scoped
          </span>
          <button
            type="button"
            onClick={loadMessages}
            className="p-1.5 rounded-lg hover:bg-white text-[#76827C] hover:text-[#173F35]"
            title="Refresh messages"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Messages Feed */}
      <div
        ref={scrollRef}
        className="p-4 space-y-3 max-h-72 min-h-[180px] overflow-y-auto bg-[#FBFBF8]"
      >
        {loading ? (
          <div className="flex items-center justify-center py-8 text-xs text-[#76827C]">
            <RefreshCw className="w-4 h-4 animate-spin mr-2" /> Loading secure thread...
          </div>
        ) : error ? (
          <div className="p-3 rounded-xl bg-[#FDF2EF] border border-[#D98C78] text-xs text-[#8E3A25] flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        ) : messages.length === 0 ? (
          <div className="text-center py-8 text-xs text-[#76827C]">
            No messages exchanged yet. Start a direct conversation about this skin analysis below.
          </div>
        ) : (
          messages.map((msg) => {
            const isMine = currentUser?.id === msg.sender_user_id;
            const senderIsClinician = msg.sender_role === 'dermatologist';
            return (
              <div
                key={msg.message_id}
                className={`flex flex-col ${isMine ? 'items-end' : 'items-start'}`}
              >
                <div className="flex items-center gap-1.5 mb-1 px-1">
                  <span className="text-[11px] font-bold text-[#28332F]">{msg.sender_name}</span>
                  <span
                    className={`px-1.5 py-0.5 rounded-full text-[9px] font-extrabold uppercase ${
                      senderIsClinician
                        ? 'bg-[#EDF3EE] text-[#173F35]'
                        : 'bg-[#EEF2EC] text-[#5B645D]'
                    }`}
                  >
                    {senderIsClinician ? 'Clinician' : 'Patient'}
                  </span>
                  <span className="text-[10px] text-[#76827C]">
                    {new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </div>
                <div
                  className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed shadow-xs ${
                    isMine
                      ? 'bg-[#173F35] text-white rounded-br-sm'
                      : 'bg-white border border-[#E7E8E1] text-[#28332F] rounded-bl-sm'
                  }`}
                >
                  {msg.body}
                </div>
                {isMine && (
                  <span className="text-[10px] text-[#76827C] mt-0.5 px-1">
                    {msg.is_read ? 'Read' : 'Delivered'}
                  </span>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={handleSend}
        className="p-3 bg-white border-t border-[#E7E8E1] flex items-center gap-2"
      >
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Write a clinical follow-up question or note..."
          className="flex-1 bg-[#F7F5EF] border border-[#E7E8E1] rounded-xl px-3.5 py-2 text-xs text-[#28332F] focus:outline-none focus:border-[#173F35] focus:bg-white"
        />
        <button
          type="submit"
          disabled={!draft.trim() || sending}
          className="px-4 py-2 rounded-xl bg-[#173F35] hover:bg-[#102D26] text-white text-xs font-bold inline-flex items-center gap-1.5 disabled:opacity-50"
        >
          {sending ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
          Send
        </button>
      </form>
    </div>
  );
};
