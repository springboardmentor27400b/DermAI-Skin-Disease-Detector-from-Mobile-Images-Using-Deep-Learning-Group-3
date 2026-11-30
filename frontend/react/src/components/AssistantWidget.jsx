import { useEffect, useRef, useState } from "react";
import { getAssistantStatus, sendAssistantMessage } from "../api/client.js";

const SUGGESTIONS = ["What does confidence mean?", "How do I download a report?", "Can this result diagnose me?"];

export function AssistantWidget() {
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState("guided");
  const [statusLoaded, setStatusLoaded] = useState(false);
  const [messages, setMessages] = useState([{ id: "welcome", role: "assistant", text: "Hi, I can explain DermAI features, confidence scores, and follow-up priorities. I can’t diagnose a skin condition." }]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const listRef = useRef(null);

  useEffect(() => {
    if (!open || statusLoaded) return;
    let active = true;
    getAssistantStatus().then((status) => {
      if (active) setMode(status.mode || "guided");
    }).catch(() => {
      if (active) setMode("guided");
    }).finally(() => { if (active) setStatusLoaded(true); });
    return () => { active = false; };
  }, [open, statusLoaded]);

  useEffect(() => {
    if (listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight;
  }, [messages, busy]);

  async function submit(event, suggested) {
    event?.preventDefault();
    const message = String(suggested ?? draft).trim();
    if (!message || busy) return;
    setDraft(""); setError(""); setNotice(""); setBusy(true);
    setMessages((old) => [...old, { id: `${Date.now()}-user`, role: "user", text: message }]);
    try {
      const result = await sendAssistantMessage(message);
      setMode(result.mode || "guided");
      setNotice(result.notice || "");
      setMessages((old) => [...old, { id: `${Date.now()}-assistant`, role: "assistant", text: result.reply || "I couldn't prepare a reply." }]);
    } catch (cause) {
      setError(cause.message || "The assistant could not be reached.");
    } finally { setBusy(false); }
  }

  return <div className="assistant-widget">
    {open && <section className="assistant-panel" aria-label="DermAI assistant">
      <header className="assistant-panel-header"><span className="assistant-avatar" aria-hidden="true">✧</span><div><strong>DermAI Assistant</strong><small>{mode === "ai" ? "AI service connected" : "Guided answers"} · Not a diagnosis</small></div><button type="button" aria-label="Close assistant" onClick={() => setOpen(false)}>×</button></header>
      <div className="assistant-privacy">Text only. Don’t include your name, contact details, or a photo. A configured AI service receives your message text.</div>
      <div className="assistant-messages" ref={listRef} role="log" aria-live="polite">{messages.map((message) => <p className={`assistant-message ${message.role}`} key={message.id}>{message.text}</p>)}{busy && <p className="assistant-message assistant" role="status">Thinking…</p>}</div>
      {messages.length === 1 && <div className="assistant-suggestions">{SUGGESTIONS.map((suggestion) => <button type="button" key={suggestion} disabled={busy} onClick={(event) => submit(event, suggestion)}>{suggestion}</button>)}</div>}
      {notice && <p className="assistant-notice" role="status">{notice}</p>}
      {error && <p className="assistant-error" role="alert">{error}</p>}
      <form className="assistant-form" onSubmit={submit}><input aria-label="Message DermAI assistant" maxLength={1200} value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="Ask about DermAI…" /><button className="button button-primary" type="submit" disabled={busy || !draft.trim()} aria-label="Send message">Send</button></form>
    </section>}
    <button className="assistant-toggle" type="button" aria-expanded={open} aria-label={open ? "Close DermAI assistant" : "Open DermAI assistant"} onClick={() => setOpen((value) => !value)}><span aria-hidden="true">✧</span><span>{open ? "Close" : "Ask DermAI"}</span></button>
  </div>;
}
