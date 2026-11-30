import { useEffect, useState, type FormEvent } from "react";

import { api, type ClinicalNote, type ClinicianPatient } from "@/lib/api";

export function ClinicianNotesPanel({ patient }: { patient: ClinicianPatient }) {
  const [notes, setNotes] = useState<ClinicalNote[]>([]);
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");

    api
      .clinicalNotes(patient.id)
      .then((result) => {
        if (active) setNotes(result.notes);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to load clinical notes.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [patient.id]);

  async function addNote(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setSuccess("");

    try {
      const note = await api.addClinicalNote(patient.id, content.trim());
      setNotes((current) => [note, ...current]);
      setContent("");
      setSuccess("Clinical note saved.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to save clinical note.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="mt-5 rounded-2xl border border-border bg-secondary/30 p-5">
      <div>
        <p className="text-sm font-semibold uppercase tracking-wide text-primary">
          Patient {patient.id}
        </p>
        <h3 className="mt-1 font-display text-xl font-semibold text-navy">
          Clinical notes for {patient.name}
        </h3>
      </div>

      <form onSubmit={addNote} className="mt-4 space-y-3">
        <div>
          <label
            htmlFor="clinical-note-content"
            className="mb-1.5 block text-sm font-medium text-navy"
          >
            Add a clinical note
          </label>
          <textarea
            id="clinical-note-content"
            className="input-field min-h-28 resize-y"
            minLength={1}
            maxLength={5000}
            required
            value={content}
            onChange={(event) => setContent(event.target.value)}
            placeholder="Enter a relevant clinical note."
          />
          <p className="mt-1 text-right text-xs text-muted-foreground">{content.length}/5000</p>
        </div>
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        {success && (
          <p role="status" className="text-sm text-primary">
            {success}
          </p>
        )}
        <button type="submit" disabled={saving} className="btn-primary px-4 py-2">
          {saving ? "Saving..." : "Save clinical note"}
        </button>
      </form>

      <div className="mt-6">
        <h4 className="font-semibold text-navy">Previous notes</h4>
        {loading ? (
          <p className="mt-3 text-sm text-muted-foreground" role="status">
            Loading clinical notes...
          </p>
        ) : notes.length === 0 ? (
          <p className="mt-3 text-sm text-muted-foreground">No clinical notes have been added.</p>
        ) : (
          <ul className="mt-3 space-y-3">
            {notes.map((note) => (
              <li key={note.id} className="rounded-xl bg-background p-4">
                <p className="whitespace-pre-wrap text-sm">{note.content}</p>
                <p className="mt-2 text-xs text-muted-foreground">
                  {note.author_name ?? "Care team"} · {new Date(note.created_at).toLocaleString()}
                </p>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
