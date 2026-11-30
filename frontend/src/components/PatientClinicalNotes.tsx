import { useEffect, useState } from "react";
import { api, type ClinicalNote } from "@/lib/api";

export function PatientClinicalNotes({ patientId }: { patientId: number }) {
  const [notes, setNotes] = useState<ClinicalNote[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");

    api
      .clinicalNotes(patientId)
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
  }, [patientId]);

  return (
    <section className="card-surface mt-6 p-6">
      <h2 className="font-display text-xl font-semibold text-navy">Clinical Notes</h2>
      <p className="mt-1 text-sm text-muted-foreground">
        Notes added by your authorized care team. Patients can view notes but cannot edit them.
      </p>

      {loading ? (
        <p role="status" className="mt-4 text-sm text-muted-foreground">
          Loading clinical notes...
        </p>
      ) : error ? (
        <p role="alert" className="mt-4 text-sm text-destructive">
          {error}
        </p>
      ) : notes.length === 0 ? (
        <p className="mt-4 text-sm text-muted-foreground">No clinical notes are available.</p>
      ) : (
        <ul className="mt-4 space-y-3">
          {notes.map((note) => (
            <li key={note.id} className="rounded-xl border border-border bg-background p-4">
              <p className="whitespace-pre-wrap text-sm">{note.content}</p>
              <p className="mt-3 text-xs text-muted-foreground">
                {note.author_name ?? "Care team"} · {new Date(note.created_at).toLocaleString()}
              </p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
