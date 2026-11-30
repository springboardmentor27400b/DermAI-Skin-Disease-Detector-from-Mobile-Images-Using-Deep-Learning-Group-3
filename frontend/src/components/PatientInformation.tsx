import { useEffect, useState, type FormEvent } from "react";

import {
  api,
  type ClinicalNote,
  type PatientInformation as PatientInformationData,
} from "@/lib/api";

type PatientInformationForm = Pick<
  PatientInformationData,
  "age" | "gender" | "medical_history" | "known_allergies"
>;

const emptyForm: PatientInformationForm = {
  age: null,
  gender: null,
  medical_history: "",
  known_allergies: "",
};

const genders: Array<{
  value: NonNullable<PatientInformationData["gender"]>;
  label: string;
}> = [
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
  { value: "non_binary", label: "Non-binary" },
  { value: "other", label: "Other" },
  { value: "prefer_not_to_say", label: "Prefer not to say" },
];

export function PatientInformation() {
  const [profile, setProfile] = useState<PatientInformationData | null>(null);
  const [form, setForm] = useState<PatientInformationForm>(emptyForm);
  const [notes, setNotes] = useState<ClinicalNote[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [notesError, setNotesError] = useState("");
  const [success, setSuccess] = useState("");

  useEffect(() => {
    let active = true;

    async function loadPatientInformation() {
      try {
        const patient = await api.patientInformation();
        if (!active) return;
        setProfile(patient);
        setForm({
          age: patient.age,
          gender: patient.gender,
          medical_history: patient.medical_history,
          known_allergies: patient.known_allergies,
        });

        try {
          const result = await api.clinicalNotes(patient.patient_id);
          if (active) setNotes(result.notes);
        } catch (cause) {
          if (active) {
            setNotesError(
              cause instanceof Error ? cause.message : "Unable to load clinical notes.",
            );
          }
        }
      } catch (cause) {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to load patient information.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }

    void loadPatientInformation();
    return () => {
      active = false;
    };
  }, []);

  async function savePatientInformation(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setSuccess("");

    try {
      const saved = await api.updatePatientInformation(form);
      setProfile(saved);
      setForm({
        age: saved.age,
        gender: saved.gender,
        medical_history: saved.medical_history,
        known_allergies: saved.known_allergies,
      });
      setSuccess("Patient information saved.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to save patient information.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="card-surface mt-6 p-6">
      <div>
        <p className="text-sm font-semibold uppercase tracking-wide text-primary">
          Patient information
        </p>
        <h2 className="mt-1 font-display text-2xl font-semibold text-navy">Your health profile</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Keep your health details up to date for your care team.
        </p>
      </div>

      {loading ? (
        <p className="mt-6 text-sm text-muted-foreground" role="status">
          Loading your patient information...
        </p>
      ) : error && !profile ? (
        <p className="mt-6 text-sm text-destructive" role="alert">
          {error}
        </p>
      ) : profile ? (
        <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,1.3fr)_minmax(16rem,0.7fr)]">
          <form onSubmit={savePatientInformation} className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <span className="mb-1.5 block text-sm font-medium text-navy">Patient ID</span>
                <p className="input-field bg-secondary/60" aria-label="Patient ID">
                  {profile.patient_id}
                </p>
              </div>
              <div>
                <span className="mb-1.5 block text-sm font-medium text-navy">Patient name</span>
                <p className="input-field bg-secondary/60">{profile.full_name}</p>
              </div>
              <div className="sm:col-span-2">
                <span className="mb-1.5 block text-sm font-medium text-navy">Email</span>
                <p className="input-field bg-secondary/60">{profile.email}</p>
              </div>
              <div>
                <label htmlFor="patient-age" className="mb-1.5 block text-sm font-medium text-navy">
                  Age
                </label>
                <input
                  id="patient-age"
                  className="input-field"
                  type="number"
                  min={0}
                  max={120}
                  step={1}
                  value={form.age ?? ""}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      age: event.target.value === "" ? null : Number(event.target.value),
                    })
                  }
                />
              </div>
              <div>
                <label
                  htmlFor="patient-gender"
                  className="mb-1.5 block text-sm font-medium text-navy"
                >
                  Gender
                </label>
                <select
                  id="patient-gender"
                  className="input-field"
                  value={form.gender ?? ""}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      gender:
                        genders.find((gender) => gender.value === event.target.value)?.value ??
                        null,
                    })
                  }
                >
                  <option value="">Select an option</option>
                  {genders.map((gender) => (
                    <option key={gender.value} value={gender.value}>
                      {gender.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div>
              <label
                htmlFor="medical-history"
                className="mb-1.5 block text-sm font-medium text-navy"
              >
                Relevant medical history
              </label>
              <textarea
                id="medical-history"
                className="input-field min-h-28 resize-y"
                maxLength={5000}
                value={form.medical_history}
                onChange={(event) => setForm({ ...form, medical_history: event.target.value })}
                placeholder="Share relevant diagnoses, treatments, or medical history."
              />
              <p className="mt-1 text-right text-xs text-muted-foreground">
                {form.medical_history.length}/5000
              </p>
            </div>

            <div>
              <label
                htmlFor="known-allergies"
                className="mb-1.5 block text-sm font-medium text-navy"
              >
                Known allergies
              </label>
              <textarea
                id="known-allergies"
                className="input-field min-h-24 resize-y"
                maxLength={3000}
                value={form.known_allergies}
                onChange={(event) => setForm({ ...form, known_allergies: event.target.value })}
                placeholder="List known allergies, or enter “No known allergies”."
              />
              <p className="mt-1 text-right text-xs text-muted-foreground">
                {form.known_allergies.length}/3000
              </p>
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
            <button type="submit" disabled={saving} className="btn-primary px-5 py-2.5">
              {saving ? "Saving..." : "Save patient information"}
            </button>
          </form>

          <aside className="rounded-2xl border border-border bg-secondary/40 p-5">
            <p className="text-sm font-semibold uppercase tracking-wide text-primary">Care team</p>
            <h3 className="mt-1 font-display text-xl font-semibold text-navy">Clinical notes</h3>
            <p className="mt-1 text-sm text-muted-foreground">
              Notes added by an authorized clinician. Patients can view notes but cannot create or
              edit them.
            </p>
            {notesError ? (
              <p role="alert" className="mt-4 text-sm text-destructive">
                {notesError}
              </p>
            ) : notes.length === 0 ? (
              <p className="mt-4 rounded-xl bg-background/70 p-4 text-sm text-muted-foreground">
                No clinical notes have been added.
              </p>
            ) : (
              <ul className="mt-4 space-y-3">
                {notes.map((note) => (
                  <li key={note.id} className="rounded-xl bg-background/80 p-4">
                    <p className="whitespace-pre-wrap text-sm text-foreground">{note.content}</p>
                    <p className="mt-3 text-xs text-muted-foreground">
                      {note.author_name ?? "Care team"} ·{" "}
                      {new Date(note.created_at).toLocaleString()}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </aside>
        </div>
      ) : null}
    </section>
  );
}
