import { useCallback, useEffect, useState, type FormEvent } from "react";
import {
  api,
  type Prescription,
  type PrescriptionItem,
} from "@/lib/api";

type Props = {
  caseId: number;
  onPrescriptionStatusChange?: (caseId: number, hasActivePrescription: boolean) => void;
};

function createEmptyMedicine(): PrescriptionItem {
  return {
    medicine_name: "",
    dosage: "",
    frequency: "",
    duration: "",
    instructions: "",
  };
}

export function PrescriptionManagement({
  caseId,
  onPrescriptionStatusChange,
}: Props) {
  const [prescriptions, setPrescriptions] = useState<Prescription[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const [prescriptionDate, setPrescriptionDate] = useState(
    new Date().toISOString().slice(0, 10),
  );
  const [items, setItems] = useState<PrescriptionItem[]>([
    createEmptyMedicine(),
  ]);
  const [editingId, setEditingId] = useState<number | null>(null);

  const [cancellingId, setCancellingId] = useState<number | null>(null);
  const [cancellationReason, setCancellationReason] = useState("");

  const loadPrescriptions = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const result = await api.casePrescriptions(caseId);
      setPrescriptions(result.prescriptions);
      onPrescriptionStatusChange?.(
        caseId,
        result.prescriptions.some(
          (prescription) => prescription.status === "active",
        ),
      );
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Unable to load prescriptions.",
      );
    } finally {
      setLoading(false);
    }
  }, [caseId, onPrescriptionStatusChange]);

  useEffect(() => {
    void loadPrescriptions();
  }, [loadPrescriptions]);

  function updateMedicine(
    index: number,
    field: keyof PrescriptionItem,
    value: string,
  ) {
    setItems((current) =>
      current.map((item, itemIndex) =>
        itemIndex === index ? { ...item, [field]: value } : item,
      ),
    );
  }

  function resetForm() {
    setEditingId(null);
    setPrescriptionDate(new Date().toISOString().slice(0, 10));
    setItems([createEmptyMedicine()]);
  }

  function startEditing(prescription: Prescription) {
    if (prescription.status !== "active") return;

    setEditingId(prescription.prescription_id);
    setPrescriptionDate(prescription.prescription_date.slice(0, 10));
    setItems(
      prescription.items.map((item) => ({
        medicine_name: item.medicine_name,
        dosage: item.dosage,
        frequency: item.frequency,
        duration: item.duration,
        instructions: item.instructions ?? "",
      })),
    );
    setError("");
    setMessage("Editing prescription #" + prescription.prescription_id);
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }

  async function handleSave(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setMessage("");

    if (items.length === 0) {
      setError("Add at least one medicine.");
      return;
    }

    if (
      items.some(
        (item) =>
          !item.medicine_name.trim() ||
          !item.dosage.trim() ||
          !item.frequency.trim() ||
          !item.duration.trim(),
      )
    ) {
      setError(
        "Complete the medicine name, dosage, frequency, and duration for every medicine.",
      );
      return;
    }

    setSaving(true);

    try {
      const data = {
        prescription_date: prescriptionDate,
        items: items.map((item) => ({
          medicine_name: item.medicine_name.trim(),
          dosage: item.dosage.trim(),
          frequency: item.frequency.trim(),
          duration: item.duration.trim(),
          instructions: item.instructions.trim(),
        })),
      };

      if (editingId !== null) {
        await api.updatePrescription(editingId, data);
        setMessage("Prescription updated. Previous version preserved.");
      } else {
        await api.createPrescription(caseId, data);
        setMessage("Prescription created successfully.");
      }

      resetForm();
      await loadPrescriptions();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Unable to save prescription.",
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleCancel(prescriptionId: number) {
    if (!cancellationReason.trim()) {
      setError("Enter a cancellation reason.");
      return;
    }

    setSaving(true);
    setError("");
    setMessage("");

    try {
      await api.cancelPrescription(
        prescriptionId,
        cancellationReason.trim(),
      );
      setMessage("Prescription cancelled. The record remains available.");
      setCancellingId(null);
      setCancellationReason("");
      await loadPrescriptions();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Unable to cancel prescription.",
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="mt-5 space-y-5 border-t border-border pt-5">
      <div>
        <h4 className="font-semibold text-navy">Prescription Management</h4>
        <p className="mt-1 text-xs text-muted-foreground">
          Create and manage clinician-entered prescriptions for this patient.
          Prescriptions are not generated by AI.
        </p>
      </div>

      {error && (
        <p role="alert" className="rounded-md bg-red-50 p-3 text-sm text-red-700">
          {error}
        </p>
      )}

      {message && (
        <p role="status" className="rounded-md bg-green-50 p-3 text-sm text-green-700">
          {message}
        </p>
      )}

      <div className="space-y-3">
        <h5 className="font-medium text-navy">Previous prescriptions</h5>

        {loading ? (
          <p className="text-sm text-muted-foreground">
            Loading prescriptions...
          </p>
        ) : prescriptions.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            No prescriptions have been recorded for this case.
          </p>
        ) : (
          prescriptions.map((prescription) => (
            <article
              key={prescription.prescription_id}
              className="rounded-lg border border-border p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h6 className="font-medium text-navy">
                    Prescription #{prescription.prescription_id}
                  </h6>
                  <p className="text-xs text-muted-foreground">
                    Date: {prescription.prescription_date.slice(0, 10)}
                    {" · "}
                    Clinician: {prescription.clinician_name ?? "Clinician"}
                  </p>
                </div>

                <span
                  className={
                    prescription.status === "active"
                      ? "rounded-full bg-green-100 px-3 py-1 text-xs font-medium text-green-800"
                      : "rounded-full bg-red-100 px-3 py-1 text-xs font-medium text-red-800"
                  }
                >
                  {prescription.status === "active" ? "Active" : "Cancelled"}
                </span>
              </div>

              <div className="mt-3 space-y-3">
                {prescription.items.map((medicine, index) => (
                  <div
                    key={medicine.item_id ?? index}
                    className="rounded-md bg-muted/40 p-3 text-sm"
                  >
                    <p className="font-medium">{medicine.medicine_name}</p>
                    <p>Dosage: {medicine.dosage}</p>
                    <p>Frequency: {medicine.frequency}</p>
                    <p>Duration: {medicine.duration}</p>
                    {medicine.instructions && (
                      <p>Instructions: {medicine.instructions}</p>
                    )}
                  </div>
                ))}
              </div>

              {prescription.status === "cancelled" && (
                <div className="mt-3 rounded-md bg-red-50 p-3 text-sm text-red-800">
                  <p className="font-medium">Cancellation reason</p>
                  <p>{prescription.cancellation_reason}</p>
                </div>
              )}

              {prescription.status === "active" && (
                <div className="mt-3 flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => startEditing(prescription)}
                    disabled={saving}
                    className="btn-outline px-3 py-2 text-sm"
                  >
                    Edit prescription
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setCancellingId(prescription.prescription_id);
                      setCancellationReason("");
                      setError("");
                    }}
                    disabled={saving}
                    className="rounded-md border border-red-300 px-3 py-2 text-sm text-red-700"
                  >
                    Cancel prescription
                  </button>
                </div>
              )}

              {cancellingId === prescription.prescription_id && (
                <div className="mt-3 space-y-2">
                  <label className="block text-sm font-medium">
                    Reason for cancellation (required)
                  </label>
                  <textarea
                    value={cancellationReason}
                    onChange={(event) =>
                      setCancellationReason(event.target.value)
                    }
                    maxLength={2000}
                    rows={3}
                    className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                    placeholder="Enter the reason for cancelling this prescription..."
                  />
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        void handleCancel(prescription.prescription_id)
                      }
                      disabled={saving || !cancellationReason.trim()}
                      className="rounded-md bg-red-600 px-3 py-2 text-sm text-white disabled:opacity-50"
                    >
                      {saving ? "Cancelling..." : "Confirm cancellation"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setCancellingId(null);
                        setCancellationReason("");
                      }}
                      disabled={saving}
                      className="btn-outline px-3 py-2 text-sm"
                    >
                      Keep prescription
                    </button>
                  </div>
                </div>
              )}
            </article>
          ))
        )}
      </div>

      <form onSubmit={handleSave} className="space-y-4 rounded-lg border border-border p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h5 className="font-medium text-navy">
            {editingId !== null ? "Edit prescription" : "Create new prescription"}
          </h5>
          {editingId !== null && (
            <button
              type="button"
              onClick={resetForm}
              disabled={saving}
              className="text-sm text-muted-foreground underline"
            >
              Stop editing
            </button>
          )}
        </div>

        <div>
          <label className="mb-1 block text-sm font-medium">
            Prescription date
          </label>
          <input
            type="date"
            required
            value={prescriptionDate}
            onChange={(event) => setPrescriptionDate(event.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </div>

        {items.map((medicine, index) => (
          <div
            key={index}
            className="space-y-3 rounded-md bg-muted/30 p-3"
          >
            <div className="flex items-center justify-between">
              <h6 className="font-medium text-navy">
                Medicine {index + 1}
              </h6>
              {items.length > 1 && (
                <button
                  type="button"
                  onClick={() =>
                    setItems((current) =>
                      current.filter((_, itemIndex) => itemIndex !== index),
                    )
                  }
                  disabled={saving}
                  className="text-sm text-red-600"
                >
                  Remove
                </button>
              )}
            </div>

            <div>
              <label className="mb-1 block text-sm font-medium">
                Medicine name *
              </label>
              <input
                required
                maxLength={300}
                value={medicine.medicine_name}
                onChange={(event) =>
                  updateMedicine(index, "medicine_name", event.target.value)
                }
                className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                placeholder="Enter medicine name"
              />
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-sm font-medium">
                  Dosage *
                </label>
                <input
                  required
                  maxLength={200}
                  value={medicine.dosage}
                  onChange={(event) =>
                    updateMedicine(index, "dosage", event.target.value)
                  }
                  className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                  placeholder="Enter dosage"
                />
              </div>

              <div>
                <label className="mb-1 block text-sm font-medium">
                  Frequency *
                </label>
                <input
                  required
                  maxLength={200}
                  value={medicine.frequency}
                  onChange={(event) =>
                    updateMedicine(index, "frequency", event.target.value)
                  }
                  className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                  placeholder="Enter frequency"
                />
              </div>

              <div>
                <label className="mb-1 block text-sm font-medium">
                  Duration *
                </label>
                <input
                  required
                  maxLength={200}
                  value={medicine.duration}
                  onChange={(event) =>
                    updateMedicine(index, "duration", event.target.value)
                  }
                  className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                  placeholder="Enter duration"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-sm font-medium">
                Instructions
              </label>
              <textarea
                maxLength={2000}
                rows={2}
                value={medicine.instructions}
                onChange={(event) =>
                  updateMedicine(index, "instructions", event.target.value)
                }
                className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                placeholder="Additional medicine instructions..."
              />
            </div>
          </div>
        ))}

        <button
          type="button"
          onClick={() => setItems((current) => [...current, createEmptyMedicine()])}
          disabled={saving || items.length >= 30}
          className="btn-outline px-3 py-2 text-sm"
        >
          + Add another medicine
        </button>

        <div>
          <button
            type="submit"
            disabled={saving}
            className="btn-primary px-4 py-2"
          >
            {saving
              ? "Saving..."
              : editingId !== null
                ? "Save prescription changes"
                : "Create prescription"}
          </button>
        </div>
      </form>
    </section>
  );
}


