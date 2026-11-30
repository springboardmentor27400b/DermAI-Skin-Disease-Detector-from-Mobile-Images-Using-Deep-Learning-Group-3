import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import { PatientDetailsPage } from "@/routes/patient-details";
import { api } from "@/lib/api";
import { PatientDetailsReport } from "@/lib/api";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    api: {
      patientDetails: vi.fn(),
      patientDetailsPdf: vi.fn(),
    },
  };
});

vi.mock("@/components/DashboardSidebar", () => ({
  DashboardSidebar: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

vi.mock("@/components/SiteLayout", () => ({
  SiteLayout: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

vi.mock("@/components/ProtectedDashboard", () => ({
  ProtectedDashboard: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

const report: PatientDetailsReport = {
  patient: {
    patient_id: 42,
    full_name: "Fictional Patient",
    email: "patient@example.test",
    age: 35,
    gender: "female",
    contact_information: "Not provided",
    medical_history: "Fictional medical history",
    known_allergies: "No known allergies",
    profile_updated_at: "2026-11-20T10:00:00Z",
  },
  analysis_history: [
    {
      case_id: 100,
      prediction_id: 91,
      analysis_date: "2026-11-20T10:30:00Z",
      analysis_status: "completed",
      model_version: "resnet18-v1",
      prediction: "MEL",
      confidence: 88.25,
      body_location: "Back",
      image_source: "mobile_camera",
      clinician_risk_assessment: {
        risk_category: "moderate_risk",
        reason: "Fictional clinician reason",
        clinician_name: "Fictional Clinician",
        assessment_date: "2026-11-20T11:00:00Z",
      },
    },
  ],
  prescriptions: [],
  clinical_notes: [
    {
      id: 7,
      content: "Read-only fictional note",
      author_name: "Fictional Clinician",
      created_at: "2026-11-20T09:00:00Z",
    },
  ],
};

describe("My Patient Details", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.patientDetails).mockResolvedValue(report);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders personal, medical, analysis, risk, and read-only clinical information", async () => {
    render(<PatientDetailsPage />);

    expect(await screen.findByText("Fictional Patient")).toBeInTheDocument();
    expect(screen.getByText("patient@example.test")).toBeInTheDocument();
    expect(screen.getByText("Fictional medical history")).toBeInTheDocument();
    expect(screen.getByText("MEL")).toBeInTheDocument();
    expect(screen.getByText("88.25%")).toBeInTheDocument();
    expect(screen.getByText("moderate_risk")).toBeInTheDocument();
    expect(screen.getByText("Read-only fictional note")).toBeInTheDocument();
  });

  it("handles empty analysis and clinical records", async () => {
    vi.mocked(api.patientDetails).mockResolvedValue({
      ...report,
      patient: {
        ...report.patient,
        age: null,
        gender: "Not provided",
        contact_information: "Not provided",
      },
      analysis_history: [],
      clinical_notes: [],
    });

    render(<PatientDetailsPage />);

    expect(await screen.findByText("No analysis records available.")).toBeInTheDocument();
    expect(screen.getByText("No clinical notes are available.")).toBeInTheDocument();
  });

  it("downloads the PDF returned by the backend", async () => {
    vi.mocked(api.patientDetailsPdf).mockResolvedValue(
      new Blob(["%PDF-1.4 fictional"], { type: "application/pdf" }),
    );
    const createObjectURL = vi.fn(() => "blob:patient-pdf");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL,
      revokeObjectURL,
    });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    render(<PatientDetailsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Download PDF" }));

    await waitFor(() => {
      expect(api.patientDetailsPdf).toHaveBeenCalledTimes(1);
      expect(createObjectURL).toHaveBeenCalledWith(expect.any(Blob));
      expect(click).toHaveBeenCalled();
      expect(revokeObjectURL).toHaveBeenCalledWith("blob:patient-pdf");
    });
  });

  it("shows a PDF download error", async () => {
    vi.mocked(api.patientDetailsPdf).mockRejectedValue(new Error("PDF download failed"));
    render(<PatientDetailsPage />);

    fireEvent.click(await screen.findByRole("button", { name: "Download PDF" }));

    expect(await screen.findByText("PDF download failed")).toBeInTheDocument();
  });
});
