import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MLEngineerDashboard } from "@/components/MLEngineerDashboard";
import { ResearcherDashboard } from "@/components/ResearcherDashboard";
import { api } from "@/lib/api";

vi.mock("@/lib/api", () => ({
  api: {
    me: vi.fn(),
    researcherOverview: vi.fn(),
    researcherHistory: vi.fn(),
    researcherExport: vi.fn(),
    mlEngineerOverview: vi.fn(),
    classificationModels: vi.fn(),
    classificationJobs: vi.fn(),
    classificationExperiments: vi.fn(),
    classificationComparison: vi.fn(),
    classificationCandidate: vi.fn(),
  },
}));

vi.mock("@/components/DashboardSidebar", () => ({
  DashboardSidebar: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

const researcherUser = {
  id: 8,
  name: "Research User",
  email: "researcher@example.test",
  role: "researcher" as const,
  is_active: true,
};

const researcherOverview = {
  total_completed_analyses: 3,
  category_distribution: [
    { category: "MEL", count: 2 },
    { category: "NEV", count: 1 },
  ],
  daily_activity: [{ date: "2026-11-16", count: 3 }],
  dataset: {
    name: "PAD-UFES-20",
    metadata_file_available: true,
    image_directory_available: false,
    training_script_available: true,
  },
  available_research_data: ["De-identified analysis history"],
};

describe("role dashboards", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("renders researcher aggregates, history filters, and CSV export", async () => {
    vi.mocked(api.me).mockResolvedValue(researcherUser);
    vi.mocked(api.researcherOverview).mockResolvedValue(researcherOverview);
    vi.mocked(api.researcherHistory).mockResolvedValue({
      history: [
        {
          category: "MEL",
          confidence: 83.2,
          created_at: "2026-11-16T10:00:00Z",
          model_version: "resnet18-v1",
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
      next_offset: null,
    });
    vi.mocked(api.researcherExport).mockResolvedValue(new Blob(["category\nMEL"]));
    const anchorClick = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:research-report"),
      revokeObjectURL: vi.fn(),
    });

    render(<ResearcherDashboard />);

    expect(await screen.findByRole("heading", { name: "Account profile" })).toBeInTheDocument();
    expect(screen.getByText("Research User")).toBeInTheDocument();
    expect(screen.getByText("researcher@example.test")).toBeInTheDocument();
    expect(screen.getByText("8")).toBeInTheDocument();
    expect(screen.getByText("Researcher")).toBeInTheDocument();
    expect(screen.getByText("Active")).toBeInTheDocument();
    const analysesLabel = await screen.findByText("Completed patient analyses");
    expect(analysesLabel.parentElement).toHaveTextContent("3");
    expect(screen.getByText("PAD-UFES-20")).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: "Prediction category distribution" }),
    ).toBeInTheDocument();
    expect(await screen.findByText("resnet18-v1")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("combobox", { name: "Filter by category" }), {
      target: { value: "MEL" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Apply filters" }));
    await waitFor(() => {
      expect(api.researcherHistory).toHaveBeenLastCalledWith({
        category: "MEL",
        search: "",
        date_from: "",
        date_to: "",
        limit: 50,
        offset: 0,
      });
    });

    fireEvent.click(screen.getByRole("button", { name: "Export CSV" }));
    await waitFor(() => {
      expect(api.researcherExport).toHaveBeenCalledWith({
        category: "MEL",
        search: "",
        date_from: "",
        date_to: "",
      });
    });
    expect(URL.createObjectURL).toHaveBeenCalled();
    expect(anchorClick).toHaveBeenCalled();
  });

  it("reports loading model status and unavailable metrics without inventing scores", async () => {
    vi.mocked(api.me).mockResolvedValue({
      ...researcherUser,
      id: 21,
      name: "ML Engineer User",
      email: "ml-engineer@example.test",
      role: "ml_engineer",
    });
    vi.mocked(api.classificationModels).mockResolvedValue({
      models: {
        resnet50: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        densenet121: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        efficientnet_b0: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        mobilenet_v3_large: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        convnext_tiny: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        vit_b_16: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
        swin_t: { latest_experiment: null, checkpoint_available: false, available_checkpoints: 0 },
      },
      supported_models: [
        "resnet50",
        "densenet121",
        "efficientnet_b0",
        "mobilenet_v3_large",
        "convnext_tiny",
        "vit_b_16",
        "swin_t",
      ],
      training_active: false,
    });
    vi.mocked(api.classificationJobs).mockResolvedValue({ jobs: [], training_active: false });
    vi.mocked(api.classificationExperiments).mockResolvedValue({ experiments: [] });
    vi.mocked(api.classificationComparison).mockResolvedValue({ comparison: [] });
    vi.mocked(api.classificationCandidate).mockResolvedValue({ candidate: null });

    vi.mocked(api.mlEngineerOverview).mockResolvedValue({
      model: {
        name: "DermAI ResNet18",
        architecture: "ResNet18",
        loaded: false,
        service_health: "unavailable",
        input_image_size: 224,
        version: null,
        categories: [],
        checkpoint_available: false,
      },
      training: {
        training_script_available: true,
        metrics_available: false,
        message: "Metrics not stored.",
      },
      prediction_statistics: {
        total_patient_predictions: 0,
        category_distribution: [],
      },
      recent_predictions: [],
    });

    render(<MLEngineerDashboard />);

    expect(await screen.findByRole("heading", { name: "Account profile" })).toBeInTheDocument();
    expect(screen.getByText("ML Engineer User")).toBeInTheDocument();
    expect(screen.getByText("ml-engineer@example.test")).toBeInTheDocument();
    expect(screen.getByText("21")).toBeInTheDocument();
    expect(screen.getByText("ML Engineer")).toBeInTheDocument();
    expect(screen.getByText("Active")).toBeInTheDocument();
    expect(await screen.findByText("unavailable")).toBeInTheDocument();
    expect(screen.getByText("224 × 224")).toBeInTheDocument();
    expect(screen.getByText("Metrics not stored.")).toBeInTheDocument();
    expect(
      screen.getByText("Category labels are unavailable until a valid model checkpoint is loaded."),
    ).toBeInTheDocument();
    expect(screen.getByText("Saved evaluation metrics").nextElementSibling).toHaveTextContent(
      "not available",
    );
    expect(screen.queryByText(/\b\d+(\.\d+)?%/)).not.toBeInTheDocument();
  });

  it("does not render researcher analytics for a patient account", async () => {
    vi.mocked(api.me).mockResolvedValue({
      ...researcherUser,
      role: "patient",
    });

    render(<ResearcherDashboard />);

    expect(
      await screen.findByText("Your account does not have access to researcher analytics."),
    ).toBeInTheDocument();
    expect(api.researcherOverview).not.toHaveBeenCalled();
  });
});

