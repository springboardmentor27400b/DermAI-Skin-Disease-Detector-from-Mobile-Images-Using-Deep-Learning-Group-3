import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { PatientAnalysisHistory } from "@/components/PatientAnalysisHistory";
import { PatientClinicalNotes } from "@/components/PatientClinicalNotes";
import { ApiRequestError, api, type PatientPrediction } from "@/lib/api";
import { inspectImage, renderEditedImage, validateImageFile } from "@/lib/image-quality";
import { UploadPage } from "@/routes/upload";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    isBackendConfigured: vi.fn(() => true),
    api: {
      analyze: vi.fn(),
      patientPredictions: vi.fn(),
      predictionImage: vi.fn(),
      clinicalNotes: vi.fn(),
      addClinicalNote: vi.fn(),
    },
  };
});

vi.mock("@/lib/image-quality", () => ({
  MAX_IMAGE_BYTES: 10 * 1024 * 1024,
  MIN_IMAGE_WIDTH: 512,
  MIN_IMAGE_HEIGHT: 512,
  inspectImage: vi.fn(),
  renderEditedImage: vi.fn(),
  validateImageFile: vi.fn(),
}));

vi.mock("@/components/SiteLayout", () => ({
  SiteLayout: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

const history: PatientPrediction[] = [
  {
    id: 21,
    filename: "older-image.jpg",
    prediction: "NEV",
    confidence: 72.4,
    created_at: "2026-11-14T10:00:00Z",
    case_id: 121,
    capture_date: "2026-11-14",
    analysis_status: "completed",
    model_version: "resnet18-v1",
    image_source: "uploaded_image",
    image_available: false,
  },
  {
    id: 22,
    filename: "newer-image.png",
    prediction: "MEL",
    confidence: 88.6,
    created_at: "2026-11-15T10:00:00Z",
    case_id: 122,
    capture_date: "2026-11-15",
    analysis_status: "completed",
    model_version: "resnet18-v2",
    image_source: "mobile_camera",
    image_available: false,
  },
];

const goodQuality = {
  width: 1200,
  height: 900,
  blur: "Sharp" as const,
  brightness: "Good" as const,
  contrast: "Good" as const,
  overall: "Good" as const,
  recommendations: [],
  blurScore: 100,
  indicators: {
    blur: {
      status: "Good" as const,
      explanation: "Laplacian variance is a sharpness proxy.",
    },
    brightness: {
      status: "Good" as const,
      explanation: "Mean grayscale brightness is 128 / 255.",
    },
    contrast: {
      status: "Good" as const,
      explanation: "Grayscale contrast deviation is 50 / 255.",
    },
    resolution: {
      status: "Good" as const,
      explanation: "Image meets the existing minimum resolution.",
    },
    focusQuality: {
      status: "Good" as const,
      explanation: "Focus is estimated from whole-image sharpness.",
    },
    lesionVisibility: {
      status: "Good" as const,
      explanation: "No lesion is detected.",
    },
    backgroundInterference: {
      status: "Good" as const,
      explanation: "This is a coarse heuristic.",
    },
  },
};

describe("patient case management", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(validateImageFile).mockReturnValue(null);
    vi.mocked(inspectImage).mockResolvedValue(goodQuality);
    vi.mocked(renderEditedImage).mockImplementation(
      async (file) => new File(["edited-image"], `${file.name}-edited.jpg`, { type: "image/jpeg" }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("shows analysis records and compares two selected results side by side", async () => {
    vi.mocked(api.patientPredictions).mockResolvedValue({
      predictions: history,
      next_offset: null,
    });

    render(<PatientAnalysisHistory />);

    expect(await screen.findByText("Case #121")).toBeInTheDocument();
    expect(screen.getByText("Case #122")).toBeInTheDocument();
    expect(screen.getByText("72.40%")).toBeInTheDocument();
    expect(screen.getByText("88.60%")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select analysis 21 for comparison" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select analysis 22 for comparison" }));
    fireEvent.click(screen.getByRole("button", { name: "Compare selected analyses" }));

    expect(await screen.findByRole("region", { name: "Analysis comparison" })).toBeInTheDocument();
    expect(screen.getAllByText("resnet18-v1")).toHaveLength(2);
    expect(screen.getAllByText("resnet18-v2")).toHaveLength(2);
    expect(
      screen.getByText(/do not indicate improvement or worsening of a medical condition/i),
    ).toBeInTheDocument();
  });

  it("loads older history pages when available", async () => {
    vi.mocked(api.patientPredictions)
      .mockResolvedValueOnce({ predictions: history, next_offset: 2 })
      .mockResolvedValueOnce({ predictions: [], next_offset: null });

    render(<PatientAnalysisHistory />);
    expect(await screen.findByText("Case #121")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load older analyses" }));
    await waitFor(() => {
      expect(api.patientPredictions).toHaveBeenLastCalledWith({ limit: 25, offset: 2 });
    });
    expect(screen.queryByRole("button", { name: "Load older analyses" })).not.toBeInTheDocument();
  });

  it("shows patient clinical notes without note editing or creation controls", async () => {
    vi.mocked(api.clinicalNotes).mockResolvedValue({
      notes: [
        {
          id: 1,
          patient_id: 42,
          author_id: 9,
          author_name: "Dr. Example",
          content: "Fictional note for UI testing.",
          created_at: "2026-11-15T10:00:00Z",
          updated_at: "2026-11-15T10:00:00Z",
        },
      ],
    });

    render(<PatientClinicalNotes patientId={42} />);

    expect(await screen.findByText("Fictional note for UI testing.")).toBeInTheDocument();
    expect(screen.getByText(/Dr\. Example/)).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(api.addClinicalNote).not.toHaveBeenCalled();
  });

  it("uses mobile camera metadata and submits only after quality review confirmation", async () => {
    vi.mocked(api.analyze).mockResolvedValue({
      status: "success",
      validation_status: "suitable",
      validation_message: "Image passed the image-suitability check.",
      filename: "captured.jpg",
      prediction: "NEV",
      confidence: 72.4,
      segmentation_results: [],
      top_predictions: [
        { class_name: "NEV", confidence: 72.4 },
        { class_name: "MEL", confidence: 18.3 },
        { class_name: "BCC", confidence: 9.3 },
      ],
      case_id: 123,
      image_id: 91,
      capture_date: "2026-11-15",
      body_location: "Left forearm",
      image_source: "mobile_camera",
      lesion_characteristics: {
        itch: "unknown",
        grew: "unknown",
        hurt: "unknown",
        changed: "unknown",
        bleed: "unknown",
        elevation: "unknown",
      },

      analysis_status: "completed",
      model_version: "resnet18-v1",
      message: "Analysis completed.",
      disclaimer: "Not a diagnosis.",
    });
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:captured-image"),
      revokeObjectURL: vi.fn(),
    });

    const { container } = render(<UploadPage />);
    fireEvent.change(screen.getByLabelText("Image source"), {
      target: { value: "mobile_camera" },
    });
    const input = container.querySelector<HTMLInputElement>('input[type="file"]');
    expect(input).not.toBeNull();
    expect(input).toHaveAttribute("capture", "environment");
    expect(input).toHaveAttribute(
      "accept",
      "image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp",
    );

    const image = new File(["fictional-image"], "captured.jpg", { type: "image/jpeg" });
    fireEvent.change(input!, { target: { files: [image] } });
    expect(await screen.findByRole("region", { name: "Image quality assessment" })).toBeVisible();
    expect(screen.getByText("Overall: Good")).toBeInTheDocument();
    expect(screen.getByText("Lesion visibility")).toBeInTheDocument();
    expect(screen.getByText("Unavailable; no lesion detector is used")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Image capture date"), {
      target: { value: "2026-11-15" },
    });
    fireEvent.change(screen.getByLabelText("Body location"), {
      target: { value: "Left forearm" },
    });
    fireEvent.click(
      screen.getByRole("checkbox", {
        name: /I have reviewed the image and quality notes/i,
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Confirm and analyze image" }));

    await waitFor(() => {
      expect(api.analyze).toHaveBeenCalledWith(image, {
        capture_date: "2026-11-15",
        body_location: "Left forearm",
        image_source: "mobile_camera",
      lesion_characteristics: {
        itch: "unknown",
        grew: "unknown",
        hurt: "unknown",
        changed: "unknown",
        bleed: "unknown",
        elevation: "unknown",
      },

        itch: "unknown",
        grew: "unknown",
        hurt: "unknown",
        changed: "unknown",
        bleed: "unknown",
        elevation: "unknown",
      });
    });
    expect(await screen.findByText("Case ID")).toBeInTheDocument();
  });

  it("shows separate unrelated, uncertain, and unavailable relevance responses", async () => {
    vi.mocked(api.analyze)
      .mockRejectedValueOnce(new ApiRequestError("Choose a close-up skin image.", "unrelated"))
      .mockRejectedValueOnce(
        new ApiRequestError("Suitability is uncertain; try another image.", "uncertain"),
      )
      .mockRejectedValueOnce(
        new ApiRequestError("Image suitability validation is unavailable.", "unavailable"),
      );
    const { container } = render(<UploadPage />);
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    fireEvent.change(input, {
      target: { files: [new File(["portrait"], "ordinary-portrait.jpg", { type: "image/jpeg" })] },
    });
    await screen.findByRole("region", { name: "Image quality assessment" });
    fireEvent.change(screen.getByLabelText("Body location"), {
      target: { value: "Face" },
    });
    fireEvent.click(screen.getByRole("checkbox", { name: /I have reviewed the image/i }));

    const submitButton = screen.getByRole("button", { name: "Confirm and analyze image" });
    fireEvent.click(submitButton);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-validation-status", "unrelated");
    expect(alert).toHaveTextContent(/Choose a close-up skin image/);

    await waitFor(() => expect(submitButton).toBeEnabled());
    fireEvent.click(submitButton);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveAttribute("data-validation-status", "uncertain"),
    );

    await waitFor(() => expect(submitButton).toBeEnabled());
    fireEvent.click(submitButton);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveAttribute("data-validation-status", "unavailable"),
    );
    expect(api.analyze).toHaveBeenCalledTimes(3);
  });

  it("shows a clear error for unsupported formats and rejects oversized images", async () => {
    vi.mocked(validateImageFile)
      .mockReturnValueOnce("Unsupported image format. Choose a JPG, JPEG, PNG, or WebP file.")
      .mockReturnValueOnce("Image must not exceed 10 MB.");

    const { container } = render(<UploadPage />);
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    fireEvent.change(input, {
      target: { files: [new File(["bad"], "skin.gif", { type: "image/gif" })] },
    });
    expect(await screen.findByRole("alert")).toHaveTextContent(/Unsupported image format/);

    fireEvent.change(input, {
      target: { files: [new File(["large"], "large.jpg", { type: "image/jpeg" })] },
    });
    expect(await screen.findByRole("alert")).toHaveTextContent(/must not exceed 10 MB/);
    expect(api.analyze).not.toHaveBeenCalled();
  });

  it("supports cropping and clockwise or anticlockwise rotation before analysis", async () => {
    const { container } = render(<UploadPage />);
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const image = new File(["fictional-image"], "capture.png", { type: "image/png" });
    fireEvent.change(input, { target: { files: [image] } });

    fireEvent.click(await screen.findByRole("button", { name: "Crop image" }));
    fireEvent.change(screen.getByLabelText("Horizontal crop margin"), {
      target: { value: "10" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Cancel crop" }));
    expect(renderEditedImage).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Crop image" }));
    fireEvent.change(screen.getByLabelText("Horizontal crop margin"), {
      target: { value: "10" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Apply crop" }));
    await waitFor(() => {
      expect(renderEditedImage).toHaveBeenCalledWith(
        image,
        { x: 0.1, y: 0, width: 0.8, height: 1 },
        0,
      );
    });

    const editedFile = await vi.mocked(renderEditedImage).mock.results[0]!.value;
    await waitFor(() => expect(inspectImage).toHaveBeenCalledWith(editedFile));
    fireEvent.click(screen.getByRole("button", { name: "Rotate clockwise" }));
    await waitFor(() => {
      expect(renderEditedImage).toHaveBeenLastCalledWith(
        editedFile,
        { x: 0, y: 0, width: 1, height: 1 },
        90,
      );
    });
    const clockwiseFile = await vi.mocked(renderEditedImage).mock.results[1]!.value;
    await waitFor(() => expect(inspectImage).toHaveBeenCalledWith(clockwiseFile));
    fireEvent.click(screen.getByRole("button", { name: "Rotate anticlockwise" }));
    await waitFor(() => {
      expect(renderEditedImage).toHaveBeenLastCalledWith(
        clockwiseFile,
        { x: 0, y: 0, width: 1, height: 1 },
        270,
      );
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove image" }));
    expect(
      screen.queryByRole("region", { name: "Image quality assessment" }),
    ).not.toBeInTheDocument();
  });

  it("allows gallery selections to replace and remove the current preview", async () => {
    const { container } = render(<UploadPage />);
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    fireEvent.change(input, {
      target: { files: [new File(["first"], "first.jpg", { type: "image/jpeg" })] },
    });
    expect(await screen.findByText(/first\.jpg/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Replace image" }));
    fireEvent.change(input, {
      target: { files: [new File(["second"], "second.png", { type: "image/png" })] },
    });
    expect(await screen.findByText(/second\.png/)).toBeInTheDocument();
    expect(screen.queryByText(/first\.jpg/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Remove image" }));
    expect(screen.queryByText(/second\.png/)).not.toBeInTheDocument();
    expect(
      screen.queryByRole("region", { name: "Image quality assessment" }),
    ).not.toBeInTheDocument();
  });

  it("explains how to proceed when direct camera access is unsupported", async () => {
    const { container } = render(<UploadPage />);
    fireEvent.click(screen.getByRole("button", { name: "Use camera" }));

    expect(await screen.findByRole("status")).toHaveTextContent(
      /Camera capture is not supported here/,
    );
    expect(container.querySelector('input[type="file"]')).toHaveAttribute(
      "accept",
      "image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp",
    );
  });

  it("requests the rear-facing camera and captures a reusable image", async () => {
    const stopTrack = vi.fn();
    const getUserMedia = vi.fn().mockResolvedValue({
      getTracks: () => [{ stop: stopTrack }],
    });
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
    Object.defineProperties(HTMLVideoElement.prototype, {
      videoWidth: { configurable: true, get: () => 1280 },
      videoHeight: { configurable: true, get: () => 960 },
    });
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      drawImage: vi.fn(),
    } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (callback) {
      callback(new Blob(["camera-image"], { type: "image/jpeg" }));
    });

    render(<UploadPage />);
    fireEvent.click(screen.getByRole("button", { name: "Use camera" }));
    expect(await screen.findByLabelText("Camera preview")).toBeInTheDocument();
    expect(getUserMedia).toHaveBeenCalledWith({
      audio: false,
      video: { facingMode: { ideal: "environment" } },
    });
    fireEvent.click(screen.getByRole("button", { name: "Capture image" }));

    expect(await screen.findByRole("region", { name: "Image quality assessment" })).toBeVisible();
    expect(screen.getByLabelText("Image source")).toHaveValue("mobile_camera");
    expect(screen.getByRole("button", { name: "Retake photo" })).toBeInTheDocument();
    expect(stopTrack).toHaveBeenCalled();
  });

  it("prevents analysis of below-minimum resolution and shows quality warnings", async () => {
    vi.mocked(inspectImage).mockResolvedValue({
      ...goodQuality,
      width: 320,
      height: 300,
      blur: "May be blurry",
      brightness: "Too dark",
      overall: "Poor",
      recommendations: [
        "Image appears blurry. Please capture a sharper image.",
        "Image is too dark. Please use better lighting.",
      ],
    });
    const { container } = render(<UploadPage />);
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    fireEvent.change(input, {
      target: { files: [new File(["small"], "small.webp", { type: "image/webp" })] },
    });

    expect(await screen.findByText("Overall: Poor")).toBeInTheDocument();
    expect(screen.getByText(/below 512 × 512/)).toBeInTheDocument();
    expect(screen.getByText(/Image is too dark/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Confirm and analyze image" })).toBeDisabled();
    expect(api.analyze).not.toHaveBeenCalled();
  });
});

