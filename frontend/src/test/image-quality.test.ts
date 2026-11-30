import { afterEach, describe, expect, it, vi } from "vitest";

import {
  inspectImage,
  MAX_IMAGE_BYTES,
  MIN_IMAGE_HEIGHT,
  MIN_IMAGE_WIDTH,
  renderEditedImage,
  validateImageFile,
} from "@/lib/image-quality";

function createFile(name: string, type: string, size = 10) {
  return new File([new Uint8Array(size)], name, { type });
}

describe("image acquisition validation and quality metrics", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    ["lesion.jpg", "image/jpeg"],
    ["lesion.jpeg", "image/jpeg"],
    ["lesion.png", "image/png"],
    ["lesion.webp", "image/webp"],
  ])("accepts supported format %s", (name, type) => {
    expect(validateImageFile(createFile(name, type))).toBeNull();
  });

  it("rejects unsupported, empty, and oversized files", () => {
    expect(validateImageFile(createFile("lesion.gif", "image/gif"))).toMatch(
      /Unsupported image format/,
    );
    expect(validateImageFile(createFile("empty.jpg", "image/jpeg", 0))).toMatch(/empty/);
    expect(validateImageFile(createFile("large.jpg", "image/jpeg", MAX_IMAGE_BYTES + 1))).toMatch(
      /10 MB/,
    );
  });

  it("reports measured sharpness, brightness, contrast, and original resolution", async () => {
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:test-image"),
      revokeObjectURL: vi.fn(),
    });
    let imageWidth = 1024;
    let imageHeight = 768;
    vi.stubGlobal(
      "Image",
      class {
        get naturalWidth() {
          return imageWidth;
        }
        get naturalHeight() {
          return imageHeight;
        }
        onload: (() => void) | null = null;
        onerror: (() => void) | null = null;

        set src(_url: string) {
          this.onload?.();
        }
      },
    );
    let sampleMode:
      | "sharp"
      | "dark"
      | "bright"
      | "flat"
      | "blurry"
      | "lowContrast"
      | "lesion"
      | "background" = "sharp";
    const context = {
      drawImage: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => {
        const data = new Uint8ClampedArray(width * height * 4);
        for (let y = 0; y < height; y += 1) {
          for (let x = 0; x < width; x += 1) {
            const value =
              sampleMode === "dark"
                ? 20
                : sampleMode === "bright"
                  ? 240
                  : sampleMode === "flat"
                    ? 128
                    : sampleMode === "blurry"
                      ? 100 + (x / width) * 60
                      : sampleMode === "lowContrast"
                        ? (x + y) % 2 === 0
                          ? 124
                          : 132
                        : sampleMode === "lesion"
                          ? (x - width / 2) ** 2 + (y - height / 2) ** 2 <
                            (Math.min(width, height) * 0.15) ** 2
                            ? 85
                            : 128
                          : sampleMode === "background"
                            ? y < height * 0.3
                              ? x % 2 === 0
                                ? 60
                                : 190
                              : 128
                            : (((Math.floor(x / 64) + Math.floor(y / 64)) % 2 === 0
                                ? 95
                                : 165) +
                                ((x + y) % 2 === 0 ? -25 : 25));
            const pixel = (y * width + x) * 4;
            data[pixel] = value;
            data[pixel + 1] = value;
            data[pixel + 2] = value;
            data[pixel + 3] = 255;
          }
        }
        return { data } as ImageData;
      }),
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      context as unknown as CanvasRenderingContext2D,
    );

    const report = await inspectImage(createFile("sharp.webp", "image/webp"));

    expect(report).toMatchObject({
      width: 1024,
      height: 768,
      blur: "Sharp",
      brightness: "Good",
      contrast: "Good",
      overall: "Good",
      recommendations: [],
    });
    expect(report.blurScore).toBeGreaterThan(70);
    expect(report.indicators.blur.status).toBe("Good");
    expect(report.indicators.focusQuality.status).toBe("Good");
    expect(report.indicators.lesionVisibility.status).toBe("Unavailable");
    expect(report.indicators.backgroundInterference.status).toBe("Good");
    expect(MIN_IMAGE_WIDTH).toBe(512);
    expect(MIN_IMAGE_HEIGHT).toBe(512);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:test-image");

    sampleMode = "dark";
    const darkReport = await inspectImage(createFile("dark.jpg", "image/jpeg"));
    expect(darkReport.brightness).toBe("Too dark");
    expect(darkReport.recommendations).toContain("Image is too dark. Please use better lighting.");

    sampleMode = "bright";
    const brightReport = await inspectImage(createFile("bright.png", "image/png"));
    expect(brightReport.brightness).toBe("Overexposed");
    expect(brightReport.recommendations).toContain(
      "Image is overexposed. Reduce glare and use softer lighting.",
    );

    sampleMode = "flat";
    const flatReport = await inspectImage(createFile("flat.jpg", "image/jpeg"));
    expect(flatReport.blur).toBe("May be blurry");
    expect(flatReport.contrast).toBe("Low");
    expect(flatReport.indicators.blur.status).toBe("Poor");
    expect(flatReport.indicators.contrast.status).toBe("Poor");
    expect(flatReport.recommendations).toContain(
      "Image appears blurry. Please capture a sharper image.",
    );
    expect(flatReport.recommendations).toContain(
      "Contrast is low. Try a clear, evenly lit close-up.",
    );

    sampleMode = "blurry";
    const blurryReport = await inspectImage(createFile("blurry.jpg", "image/jpeg"));
    expect(blurryReport.blurScore).toBeLessThan(20);
    expect(blurryReport.indicators.focusQuality.status).toBe("Poor");

    sampleMode = "lowContrast";
    const lowContrastReport = await inspectImage(createFile("low-contrast.jpg", "image/jpeg"));
    expect(lowContrastReport.contrast).toBe("Low");
    expect(lowContrastReport.indicators.contrast.status).toBe("Poor");

    sampleMode = "lesion";
    const lesionReport = await inspectImage(createFile("possible-lesion.jpg", "image/jpeg"));
    expect(lesionReport.indicators.lesionVisibility.status).toBe("Unavailable");
    expect(lesionReport.indicators.lesionVisibility.explanation).toMatch(/no lesion detector is available/i);

    sampleMode = "background";
    const backgroundReport = await inspectImage(createFile("background-texture.jpg", "image/jpeg"));
    expect(backgroundReport.indicators.backgroundInterference.status).toBe("Poor");
    expect(backgroundReport.indicators.backgroundInterference.explanation).toMatch(/review the image/i);

    imageWidth = 320;
    imageHeight = 300;
    sampleMode = "sharp";
    const lowResolutionReport = await inspectImage(createFile("low-resolution.jpg", "image/jpeg"));
    expect(lowResolutionReport.indicators.resolution.status).toBe("Poor");
    expect(lowResolutionReport.recommendations).toContain(
      "Image resolution is below the minimum 512 × 512 pixels.",
    );
  });

  it("rejects an unreadable image during completeness assessment", async () => {
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:broken-image"),
      revokeObjectURL: vi.fn(),
    });
    vi.stubGlobal(
      "Image",
      class {
        onload: (() => void) | null = null;
        onerror: (() => void) | null = null;

        set src(_url: string) {
          this.onerror?.();
        }
      },
    );

    await expect(inspectImage(createFile("broken.jpg", "image/jpeg"))).rejects.toThrow(
      "corrupted or could not be read",
    );
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:broken-image");
  });

  it("rejects an image that loads without usable dimensions", async () => {
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:empty-image"),
      revokeObjectURL: vi.fn(),
    });
    vi.stubGlobal(
      "Image",
      class {
        naturalWidth = 0;
        naturalHeight = 0;
        onload: (() => void) | null = null;
        onerror: (() => void) | null = null;

        set src(_url: string) {
          this.onload?.();
        }
      },
    );

    await expect(inspectImage(createFile("empty.jpg", "image/jpeg"))).rejects.toThrow(
      "empty or could not be decoded",
    );
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:empty-image");
  });

  it("renders a cropped and rotated image with corrected output dimensions", async () => {
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:source-image"),
      revokeObjectURL: vi.fn(),
    });
    vi.stubGlobal(
      "Image",
      class {
        naturalWidth = 1200;
        naturalHeight = 800;
        onload: (() => void) | null = null;
        onerror: (() => void) | null = null;

        set src(_url: string) {
          this.onload?.();
        }
      },
    );
    const canvasContext = {
      fillRect: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      drawImage: vi.fn(),
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      canvasContext as unknown as CanvasRenderingContext2D,
    );
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (callback) {
      callback(new Blob(["edited"], { type: "image/jpeg" }));
    });
    const createElement = vi.spyOn(document, "createElement");

    const edited = await renderEditedImage(
      createFile("source.png", "image/png"),
      { x: 0.1, y: 0.1, width: 0.8, height: 0.8 },
      90,
    );

    expect(edited.name).toBe("source-edited.jpg");
    expect(edited.type).toBe("image/jpeg");
    expect(canvasContext.drawImage).toHaveBeenCalledWith(
      expect.anything(),
      120,
      80,
      960,
      640,
      -480,
      -320,
      960,
      640,
    );
    const canvas = createElement.mock.results[0]!.value as HTMLCanvasElement;
    expect(canvas.width).toBe(640);
    expect(canvas.height).toBe(960);
  });
});
