export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
export const MIN_IMAGE_WIDTH = 512;
export const MIN_IMAGE_HEIGHT = 512;

export type QualityStatus = "Good" | "Warning" | "Poor" | "Unavailable";

export type QualityIndicator = {
  status: QualityStatus;
  explanation: string;
};

const MIMES_BY_EXTENSION: Record<string, string[]> = {
  jpg: ["image/jpeg", "image/jpg"],
  jpeg: ["image/jpeg", "image/jpg"],
  png: ["image/png"],
  webp: ["image/webp"],
};

export type ImageQualityReport = {
  width: number;
  height: number;
  blur: "Sharp" | "May be blurry";
  brightness: "Good" | "Too dark" | "Overexposed";
  contrast: "Good" | "Low";
  overall: "Good" | "Acceptable" | "Poor";
  recommendations: string[];
  blurScore: number;
  indicators: {
    blur: QualityIndicator;
    brightness: QualityIndicator;
    contrast: QualityIndicator;
    resolution: QualityIndicator;
    focusQuality: QualityIndicator;
    lesionVisibility: QualityIndicator;
    backgroundInterference: QualityIndicator;
  };
};

export type CropRect = { x: number; y: number; width: number; height: number };

export function validateImageFile(file: File): string | null {
  const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
  const expectedMimes = MIMES_BY_EXTENSION[extension];
  if (!expectedMimes || (file.type && !expectedMimes.includes(file.type))) {
    return "Unsupported image format. Choose a JPG, JPEG, PNG, or WebP file.";
  }
  if (file.size === 0) return "The selected image is empty.";
  if (file.size > MAX_IMAGE_BYTES) return "Image must not exceed 10 MB.";
  return null;
}

function decodeImage(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      if (!image.naturalWidth || !image.naturalHeight) {
        reject(new Error("This image is empty or could not be decoded."));
        return;
      }
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("This image is corrupted or could not be read."));
    };
    image.src = url;
  });
}

export async function inspectImage(file: File): Promise<ImageQualityReport> {
  const image = await decodeImage(file);
  const scale = Math.min(1, 512 / Math.max(image.naturalWidth, image.naturalHeight));
  const width = Math.max(1, Math.round(image.naturalWidth * scale));
  const height = Math.max(1, Math.round(image.naturalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Image quality checks are unavailable in this browser.");
  context.drawImage(image, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  const gray = new Float32Array(width * height);
  let totalBrightness = 0;
  let clippedPixelCount = 0;
  for (let index = 0; index < gray.length; index += 1) {
    const pixel = index * 4;
    const value = 0.299 * data[pixel]! + 0.587 * data[pixel + 1]! + 0.114 * data[pixel + 2]!;
    gray[index] = value;
    totalBrightness += value;
    if (value <= 5 || value >= 250) clippedPixelCount += 1;
  }

  const brightnessMean = totalBrightness / gray.length;
  const clippedPixelFraction = clippedPixelCount / gray.length;
  let variance = 0;
  for (let index = 0; index < gray.length; index += 1) {
    const difference = gray[index]! - brightnessMean;
    variance += difference * difference;
  }
  const contrastDeviation = Math.sqrt(variance / gray.length);

  let laplacianSum = 0;
  let laplacianSquaredSum = 0;
  let sampleCount = 0;
  let centralEdgeCount = 0;
  let centralEdgeSamples = 0;
  let peripheralEdgeCount = 0;
  let peripheralEdgeSamples = 0;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const index = y * width + x;
      const laplacian =
        gray[index - width]! +
        gray[index - 1]! +
        gray[index + 1]! +
        gray[index + width]! -
        4 * gray[index]!;
      laplacianSum += laplacian;
      laplacianSquaredSum += laplacian * laplacian;
      sampleCount += 1;

      const gradient =
        (Math.abs(gray[index + 1]! - gray[index]!) +
          Math.abs(gray[index + width]! - gray[index]!)) /
        2;
      const isEdge = gradient >= 35;
      const isCentral =
        x >= width * 0.3 && x < width * 0.7 && y >= height * 0.3 && y < height * 0.7;
      if (isCentral) {
        centralEdgeSamples += 1;
        if (isEdge) centralEdgeCount += 1;
      } else {
        peripheralEdgeSamples += 1;
        if (isEdge) peripheralEdgeCount += 1;
      }
    }
  }
  const laplacianVariance =
    sampleCount === 0 ? 0 : laplacianSquaredSum / sampleCount - (laplacianSum / sampleCount) ** 2;
  const blur = laplacianVariance < 70 ? "May be blurry" : "Sharp";
  const brightness =
    brightnessMean < 45 ? "Too dark" : brightnessMean > 215 ? "Overexposed" : "Good";
  const contrast = contrastDeviation < 25 ? "Low" : "Good";
  const blurStatus: QualityStatus =
    laplacianVariance < 20 ? "Poor" : laplacianVariance < 70 ? "Warning" : "Good";
  const brightnessStatus: QualityStatus =
    brightnessMean < 25 ||
    brightnessMean > 235 ||
    clippedPixelFraction > 0.2
      ? "Poor"
      : brightness !== "Good" || clippedPixelFraction > 0.05
        ? "Warning"
        : "Good";
  const contrastStatus: QualityStatus =
    contrastDeviation < 10 ? "Poor" : contrastDeviation < 25 ? "Warning" : "Good";
  const resolutionValid =
    image.naturalWidth >= MIN_IMAGE_WIDTH && image.naturalHeight >= MIN_IMAGE_HEIGHT;
  const resolutionStatus: QualityStatus = resolutionValid ? "Good" : "Poor";

  const gridSize = 8;
  const tileCounts = new Float64Array(gridSize * gridSize);
  const tileSums = new Float64Array(gridSize * gridSize);
  const tileSquaredSums = new Float64Array(gridSize * gridSize);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      const tileIndex =
        Math.min(gridSize - 1, Math.floor((y * gridSize) / height)) * gridSize +
        Math.min(gridSize - 1, Math.floor((x * gridSize) / width));
      const value = gray[index]!;
      tileCounts[tileIndex] = tileCounts[tileIndex]! + 1;
      tileSums[tileIndex] = tileSums[tileIndex]! + value;
      tileSquaredSums[tileIndex] = tileSquaredSums[tileIndex]! + value * value;
    }
  }

  const tileMeans = new Float64Array(gridSize * gridSize);
  let texturedTileCount = 0;
  for (let index = 0; index < tileCounts.length; index += 1) {
    const count = tileCounts[index]!;
    if (count === 0) continue;
    const mean = tileSums[index]! / count;
    tileMeans[index] = mean;
    const tileVariance = Math.max(0, tileSquaredSums[index]! / count - mean * mean);
    if (tileVariance >= 64) texturedTileCount += 1;
  }

  const tileMean = tileMeans.reduce((sum, value) => sum + value, 0) / tileMeans.length;
  const localContrastDeviation = Math.sqrt(
    tileMeans.reduce((sum, value) => sum + (value - tileMean) ** 2, 0) / tileMeans.length,
  );
  const texturedTileFraction = texturedTileCount / tileCounts.length;
  const hasPotentialLocalDetail =
    localContrastDeviation >= 8 || (texturedTileFraction >= 0.2 && texturedTileFraction < 0.75);
  const lesionVisibilityStatus: QualityStatus = "Unavailable";
  const lesionVisibilityExplanation = hasPotentialLocalDetail
    ? "Image-level detail is present, but no lesion detector is available to assess lesion visibility."
    : "Image-level detail is limited, and no lesion detector is available to assess lesion visibility.";

  const centralEdgeDensity =
    centralEdgeSamples === 0 ? 0 : centralEdgeCount / centralEdgeSamples;
  const peripheralEdgeDensity =
    peripheralEdgeSamples === 0 ? 0 : peripheralEdgeCount / peripheralEdgeSamples;
  const peripheralTextureExcess =
    peripheralEdgeDensity > 0.15 && peripheralEdgeDensity > centralEdgeDensity * 1.25 + 0.05;
  const severePeripheralTextureExcess =
    peripheralEdgeDensity > 0.3 && peripheralEdgeDensity > centralEdgeDensity * 1.5 + 0.1;
  const backgroundInterferenceStatus: QualityStatus =
    clippedPixelFraction > 0.2 || severePeripheralTextureExcess
      ? "Poor"
      : clippedPixelFraction > 0.05 || peripheralTextureExcess
        ? "Warning"
        : "Good";
  const backgroundInterferenceExplanation =
    backgroundInterferenceStatus === "Good"
      ? "No strong glare or peripheral texture signal was measured; this is a coarse heuristic."
      : backgroundInterferenceStatus === "Poor"
        ? "Strong clipped highlights or peripheral texture may distract; review the image manually."
        : "Possible glare or peripheral texture may distract; review the image manually.";

  const recommendations: string[] = [];

  if (blur === "May be blurry")
    recommendations.push("Image appears blurry. Please capture a sharper image.");
  if (brightness === "Too dark")
    recommendations.push("Image is too dark. Please use better lighting.");
  if (brightness === "Overexposed")
    recommendations.push("Image is overexposed. Reduce glare and use softer lighting.");
  if (contrast === "Low")
    recommendations.push("Contrast is low. Try a clear, evenly lit close-up.");
  if (image.naturalWidth < MIN_IMAGE_WIDTH || image.naturalHeight < MIN_IMAGE_HEIGHT) {
    recommendations.push(
      `Image resolution is below the minimum ${MIN_IMAGE_WIDTH} × ${MIN_IMAGE_HEIGHT} pixels.`,
    );
  }
  if (backgroundInterferenceStatus !== "Good") {
    recommendations.push(
      "Possible glare or background texture may interfere; review the image manually.",
    );
  }

  const warningCount = [
    blurStatus,
    brightnessStatus,
    contrastStatus,
    resolutionStatus,
    backgroundInterferenceStatus,
  ].filter((status) => status !== "Good").length;

  return {
    width: image.naturalWidth,
    height: image.naturalHeight,
    blur,
    brightness,
    contrast,
    overall: warningCount === 0 ? "Good" : warningCount === 1 ? "Acceptable" : "Poor",
    recommendations,
    blurScore: Math.round(laplacianVariance * 100) / 100,
    indicators: {
      blur: {
        status: blurStatus,
        explanation: "Laplacian variance is a sharpness proxy; higher scores generally indicate more edges.",
      },
      brightness: {
        status: brightnessStatus,
        explanation: `Mean grayscale brightness is ${brightnessMean.toFixed(1)} / 255.`,
      },
      contrast: {
        status: contrastStatus,
        explanation: `Grayscale contrast deviation is ${contrastDeviation.toFixed(1)} / 255.`,
      },
      resolution: {
        status: resolutionStatus,
        explanation: resolutionValid
          ? "Image meets the existing minimum resolution."
          : `Image is below the existing minimum ${MIN_IMAGE_WIDTH} × ${MIN_IMAGE_HEIGHT} pixels.`,
      },
      focusQuality: {
        status: blurStatus,
        explanation: "Focus is estimated from whole-image sharpness; local focus may differ.",
      },
      lesionVisibility: {
        status: lesionVisibilityStatus,
        explanation: lesionVisibilityExplanation,
      },
      backgroundInterference: {
        status: backgroundInterferenceStatus,
        explanation: backgroundInterferenceExplanation,
      },
    },
  };
}

export async function renderEditedImage(
  file: File,
  crop: CropRect,
  rotation: number,
): Promise<File> {
  const image = await decodeImage(file);
  const sourceX = Math.max(0, Math.round(crop.x * image.naturalWidth));
  const sourceY = Math.max(0, Math.round(crop.y * image.naturalHeight));
  const sourceWidth = Math.min(
    image.naturalWidth - sourceX,
    Math.round(crop.width * image.naturalWidth),
  );
  const sourceHeight = Math.min(
    image.naturalHeight - sourceY,
    Math.round(crop.height * image.naturalHeight),
  );
  if (sourceWidth < MIN_IMAGE_WIDTH || sourceHeight < MIN_IMAGE_HEIGHT) {
    throw new Error(`The crop must be at least ${MIN_IMAGE_WIDTH} × ${MIN_IMAGE_HEIGHT} pixels.`);
  }

  const normalizedRotation = ((rotation % 360) + 360) % 360;
  const swapsDimensions = normalizedRotation === 90 || normalizedRotation === 270;
  const canvas = document.createElement("canvas");
  canvas.width = swapsDimensions ? sourceHeight : sourceWidth;
  canvas.height = swapsDimensions ? sourceWidth : sourceHeight;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Image editing is unavailable in this browser.");
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.translate(canvas.width / 2, canvas.height / 2);
  context.rotate((normalizedRotation * Math.PI) / 180);
  context.drawImage(
    image,
    sourceX,
    sourceY,
    sourceWidth,
    sourceHeight,
    -sourceWidth / 2,
    -sourceHeight / 2,
    sourceWidth,
    sourceHeight,
  );

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, "image/jpeg", 0.95),
  );
  if (!blob) throw new Error("The edited image could not be prepared.");
  const baseName = file.name.replace(/\.[^.]+$/, "") || "skin-image";
  return new File([blob], `${baseName}-edited.jpg`, {
    type: "image/jpeg",
    lastModified: Date.now(),
  });
}
