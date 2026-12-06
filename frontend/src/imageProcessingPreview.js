const MAX_PREVIEW_SIDE = 512;

export const PROCESSING_CONTROL_FIELDS = [
  "noise_reduction",
  "contrast",
  "color_normalization",
  "sharpening",
];

export function createDefaultProcessingOptions() {
  return Object.fromEntries(PROCESSING_CONTROL_FIELDS.map((field) => [field, 0]));
}

export function calculateRoiColorDistanceScores(data, width, height) {
  const mean = [0, 0, 0];
  const pixels = width * height;
  for (let i = 0; i < data.length; i += 4) {
    mean[0] += data[i];
    mean[1] += data[i + 1];
    mean[2] += data[i + 2];
  }
  mean.forEach((value, index) => { mean[index] = value / pixels; });

  const scores = new Float32Array(pixels);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    const i = pixel * 4;
    scores[pixel] = Math.sqrt(
      (data[i] - mean[0]) ** 2 + (data[i + 1] - mean[1]) ** 2 + (data[i + 2] - mean[2]) ** 2
    );
  }
  return scores;
}

function clamp(value) {
  return Math.max(0, Math.min(255, value));
}

export function renderProcessingPreview(sourceCanvas, options = {}, includeRoi = false) {
  const scale = Math.min(1, MAX_PREVIEW_SIDE / Math.max(sourceCanvas.width, sourceCanvas.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(sourceCanvas.width * scale));
  canvas.height = Math.max(1, Math.round(sourceCanvas.height * scale));
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(sourceCanvas, 0, 0, canvas.width, canvas.height);

  const frame = context.getImageData(0, 0, canvas.width, canvas.height);
  const { data, width, height } = frame;
  const original = new Uint8ClampedArray(data);
  const count = width * height;
  const noiseStrength = options.noise_reduction || 0;
  const colorStrength = options.color_normalization || 0;
  const contrastStrength = options.contrast || 0;
  const sharpenStrength = options.sharpening || 0;
  const noise = noiseStrength > 0 ? new Uint8ClampedArray(original) : null;

  if (noise) {
    const neighborhood = [];
    for (let y = 1; y < height - 1; y += 1) {
      for (let x = 1; x < width - 1; x += 1) {
        const center = (y * width + x) * 4;
        for (let channel = 0; channel < 3; channel += 1) {
          neighborhood.length = 0;
          for (let dy = -1; dy <= 1; dy += 1) {
            for (let dx = -1; dx <= 1; dx += 1) {
              neighborhood.push(original[((y + dy) * width + x + dx) * 4 + channel]);
            }
          }
          neighborhood.sort((a, b) => a - b);
          const median = neighborhood[4];
          noise[center + channel] = clamp(original[center + channel] + (median - original[center + channel]) * noiseStrength * 0.35);
        }
      }
    }
  }

  // Backend computes gray-world channel means on the denoised image.
  const channels = [0, 0, 0];
  const colorSource = noise || original;
  for (let i = 0; i < colorSource.length; i += 4) {
    channels[0] += colorSource[i];
    channels[1] += colorSource[i + 1];
    channels[2] += colorSource[i + 2];
  }
  const means = channels.map((value) => value / count);
  const targetMean = means.reduce((sum, value) => sum + value, 0) / 3;

  for (let i = 0; i < data.length; i += 4) {
    for (let channel = 0; channel < 3; channel += 1) {
      let value = noise ? noise[i + channel] : original[i + channel];
      if (colorStrength > 0) {
        const gain = Math.max(0.95, Math.min(1.05, targetMean / Math.max(1, means[channel])));
        value += (value * gain - value) * colorStrength;
      }
      if (contrastStrength > 0) {
        const normalized = value / 255;
        value = 255 * (normalized + contrastStrength * 0.2 * normalized * (1 - normalized) * (2 * normalized - 1));
      }
      data[i + channel] = clamp(value);
    }
  }
  if (sharpenStrength > 0) {
    const preSharp = new Uint8ClampedArray(data);
    for (let y = 1; y < height - 1; y += 1) {
      for (let x = 1; x < width - 1; x += 1) {
        const i = (y * width + x) * 4;
        for (let channel = 0; channel < 3; channel += 1) {
          const weights = [1, 2, 1, 2, 4, 2, 1, 2, 1];
          let blurred = 0;
          let weightIndex = 0;
          for (let dy = -1; dy <= 1; dy += 1) {
            for (let dx = -1; dx <= 1; dx += 1) {
              blurred += preSharp[((y + dy) * width + x + dx) * 4 + channel] * weights[weightIndex++];
            }
          }
          const detail = preSharp[i + channel] - blurred / 16;
          if (Math.abs(detail) >= 4) data[i + channel] = clamp(preSharp[i + channel] + detail * sharpenStrength * 0.6);
        }
      }
    }
  }
  context.putImageData(frame, 0, 0);

  if (!includeRoi) return canvas;
  return createRoiFocusCanvas(canvas);
}

export function createRoiFocusCanvas(sourceCanvas) {
  const width = sourceCanvas.width;
  const height = sourceCanvas.height;
  const context = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const { data } = context.getImageData(0, 0, width, height);
  const pixels = width * height;

  // Experimental color-distance proposal matching the server ROI heuristic.
  // It is preview-only and keeps a 15% context margin around the proposal.
  const histogram = new Uint32Array(256);
  const scores = calculateRoiColorDistanceScores(data, width, height);
  let maxScore = 1;
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    maxScore = Math.max(maxScore, scores[pixel]);
  }
  for (const score of scores) histogram[Math.min(255, Math.round((score / maxScore) * 255))] += 1;
  let accumulated = 0;
  let threshold = 0;
  for (let value = 0; value < histogram.length; value += 1) {
    accumulated += histogram[value];
    if (accumulated >= pixels * 0.85) { threshold = value; break; }
  }

  let left = width; let top = height; let right = -1; let bottom = -1;
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    if ((scores[pixel] / maxScore) * 255 < threshold) continue;
    const x = pixel % width;
    const y = Math.floor(pixel / width);
    left = Math.min(left, x); top = Math.min(top, y);
    right = Math.max(right, x); bottom = Math.max(bottom, y);
  }
  if (right < left || bottom < top) return sourceCanvas;

  const margin = Math.round(Math.max(width, height) * 0.15);
  left = Math.max(0, left - margin); top = Math.max(0, top - margin);
  right = Math.min(width, right + margin + 1); bottom = Math.min(height, bottom + margin + 1);
  const roi = document.createElement("canvas");
  roi.width = Math.max(1, right - left); roi.height = Math.max(1, bottom - top);
  roi.getContext("2d").drawImage(sourceCanvas, left, top, roi.width, roi.height, 0, 0, roi.width, roi.height);
  return roi;
}
