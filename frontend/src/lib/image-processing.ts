const NOISE_RADIUS = 2;
const NOISE_SPATIAL_SIGMA = 1.5;
const NOISE_COLOR_SIGMA = 26;
const NOISE_BLEND = 0.35;

const CONTRAST_LOW_DEVIATION = 18;
const CONTRAST_NORMAL_DEVIATION = 32;

const SHARPEN_THRESHOLD = 8;
const SHARPEN_AMOUNT = 0.25;
const SHARPEN_MAX_DELTA = 4;

function assertValidImageData(image: ImageData): void {
  if (
    !Number.isInteger(image.width) ||
    !Number.isInteger(image.height) ||
    image.width < 1 ||
    image.height < 1 ||
    image.data.length !== image.width * image.height * 4
  ) {
    throw new RangeError("ImageData dimensions do not match its pixel buffer.");
  }
}

function imageDataWithPixels(source: ImageData, pixels: Uint8ClampedArray): ImageData {
  const compatiblePixels = new Uint8ClampedArray(pixels.length);
  compatiblePixels.set(pixels);
  return new ImageData(compatiblePixels, source.width, source.height);
}

function luminance(data: Uint8ClampedArray, pixel: number): number {
  return 0.2126 * data[pixel]! + 0.7152 * data[pixel + 1]! + 0.0722 * data[pixel + 2]!;
}

function writeScaledPixel(
  source: Uint8ClampedArray,
  output: Uint8ClampedArray,
  pixel: number,
  targetLuminance: number,
): void {
  const sourceLuminance = luminance(source, pixel);
  if (sourceLuminance > 0) {
    const scale = targetLuminance / sourceLuminance;
    output[pixel] = source[pixel]! * scale;
    output[pixel + 1] = source[pixel + 1]! * scale;
    output[pixel + 2] = source[pixel + 2]! * scale;
  }
  output[pixel + 3] = source[pixel + 3]!;
}

export function reduceNoise(source: ImageData): ImageData {
  assertValidImageData(source);
  const { width, height, data } = source;
  const output = new Uint8ClampedArray(data);
  const spatialDenominator = 2 * NOISE_SPATIAL_SIGMA ** 2;
  const colorDenominator = 2 * NOISE_COLOR_SIGMA ** 2;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const center = (y * width + x) * 4;
      if (data[center + 3] === 0) continue;

      const centerRed = data[center]!;
      const centerGreen = data[center + 1]!;
      const centerBlue = data[center + 2]!;
      let totalWeight = 0;
      let redSum = 0;
      let greenSum = 0;
      let blueSum = 0;

      for (let offsetY = -NOISE_RADIUS; offsetY <= NOISE_RADIUS; offsetY += 1) {
        const neighborY = y + offsetY;
        if (neighborY < 0 || neighborY >= height) continue;
        for (let offsetX = -NOISE_RADIUS; offsetX <= NOISE_RADIUS; offsetX += 1) {
          const neighborX = x + offsetX;
          if (neighborX < 0 || neighborX >= width) continue;
          const neighbor = (neighborY * width + neighborX) * 4;
          if (data[neighbor + 3] === 0) continue;

          const redDifference = data[neighbor]! - centerRed;
          const greenDifference = data[neighbor + 1]! - centerGreen;
          const blueDifference = data[neighbor + 2]! - centerBlue;
          const colorDistance =
            (redDifference ** 2 + greenDifference ** 2 + blueDifference ** 2) / 3;
          const spatialDistance = offsetX ** 2 + offsetY ** 2;
          const weight =
            Math.exp(-spatialDistance / spatialDenominator) *
            Math.exp(-colorDistance / colorDenominator);

          totalWeight += weight;
          redSum += data[neighbor]! * weight;
          greenSum += data[neighbor + 1]! * weight;
          blueSum += data[neighbor + 2]! * weight;
        }
      }

      if (totalWeight === 0) continue;
      output[center] = centerRed * (1 - NOISE_BLEND) + (redSum / totalWeight) * NOISE_BLEND;
      output[center + 1] = centerGreen * (1 - NOISE_BLEND) + (greenSum / totalWeight) * NOISE_BLEND;
      output[center + 2] = centerBlue * (1 - NOISE_BLEND) + (blueSum / totalWeight) * NOISE_BLEND;
    }
  }

  return imageDataWithPixels(source, output);
}

export function enhanceContrast(source: ImageData): ImageData {
  assertValidImageData(source);
  const { width, height, data } = source;
  const output = new Uint8ClampedArray(data);
  let luminanceSum = 0;
  let luminanceSquaredSum = 0;
  let visiblePixelCount = 0;

  for (let pixel = 0; pixel < data.length; pixel += 4) {
    if (data[pixel + 3] === 0) continue;
    const value = luminance(data, pixel);
    luminanceSum += value;
    luminanceSquaredSum += value * value;
    visiblePixelCount += 1;
  }

  if (visiblePixelCount === 0) return imageDataWithPixels(source, output);

  const mean = luminanceSum / visiblePixelCount;
  const deviation = Math.sqrt(Math.max(0, luminanceSquaredSum / visiblePixelCount - mean * mean));
  const gain =
    deviation < CONTRAST_LOW_DEVIATION ? 1.12 : deviation < CONTRAST_NORMAL_DEVIATION ? 1.06 : 1;

  if (gain === 1) return imageDataWithPixels(source, output);

  for (let pixel = 0; pixel < data.length; pixel += 4) {
    if (data[pixel + 3] === 0) continue;
    const value = luminance(data, pixel);
    const adjusted = Math.max(0, Math.min(255, mean + (value - mean) * gain));
    writeScaledPixel(data, output, pixel, adjusted);
  }

  return imageDataWithPixels(source, output);
}

export function sharpenImage(source: ImageData): ImageData {
  assertValidImageData(source);
  const { width, height, data } = source;
  const output = new Uint8ClampedArray(data);

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const pixel = (y * width + x) * 4;
      if (data[pixel + 3] === 0) continue;

      let blurredLuminance = 0;
      let totalWeight = 0;
      let minimumLuminance = 255;
      let maximumLuminance = 0;
      for (let offsetY = -1; offsetY <= 1; offsetY += 1) {
        for (let offsetX = -1; offsetX <= 1; offsetX += 1) {
          const neighbor = ((y + offsetY) * width + x + offsetX) * 4;
          if (data[neighbor + 3] === 0) continue;
          const neighborLuminance = luminance(data, neighbor);
          const weight =
            offsetX === 0 && offsetY === 0 ? 4 : offsetX === 0 || offsetY === 0 ? 2 : 1;
          blurredLuminance += neighborLuminance * weight;
          totalWeight += weight;
          minimumLuminance = Math.min(minimumLuminance, neighborLuminance);
          maximumLuminance = Math.max(maximumLuminance, neighborLuminance);
        }
      }
      if (totalWeight === 0) continue;

      const detail = luminance(data, pixel) - blurredLuminance / totalWeight;
      if (Math.abs(detail) < SHARPEN_THRESHOLD) continue;
      const delta = Math.max(
        -SHARPEN_MAX_DELTA,
        Math.min(SHARPEN_MAX_DELTA, detail * SHARPEN_AMOUNT),
      );
      const target = Math.max(
        minimumLuminance,
        Math.min(maximumLuminance, luminance(data, pixel) + delta),
      );
      writeScaledPixel(data, output, pixel, target);
    }
  }

  return imageDataWithPixels(source, output);
}

export interface ImageProcessingOptions {
  noiseReduction?: boolean;
  contrastEnhancement?: boolean;
  sharpening?: boolean;
}

export async function processImageFile(
  file: File,
  options: ImageProcessingOptions,
): Promise<File> {
  const objectUrl = URL.createObjectURL(file);

  try {
    const image = new Image();

    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("The image could not be decoded for processing."));
      image.src = objectUrl;
    });

    if (!image.naturalWidth || !image.naturalHeight) {
      throw new Error("The selected image has invalid dimensions.");
    }

    const maximumDimension = 512;
    const scale = Math.min(
      1,
      maximumDimension / Math.max(image.naturalWidth, image.naturalHeight),
    );

    const width = Math.max(1, Math.round(image.naturalWidth * scale));
    const height = Math.max(1, Math.round(image.naturalHeight * scale));

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;

    const context = canvas.getContext("2d", { willReadFrequently: true });

    if (!context) {
      throw new Error("Your browser could not create an image-processing context.");
    }

    context.drawImage(image, 0, 0, width, height);

    let processed = context.getImageData(0, 0, width, height);

    if (options.noiseReduction) {
      processed = reduceNoise(processed);
    }

    if (options.contrastEnhancement) {
      processed = enhanceContrast(processed);
    }

    if (options.sharpening) {
      processed = sharpenImage(processed);
    }

    context.putImageData(processed, 0, 0);

    const outputType = ["image/jpeg", "image/png", "image/webp"].includes(file.type)
      ? file.type
      : "image/png";

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (result) => {
          if (result) {
            resolve(result);
          } else {
            reject(new Error("The enhanced image could not be generated."));
          }
        },
        outputType,
        0.95,
      );
    });

    const actualType = blob.type || outputType;
    const extension =
      actualType === "image/jpeg"
        ? ".jpg"
        : actualType === "image/webp"
          ? ".webp"
          : ".png";

    const baseName = file.name.replace(/\.[^.]+$/, "");

    return new File([blob], `${baseName}-enhanced${extension}`, {
      type: actualType,
      lastModified: Date.now(),
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
