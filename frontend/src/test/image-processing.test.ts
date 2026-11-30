import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enhanceContrast, reduceNoise, sharpenImage } from "@/lib/image-processing";

beforeEach(() => {
  vi.stubGlobal(
    "ImageData",
    class {
      constructor(
        readonly data: Uint8ClampedArray,
        readonly width: number,
        readonly height: number,
      ) {}

      readonly colorSpace = "srgb";
    },
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function makeImageData(
  width: number,
  height: number,
  pixelAt: (x: number, y: number) => [number, number, number],
): ImageData {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixel = (y * width + x) * 4;
      const [red, green, blue] = pixelAt(x, y);
      data[pixel] = red;
      data[pixel + 1] = green;
      data[pixel + 2] = blue;
      data[pixel + 3] = 255;
    }
  }
  return new ImageData(data, width, height);
}

function getRedValues(image: ImageData, left: number, top: number, size: number): number[] {
  const values: number[] = [];
  for (let y = top; y < top + size; y += 1) {
    for (let x = left; x < left + size; x += 1) {
      values.push(image.data[(y * image.width + x) * 4]!);
    }
  }
  return values;
}

function standardDeviation(values: number[]): number {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
}

describe("optional image processing utilities", () => {
  it("reduces mild pixel noise while retaining a strong edge and leaving input untouched", () => {
    const noisy = makeImageData(32, 32, (x, y) => {
      const value = 126 + (((x * 17 + y * 11) % 5) - 2) * 8;
      return [value, value, value];
    });
    const originalPixels = new Uint8ClampedArray(noisy.data);
    const reduced = reduceNoise(noisy);

    expect(standardDeviation(getRedValues(reduced, 8, 8, 16))).toBeLessThan(
      standardDeviation(getRedValues(noisy, 8, 8, 16)),
    );
    expect(reduced).not.toBe(noisy);
    expect(reduced.data).not.toBe(noisy.data);
    expect(noisy.data).toEqual(originalPixels);

    const edge = makeImageData(32, 24, (x) => {
      const value = x < 16 ? 70 : 180;
      return [value, value, value];
    });
    const reducedEdge = reduceNoise(edge);
    const darkSide = reducedEdge.data[(12 * edge.width + 15) * 4]!;
    const lightSide = reducedEdge.data[(12 * edge.width + 16) * 4]!;
    expect(lightSide - darkSide).toBeGreaterThan(80);
  });

  it("mildly expands low contrast but leaves normal contrast unchanged", () => {
    const lowContrast = makeImageData(20, 10, (x) => {
      const value = x < 10 ? 120 : 136;
      return [value, value - 10, value - 20];
    });
    const originalPixels = new Uint8ClampedArray(lowContrast.data);
    const enhanced = enhanceContrast(lowContrast);
    const originalDifference =
      lowContrast.data[(5 * lowContrast.width + 10) * 4]! -
      lowContrast.data[(5 * lowContrast.width + 9) * 4]!;
    const enhancedDifference =
      enhanced.data[(5 * enhanced.width + 10) * 4]! - enhanced.data[(5 * enhanced.width + 9) * 4]!;

    expect(enhancedDifference).toBeGreaterThan(originalDifference);
    expect(enhanced.data).not.toBe(lowContrast.data);
    expect(lowContrast.data).toEqual(originalPixels);
    expect(Math.max(...enhanced.data)).toBeLessThanOrEqual(255);

    const normalContrast = makeImageData(20, 10, (x) => {
      const value = x < 10 ? 0 : 255;
      return [value, value, value];
    });
    expect(enhanceContrast(normalContrast).data).toEqual(normalContrast.data);
  });

  it("sharpens existing edges conservatively and leaves flat areas unchanged", () => {
    const flat = makeImageData(12, 12, () => [100, 110, 120]);
    expect(sharpenImage(flat).data).toEqual(flat.data);

    const edge = makeImageData(16, 16, (x) => {
      const value = x < 6 ? 80 : x === 6 ? 110 : x === 7 ? 190 : 210;
      return [value, value, value];
    });
    const sharpened = sharpenImage(edge);
    const originalEdgeDifference =
      edge.data[(8 * edge.width + 7) * 4]! - edge.data[(8 * edge.width + 6) * 4]!;
    const sharpenedEdgeDifference =
      sharpened.data[(8 * sharpened.width + 7) * 4]! -
      sharpened.data[(8 * sharpened.width + 6) * 4]!;

    expect(sharpenedEdgeDifference).toBeGreaterThan(originalEdgeDifference);
    expect(Math.min(...sharpened.data)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...sharpened.data)).toBeLessThanOrEqual(255);
    expect(Math.min(...getRedValues(sharpened, 0, 0, 16))).toBeGreaterThanOrEqual(80);
    expect(Math.max(...getRedValues(sharpened, 0, 0, 16))).toBeLessThanOrEqual(210);
    expect(edge.data[(8 * edge.width + 7) * 4]).toBe(190);
    expect(edge.data[(8 * edge.width + 6) * 4]).toBe(110);
  });
});
