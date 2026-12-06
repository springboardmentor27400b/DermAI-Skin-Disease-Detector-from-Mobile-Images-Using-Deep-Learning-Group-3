import assert from "node:assert/strict";
import test from "node:test";
import {
  calculateRoiColorDistanceScores,
  createDefaultProcessingOptions,
  PROCESSING_CONTROL_FIELDS,
} from "./imageProcessingPreview.js";
import {
  buildQualityIssues,
  cameraErrorMessage,
  IMAGE_QUALITY_FEEDBACK,
  supportsLiveCamera,
} from "./imageQualityFeedback.js";
import {
  cropCanvas,
  FULL_IMAGE_CROP,
  getCropPixelBounds,
  moveCrop,
  resizeCrop,
  resizeCropAroundCenter,
} from "./imageCrop.js";
import { filterAnalysisRecordsByDate } from "./analysisHistory.js";
import {
  hydrateSegmentationAssets,
  normalizeSegmentationResult,
  releaseSegmentationAssets,
} from "./services/api.js";

test("quality warnings use the backend-compatible names and actionable schema", () => {
  const checks = Object.fromEntries(
    Object.keys(IMAGE_QUALITY_FEEDBACK).map((name) => [name, {
      passed: false,
      message: `${name} problem detected.`,
    }])
  );
  const issues = buildQualityIssues(checks);

  assert.deepEqual(issues.map((issue) => issue.check), [
    "resolution", "brightness", "glare", "contrast", "blur",
  ]);
  for (const issue of issues) {
    assert.ok(["Low", "Medium", "High"].includes(issue.severity));
    assert.ok(issue.problem);
    assert.ok(issue.why_it_matters);
    assert.ok(issue.suggested_action);
    assert.match(issue.decision, /Retake recommended; you may continue after review/);
    assert.equal(issue.measured, true);
  }
});

test("quality warnings are user-overridable and passed checks are omitted", () => {
  const issues = buildQualityIssues({
    blur: { passed: false, message: "Blur detected." },
    brightness: { passed: true, message: "Within range." },
  });

  assert.equal(issues.length, 1);
  assert.equal(issues[0].check, "blur");
  assert.match(issues[0].decision, /may continue/);
});

test("camera compatibility and permission failures provide usable fallbacks", () => {
  assert.equal(supportsLiveCamera(undefined), false);
  assert.equal(supportsLiveCamera({}), false);
  assert.equal(supportsLiveCamera({ getUserMedia() {} }), true);
  assert.match(cameraErrorMessage({ name: "NotAllowedError" }), /permission.*fallback/i);
  assert.match(cameraErrorMessage({ name: "NotFoundError" }), /No camera was found/i);
  assert.match(cameraErrorMessage({ name: "NotReadableError" }), /in use/i);
  assert.match(cameraErrorMessage({ name: "UnknownError" }), /device-camera fallback/i);
});

test("optional processing controls start disabled and reset to disabled", () => {
  const defaults = createDefaultProcessingOptions();
  assert.deepEqual(PROCESSING_CONTROL_FIELDS, [
    "noise_reduction", "contrast", "color_normalization", "sharpening",
  ]);
  assert.deepEqual(defaults, {
    noise_reduction: 0,
    contrast: 0,
    color_normalization: 0,
    sharpening: 0,
  });
});

test("ROI color-distance scores preserve values above 255", () => {
  const pixels = new Uint8ClampedArray([
    0, 0, 0, 255,
    0, 0, 0, 255,
    0, 0, 0, 255,
    255, 255, 255, 255,
  ]);
  const scores = calculateRoiColorDistanceScores(pixels, 2, 2);

  assert.ok(scores instanceof Float32Array);
  assert.ok(scores[3] > 255);
});

test("segmentation result normalizes secured source, skin, candidate, and ROI artifact URLs", () => {
  const result = normalizeSegmentationResult({
    run_id: "run-1",
    source_image_url: "/images/segmentations/run-1/artifacts/source",
    overview_overlay_url: "/images/segmentations/run-1/artifacts/overview_overlay",
    skin_region: {
      mask_url: "/images/segmentations/run-1/artifacts/skin_mask",
      overlay_url: "/images/segmentations/run-1/artifacts/skin_overlay",
    },
    candidates: [{
      id: "candidate-001",
      mask_url: "/images/segmentations/run-1/artifacts/candidate_001_mask",
      overlay_url: "/images/segmentations/run-1/artifacts/candidate_001_overlay",
      roi_url: "/images/segmentations/run-1/artifacts/candidate_001_roi",
      roi_coordinates: { x: 10, y: 20, width: 30, height: 40 },
    }],
  });

  assert.match(result.sourceImageUrl, /\/images\/segmentations\/run-1\/artifacts\/source$/);
  assert.match(result.skinRegion.maskUrl, /artifacts\/skin_mask$/);
  assert.match(result.candidates[0].roiUrl, /artifacts\/candidate_001_roi$/);
  assert.deepEqual(result.candidates[0].roi_coordinates, { x: 10, y: 20, width: 30, height: 40 });
});

test("segmentation asset hydration revokes all object URLs when the result is released", async () => {
  const originalFetch = globalThis.fetch;
  const originalCreate = URL.createObjectURL;
  const originalRevoke = URL.revokeObjectURL;
  const created = [];
  const revoked = [];
  globalThis.fetch = async () => ({ ok: true, blob: async () => new Blob(["artifact"]) });
  URL.createObjectURL = () => {
    const url = `blob:segmentation-${created.length + 1}`;
    created.push(url);
    return url;
  };
  URL.revokeObjectURL = (url) => revoked.push(url);
  try {
    const hydrated = await hydrateSegmentationAssets({
      run_id: "run-cleanup",
      source_image_url: "/images/segmentations/run-cleanup/artifacts/source",
      candidates: [],
    }, "test-token");

    releaseSegmentationAssets(hydrated);
    assert.deepEqual(revoked, created);
  } finally {
    globalThis.fetch = originalFetch;
    URL.createObjectURL = originalCreate;
    URL.revokeObjectURL = originalRevoke;
  }
});

test("crop bounds produce the expected output dimensions and reset returns the full image", () => {
  const crop = resizeCropAroundCenter(FULL_IMAGE_CROP, 2);
  assert.deepEqual(getCropPixelBounds(8, 6, crop), { x: 2, y: 1, width: 4, height: 4 });
  assert.deepEqual(FULL_IMAGE_CROP, { x: 0, y: 0, width: 1, height: 1 });
});

test("crop selection can be repositioned within the image bounds", () => {
  const crop = resizeCropAroundCenter(FULL_IMAGE_CROP, 2);
  assert.deepEqual(moveCrop(crop, 5, -5), { x: 0.5, y: 0, width: 0.5, height: 0.5 });
  assert.deepEqual(moveCrop(crop, -5, 5), { x: 0, y: 0.5, width: 0.5, height: 0.5 });
});

test("crop handles resize freely and stay inside image and minimum-size bounds", () => {
  const crop = { x: 0.2, y: 0.25, width: 0.5, height: 0.4 };
  assert.deepEqual(resizeCrop(crop, "nw", -0.5, -0.5), {
    x: 0, y: 0, width: 0.7, height: 0.65,
  });
  assert.deepEqual(resizeCrop(crop, "se", 0.5, 0.5), {
    x: 0.2, y: 0.25, width: 0.8, height: 0.75,
  });
  const narrow = resizeCrop(crop, "e", -0.8, 0);
  assert.equal(narrow.x, 0.2);
  assert.equal(narrow.y, 0.25);
  assert.ok(Math.abs(narrow.width - 0.04) < 1e-9);
  assert.equal(narrow.height, 0.4);
  const tall = resizeCrop(crop, "s", 0, 0.8);
  assert.equal(tall.x, 0.2);
  assert.equal(tall.y, 0.25);
  assert.ok(Math.abs(tall.width - 0.5) < 1e-9);
  assert.equal(tall.height, 0.75);
});

test("crop canvas copies the selected pixels and leaves the original pixels unchanged", () => {
  const sourcePixels = Uint8ClampedArray.from(
    Array.from({ length: 4 * 3 }, (_, index) => [index, index + 1, index + 2, 255]).flat()
  );
  const source = { width: 4, height: 3, pixels: sourcePixels };
  const previousDocument = globalThis.document;
  globalThis.document = {
    createElement: () => {
      const output = { width: 0, height: 0, pixels: new Uint8ClampedArray() };
      output.getContext = () => ({
        drawImage(image, sx, sy, sw, sh) {
          output.pixels = new Uint8ClampedArray(sw * sh * 4);
          for (let row = 0; row < sh; row += 1) {
            const start = ((sy + row) * image.width + sx) * 4;
            output.pixels.set(image.pixels.slice(start, start + sw * 4), row * sw * 4);
          }
        },
      });
      return output;
    },
  };

  try {
    const cropped = cropCanvas(source, { x: 0.25, y: 0, width: 0.5, height: 1 });
    assert.equal(cropped.width, 2);
    assert.equal(cropped.height, 3);
    assert.deepEqual(Array.from(cropped.pixels), Array.from(sourcePixels).filter((_, index) => {
      const pixel = Math.floor(index / 4);
      const x = pixel % 4;
      return x === 1 || x === 2;
    }));
    assert.deepEqual(source.pixels, sourcePixels);
  } finally {
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  }
});

test("analysis history date filters include both boundary dates and exclude unknown dates when filtered", () => {
  const records = [
    { id: 1, created_at: new Date(2026, 10, 24, 12).toISOString() },
    { id: 2, created_at: new Date(2026, 10, 25, 12).toISOString() },
    { id: 3, created_at: new Date(2026, 10, 26, 12).toISOString() },
    { id: 4, created_at: null },
  ];
  const filtered = filterAnalysisRecordsByDate(records, { from: "2026-11-24", to: "2026-11-25" });
  assert.deepEqual(filtered.map((record) => record.id), [1, 2]);
  assert.deepEqual(filterAnalysisRecordsByDate(records).map((record) => record.id), [1, 2, 3, 4]);
});
