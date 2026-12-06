import assert from "node:assert/strict";
import test from "node:test";
import { predictionArtifactCacheKey } from "./analysisArtifactCache.js";

test("Grad-CAM cache separates analyses of the same image", () => {
  const firstAnalysis = predictionArtifactCacheKey(101);
  const secondAnalysis = predictionArtifactCacheKey(102);
  const cache = {
    [firstAnalysis]: "blob:first-analysis",
    [secondAnalysis]: "blob:second-analysis",
  };

  assert.notEqual(firstAnalysis, secondAnalysis);
  assert.equal(cache[firstAnalysis], "blob:first-analysis");
  assert.equal(cache[secondAnalysis], "blob:second-analysis");
  assert.equal(predictionArtifactCacheKey(null), "");
});
