export function predictionArtifactCacheKey(analysisId) {
  return analysisId == null ? "" : String(analysisId);
}
