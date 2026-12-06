export function rankTopPredictions(predictions, limit = 6) {
  if (!Array.isArray(predictions)) return [];
  const safeLimit = Math.max(0, Math.min(6, Number.isInteger(limit) ? limit : 6));
  return predictions
    .filter((item) => item && typeof item.class === "string")
    .map((item, index) => ({ item, index, score: Number(item.probability) }))
    .filter(({ score }) => Number.isFinite(score) && score >= 0)
    .sort((left, right) => right.score - left.score || left.index - right.index)
    .slice(0, safeLimit)
    .map(({ item }) => item);
}
