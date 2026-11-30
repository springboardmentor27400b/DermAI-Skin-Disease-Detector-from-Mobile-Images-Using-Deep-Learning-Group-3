import { useEffect, useState } from "react";
import { api, type PatientPrediction } from "@/lib/api";

const PAGE_SIZE = 25;

export function ProtectedAnalysisImage({
  predictionId,
  available,
  compact = false,
}: {
  predictionId: number;
  available: boolean;
  compact?: boolean;
}) {
  const [imageUrl, setImageUrl] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    let objectUrl = "";

    if (!available) {
      setImageUrl("");
      setError("");
      return;
    }

    setError("");
    api
      .predictionImage(predictionId)
      .then((blob) => {
        if (!active) return;
        objectUrl = URL.createObjectURL(blob);
        setImageUrl(objectUrl);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Image unavailable.");
        }
      });

    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [predictionId, available]);

  if (!available || error) {
    return (
      <div
        className={`grid ${compact ? "h-20 w-20" : "aspect-video"} place-items-center rounded-lg bg-secondary px-4 text-center text-sm text-muted-foreground`}
      >
        {error || "Image was not retained for this older analysis."}
      </div>
    );
  }
  if (!imageUrl) {
    return (
      <div
        className={`grid ${compact ? "h-20 w-20" : "aspect-video"} place-items-center rounded-lg bg-secondary text-sm text-muted-foreground`}
      >
        Loading image...
      </div>
    );
  }
  return (
    <img
      src={imageUrl}
      alt={`Image from analysis ${predictionId}`}
      className={`${compact ? "h-20 w-20" : "aspect-video w-full"} rounded-lg bg-secondary object-contain`}
    />
  );
}

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function PatientAnalysisHistory() {
  const [predictions, setPredictions] = useState<PatientPrediction[]>([]);
  const [nextOffset, setNextOffset] = useState<number | null>(0);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [comparisonIds, setComparisonIds] = useState<number[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState("");

  async function loadPage(offset: number, append: boolean) {
    if (append) setLoadingMore(true);
    else setLoading(true);
    setError("");

    try {
      const result = await api.patientPredictions({ limit: PAGE_SIZE, offset });
      setPredictions((current) =>
        append ? [...current, ...result.predictions] : result.predictions,
      );
      setNextOffset(result.next_offset);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to load analysis history.");
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }

  useEffect(() => {
    void loadPage(0, false);
  }, []);

  function toggleSelection(id: number) {
    setSelectedIds((current) => {
      if (current.includes(id)) return current.filter((selected) => selected !== id);
      if (current.length === 2) return current;
      return [...current, id];
    });
    setComparisonIds([]);
  }

  const selectedPredictions = comparisonIds
    .map((id) => predictions.find((prediction) => prediction.id === id))
    .filter((prediction): prediction is PatientPrediction => prediction !== undefined);

  return (
    <section className="card-surface mt-6 p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-xl font-semibold text-navy">Previous Analyses</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Your prediction history, ordered newest first.
          </p>
        </div>
        <span className="rounded-full bg-primary/10 px-3 py-1 text-sm font-medium text-primary">
          {predictions.length} loaded
        </span>
      </div>

      <p className="mt-4 text-sm text-muted-foreground">
        Select two analyses to compare. Differences in model confidence are descriptive only and do
        not indicate improvement or worsening of a medical condition.
      </p>

      {error && (
        <p role="alert" className="mt-4 text-sm text-destructive">
          {error}
        </p>
      )}
      {loading ? (
        <p className="mt-5 text-sm text-muted-foreground" role="status">
          Loading analysis history...
        </p>
      ) : predictions.length === 0 ? (
        <p className="mt-5 text-sm text-muted-foreground">
          No previous analyses are available yet.
        </p>
      ) : (
        <>
          <div className="mt-5 grid gap-4 lg:grid-cols-2">
            {predictions.map((item) => (
              <article key={item.id} className="rounded-xl border border-border p-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="font-semibold text-navy">
                      {item.case_id === null ? "Previous analysis" : `Case #${item.case_id}`}
                    </h3>
                    <p className="mt-1 text-sm text-muted-foreground">
                      Image #{item.id} · {item.filename}
                    </p>
                  </div>
                  <label className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      aria-label={`Select analysis ${item.id} for comparison`}
                      checked={selectedIds.includes(item.id)}
                      disabled={selectedIds.length === 2 && !selectedIds.includes(item.id)}
                      onChange={() => toggleSelection(item.id)}
                    />
                    Compare
                  </label>
                </div>
                <div className="mt-4">
                  <ProtectedAnalysisImage predictionId={item.id} available={item.image_available} />
                </div>
                <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
                  <div>
                    <dt className="text-muted-foreground">Prediction</dt>
                    <dd className="font-semibold text-navy">{item.prediction}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Confidence</dt>
                    <dd className="font-medium">{Number(item.confidence).toFixed(2)}%</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Analysis date</dt>
                    <dd className="font-medium">{formatDate(item.created_at)}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Model version</dt>
                    <dd className="font-medium">{item.model_version}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Status</dt>
                    <dd className="font-medium">{item.analysis_status}</dd>
                  </div>
                </dl>
              </article>
            ))}
          </div>

          {selectedIds.length === 2 && (
            <button
              type="button"
              onClick={() => setComparisonIds(selectedIds)}
              className="btn-primary mt-5 px-4 py-2"
            >
              Compare selected analyses
            </button>
          )}

          {selectedPredictions.length === 2 && (
            <section aria-label="Analysis comparison" className="mt-6">
              <h3 className="font-display text-lg font-semibold text-navy">
                Side-by-side comparison
              </h3>
              <div className="mt-4 grid gap-4 md:grid-cols-2">
                {selectedPredictions.map((item) => (
                  <article key={item.id} className="rounded-xl border border-primary/30 p-4">
                    <h4 className="mb-3 font-semibold text-navy">
                      {item.case_id === null ? `Analysis #${item.id}` : `Case #${item.case_id}`}
                    </h4>
                    <ProtectedAnalysisImage
                      predictionId={item.id}
                      available={item.image_available}
                    />
                    <dl className="mt-4 space-y-2 text-sm">
                      <div className="flex justify-between gap-3">
                        <dt className="text-muted-foreground">Prediction</dt>
                        <dd className="font-semibold">{item.prediction}</dd>
                      </div>
                      <div className="flex justify-between gap-3">
                        <dt className="text-muted-foreground">Confidence</dt>
                        <dd>{Number(item.confidence).toFixed(2)}%</dd>
                      </div>
                      <div className="flex justify-between gap-3">
                        <dt className="text-muted-foreground">Analysis date</dt>
                        <dd>{formatDate(item.created_at)}</dd>
                      </div>
                      <div className="flex justify-between gap-3">
                        <dt className="text-muted-foreground">Model version</dt>
                        <dd>{item.model_version}</dd>
                      </div>
                    </dl>
                  </article>
                ))}
              </div>
              <p className="mt-3 text-xs text-muted-foreground">
                This comparison does not diagnose a condition or establish clinical change.
              </p>
            </section>
          )}

          {nextOffset !== null && (
            <button
              type="button"
              onClick={() => void loadPage(nextOffset, true)}
              disabled={loadingMore}
              className="btn-outline mt-5 px-4 py-2"
            >
              {loadingMore ? "Loading..." : "Load older analyses"}
            </button>
          )}
        </>
      )}
    </section>
  );
}
