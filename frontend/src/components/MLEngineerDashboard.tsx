import { useEffect, useState } from "react";
import { Activity, Cpu, Database, Image as ImageIcon } from "lucide-react";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { RoleProfileCard } from "@/components/RoleProfileCard";
import { api, type AuthenticatedUser, type MLEngineerOverview, type UserRole } from "@/lib/api";
import { ClassificationWorkbench } from "@/components/ClassificationWorkbench";

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function MLEngineerDashboard() {
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [overview, setOverview] = useState<MLEngineerOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function loadDashboard() {
      setLoading(true);
      setError("");
      try {
        const currentUser = await api.me();
        if (currentUser.role !== "ml_engineer" && currentUser.role !== "admin") {
          throw new Error("Your account does not have access to ML engineering data.");
        }
        if (!active) return;
        setUser(currentUser);
        const data = await api.mlEngineerOverview();
        if (!active) return;
        setOverview(data);
      } catch (cause) {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Could not load model information.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    void loadDashboard();
    return () => {
      active = false;
    };
  }, []);

  const sidebarRole: UserRole = user?.role ?? "ml_engineer";

  return (
    <DashboardSidebar active="ml_engineer" role={sidebarRole}>
      <div className="space-y-6">
        <header>
          <p className="text-sm font-semibold uppercase tracking-wide text-primary">
            Model engineering workspace
          </p>
          <h1 className="mt-1 font-display text-3xl font-bold text-navy">ML Engineer Dashboard</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Runtime model health and anonymized prediction statistics.
          </p>
        </header>

        {user && <RoleProfileCard user={user} />}

        <ClassificationWorkbench />

        {error && (
          <p role="alert" className="rounded-lg bg-destructive/10 p-4 text-sm text-destructive">
            {error}
          </p>
        )}
        {loading ? (
          <p role="status" className="card-surface p-6 text-sm text-muted-foreground">
            Loading model service information...
          </p>
        ) : !error && overview ? (
          <>
            <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <article className="card-surface p-5">
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Cpu className="h-4 w-4 text-primary" />
                  Model
                </div>
                <p className="mt-2 font-display text-xl font-semibold text-navy">
                  {overview.model.name}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">
                  Architecture: {overview.model.architecture}
                </p>
              </article>
              <article className="card-surface p-5">
                <p className="text-sm text-muted-foreground">Model service health</p>
                <p
                  className={`mt-2 font-display text-xl font-semibold ${
                    overview.model.loaded ? "text-green-700" : "text-destructive"
                  }`}
                >
                  {overview.model.service_health}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">
                  Checkpoint {overview.model.checkpoint_available ? "found" : "not found"}
                </p>
              </article>
              <article className="card-surface p-5">
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                  <ImageIcon className="h-4 w-4 text-primary" />
                  Input image size
                </div>
                <p className="mt-2 font-display text-xl font-semibold text-navy">
                  {overview.model.input_image_size} × {overview.model.input_image_size}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">pixels</p>
              </article>
<article className="card-surface p-5">
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Activity className="h-4 w-4 text-primary" />
                  Patient predictions
                </div>
                <p className="mt-2 font-display text-3xl font-bold text-navy">
                  {overview.prediction_statistics.total_patient_predictions.toLocaleString()}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">stored prediction records</p>
              </article>
            </section>

            <section className="grid gap-4 lg:grid-cols-2">
              <article className="card-surface p-5">
                <h2 className="font-display text-lg font-semibold text-navy">Model information</h2>
                <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
                  <div>
                    <dt className="text-muted-foreground">Architecture</dt>
                    <dd className="font-medium text-navy">{overview.model.architecture}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Loaded model version</dt>
                    <dd className="font-medium text-navy">
                      {overview.model.version ?? "Unavailable"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Training script</dt>
                    <dd className="font-medium text-navy">
                      {overview.training.training_script_available ? "available" : "not found"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Saved evaluation metrics</dt>
                    <dd className="font-medium text-navy">
                      {overview.training.metrics_available ? "available" : "not available"}
                    </dd>
                  </div>
                </dl>
                <p className="mt-4 rounded-lg bg-secondary/60 p-3 text-sm text-muted-foreground">
                  {overview.training.message}
                </p>
              </article>

              <article className="card-surface p-5">
                <h2 className="flex items-center gap-2 font-display text-lg font-semibold text-navy">
                  <Database className="h-5 w-5 text-primary" />
                  Loaded disease categories
                </h2>
                {!overview.model.loaded || overview.model.categories.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    Category labels are unavailable until a valid model checkpoint is loaded.
                  </p>
                ) : (
                  <ul className="mt-4 flex flex-wrap gap-2">
                    {overview.model.categories.map((category) => (
                      <li
                        key={category}
                        className="rounded-full bg-primary/10 px-3 py-1.5 text-sm font-medium text-primary"
                      >
                        {category}
                      </li>
                    ))}
                  </ul>
                )}
              </article>
            </section>

            <section className="grid gap-4 lg:grid-cols-2">
              <article className="card-surface p-5">
                <h2 className="font-display text-lg font-semibold text-navy">
                  Prediction category statistics
                </h2>
                {overview.prediction_statistics.category_distribution.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    No stored patient predictions are available.
                  </p>
                ) : (
                  <ul className="mt-4 space-y-3">
                    {overview.prediction_statistics.category_distribution.map((item) => (
                      <li
                        key={item.category}
                        className="flex items-center justify-between rounded-lg bg-secondary/60 px-3 py-2 text-sm"
                      >
                        <span className="font-medium text-navy">{item.category}</span>
                        <span>{item.count}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </article>

              <article className="card-surface p-5">
                <h2 className="font-display text-lg font-semibold text-navy">
                  Recent prediction history
                </h2>
                {overview.recent_predictions.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    No prediction history is available.
                  </p>
                ) : (
                  <div className="mt-4 overflow-x-auto">
                    <table className="w-full min-w-[400px] text-left text-sm">
                      <thead className="border-b border-border text-muted-foreground">
                        <tr>
                          <th className="px-2 py-2 font-medium">Category</th>
                          <th className="px-2 py-2 font-medium">Confidence</th>
                          <th className="px-2 py-2 font-medium">Model</th>
                          <th className="px-2 py-2 font-medium">Date</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {overview.recent_predictions.map((item, index) => (
                          <tr key={`${item.created_at}-${index}`}>
                            <td className="px-2 py-2 font-medium text-navy">{item.category}</td>
                            <td className="px-2 py-2">{Number(item.confidence).toFixed(2)}%</td>
                            <td className="px-2 py-2">{item.model_version}</td>
                            <td className="px-2 py-2 text-muted-foreground">
                              {formatDate(item.created_at)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </article>
            </section>

            <p className="text-xs text-muted-foreground">
              Prediction statistics are production records, not evaluation metrics. They do not
              establish model accuracy or clinical performance.
            </p>
          </>
        ) : null}
      </div>
    </DashboardSidebar>
  );
}

