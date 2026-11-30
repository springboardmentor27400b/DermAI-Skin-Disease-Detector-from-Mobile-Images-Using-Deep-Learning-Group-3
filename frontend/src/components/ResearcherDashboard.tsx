import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Download, Search } from "lucide-react";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { RoleProfileCard } from "@/components/RoleProfileCard";
import {
  api,
  type AuthenticatedUser,
  type ResearcherOverview,
  type ResearchHistoryItem,
  type UserRole,
} from "@/lib/api";

type Filters = {
  category: string;
  search: string;
  date_from: string;
  date_to: string;
};

const EMPTY_FILTERS: Filters = {
  category: "",
  search: "",
  date_from: "",
  date_to: "",
};
const PAGE_SIZE = 50;

function ResearchBarChart({
  title,
  data,
  emptyText,
}: {
  title: string;
  data: { label: string; count: number }[];
  emptyText: string;
}) {
  const maximum = Math.max(0, ...data.map((item) => item.count));

  return (
    <section className="card-surface p-5">
      <h2 className="font-display text-lg font-semibold text-navy">{title}</h2>
      {data.length === 0 ? (
        <p className="mt-4 text-sm text-muted-foreground">{emptyText}</p>
      ) : (
        <div className="mt-4 space-y-3" role="img" aria-label={title}>
          {data.map((item) => {
            const width = maximum === 0 ? 0 : (item.count / maximum) * 100;
            return (
              <div
                key={item.label}
                className="grid grid-cols-[7rem_1fr_3rem] items-center gap-3 text-sm"
              >
                <span className="truncate text-muted-foreground">{item.label}</span>
                <div className="h-3 overflow-hidden rounded-full bg-secondary">
                  <div className="h-full rounded-full bg-primary" style={{ width: `${width}%` }} />
                </div>
                <span className="text-right font-medium text-navy">{item.count}</span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function ResearcherDashboard() {
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [overview, setOverview] = useState<ResearcherOverview | null>(null);
  const [history, setHistory] = useState<ResearchHistoryItem[]>([]);
  const [filters, setFilters] = useState<Filters>(EMPTY_FILTERS);
  const [appliedFilters, setAppliedFilters] = useState<Filters>(EMPTY_FILTERS);
  const [offset, setOffset] = useState(0);
  const [nextOffset, setNextOffset] = useState<number | null>(null);
  const [totalHistory, setTotalHistory] = useState(0);
  const [loading, setLoading] = useState(true);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState("");
  const [historyError, setHistoryError] = useState("");
  const [exportError, setExportError] = useState("");

  useEffect(() => {
    let active = true;
    async function loadDashboard() {
      setLoading(true);
      setError("");
      try {
        const currentUser = await api.me();
        if (currentUser.role !== "researcher" && currentUser.role !== "admin") {
          throw new Error("Your account does not have access to researcher analytics.");
        }
        if (!active) return;
        setUser(currentUser);
        const data = await api.researcherOverview();
        if (!active) return;
        setOverview(data);
      } catch (cause) {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Could not load researcher analytics.");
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

  const loadHistory = useCallback(
    async (nextPageOffset: number, active: () => boolean = () => true) => {
      setHistoryLoading(true);
      setHistoryError("");
      try {
        const result = await api.researcherHistory({
          ...appliedFilters,
          limit: PAGE_SIZE,
          offset: nextPageOffset,
        });
        if (!active()) return;
        setHistory(result.history);
        setOffset(nextPageOffset);
        setNextOffset(result.next_offset);
        setTotalHistory(result.total);
      } catch (cause) {
        if (active()) {
          setHistoryError(
            cause instanceof Error ? cause.message : "Could not load analysis history.",
          );
        }
      } finally {
        if (active()) setHistoryLoading(false);
      }
    },
    [appliedFilters],
  );

  useEffect(() => {
    if (!user) return;
    let active = true;
    void loadHistory(offset, () => active);
    return () => {
      active = false;
    };
  }, [loadHistory, offset, user]);

  async function applyFilters(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setOffset(0);
    setAppliedFilters(filters);
  }

  async function exportCsv() {
    setExporting(true);
    setExportError("");
    try {
      const blob = await api.researcherExport(appliedFilters);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "dermai-research-report.csv";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (cause) {
      setExportError(cause instanceof Error ? cause.message : "Could not export the report.");
    } finally {
      setExporting(false);
    }
  }

  const sidebarRole: UserRole = user?.role ?? "researcher";

  return (
    <DashboardSidebar active="researcher" role={sidebarRole}>
      <div className="space-y-6">
        <header>
          <p className="text-sm font-semibold uppercase tracking-wide text-primary">
            Research workspace
          </p>
          <h1 className="mt-1 font-display text-3xl font-bold text-navy">Researcher Dashboard</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            De-identified summaries of completed patient analyses.
          </p>
        </header>

        {user && <RoleProfileCard user={user} />}

        {error && (
          <p role="alert" className="rounded-lg bg-destructive/10 p-4 text-sm text-destructive">
            {error}
          </p>
        )}

        {loading ? (
          <p role="status" className="card-surface p-6 text-sm text-muted-foreground">
            Loading researcher analytics...
          </p>
        ) : !error && overview ? (
          <>
            <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <article className="card-surface p-5">
                <p className="text-sm text-muted-foreground">Completed patient analyses</p>
                <p className="mt-2 font-display text-3xl font-bold text-navy">
                  {overview.total_completed_analyses.toLocaleString()}
                </p>
              </article>
              <article className="card-surface p-5 sm:col-span-1">
                <p className="text-sm text-muted-foreground">Dataset</p>
                <p className="mt-2 font-display text-xl font-semibold text-navy">
                  {overview.dataset.name}
                </p>
              </article>
              <article className="card-surface p-5 sm:col-span-2">
                <p className="text-sm text-muted-foreground">Research data available</p>
                <p className="mt-2 text-sm font-medium text-navy">
                  {overview.available_research_data.join(" · ")}
                </p>
              </article>
            </section>

            <section className="grid gap-4 lg:grid-cols-2">
              <ResearchBarChart
                title="Prediction category distribution"
                data={overview.category_distribution.map((item) => ({
                  label: item.category,
                  count: item.count,
                }))}
                emptyText="No completed prediction records are available."
              />
              <ResearchBarChart
                title="Daily completed analyses · last 30 days"
                data={overview.daily_activity.map((item) => ({
                  label: item.date,
                  count: item.count,
                }))}
                emptyText="No patient analyses were recorded in this period."
              />
            </section>

            <section className="card-surface p-5">
              <h2 className="font-display text-lg font-semibold text-navy">
                PAD-UFES-20 dataset overview
              </h2>
              <p className="mt-2 text-sm text-muted-foreground">
                The training workflow expects a metadata CSV and an images directory. Local
                availability is checked on this API host; dataset image or patient counts are not
                inferred from the source name.
              </p>
              <ul className="mt-4 grid gap-2 text-sm sm:grid-cols-3">
                {[
                  ["Metadata file", overview.dataset.metadata_file_available],
                  ["Image directory", overview.dataset.image_directory_available],
                  ["Training script", overview.dataset.training_script_available],
                ].map(([label, available]) => (
                  <li
                    key={String(label)}
                    className="rounded-lg bg-secondary/60 px-3 py-2 text-navy"
                  >
                    {label}: {available ? "available" : "not found"}
                  </li>
                ))}
              </ul>
            </section>

            <section className="card-surface p-5">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <h2 className="font-display text-xl font-semibold text-navy">Analysis history</h2>
                  <p className="mt-1 text-sm text-muted-foreground">
                    {totalHistory.toLocaleString()} matching de-identified records, newest first.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn-primary inline-flex items-center gap-2 px-4 py-2"
                  onClick={() => void exportCsv()}
                  disabled={exporting}
                >
                  <Download className="h-4 w-4" />
                  {exporting ? "Preparing CSV..." : "Export CSV"}
                </button>
              </div>
              {exportError && (
                <p role="alert" className="mt-3 text-sm text-destructive">
                  {exportError}
                </p>
              )}
              <form
                onSubmit={(event) => void applyFilters(event)}
                className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-5"
              >
                <label className="text-sm text-muted-foreground">
                  Category
                  <select
                    aria-label="Filter by category"
                    className="input-field mt-1 w-full"
                    value={filters.category}
                    onChange={(event) =>
                      setFilters((current) => ({ ...current, category: event.target.value }))
                    }
                  >
                    <option value="">All categories</option>
                    {overview.category_distribution.map((item) => (
                      <option key={item.category} value={item.category}>
                        {item.category}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="text-sm text-muted-foreground">
                  Search category or date
                  <input
                    aria-label="Search analysis history"
                    className="input-field mt-1 w-full"
                    value={filters.search}
                    onChange={(event) =>
                      setFilters((current) => ({ ...current, search: event.target.value }))
                    }
                    maxLength={100}
                  />
                </label>
                <label className="text-sm text-muted-foreground">
                  From
                  <input
                    aria-label="Analysis date from"
                    type="date"
                    className="input-field mt-1 w-full"
                    value={filters.date_from}
                    onChange={(event) =>
                      setFilters((current) => ({ ...current, date_from: event.target.value }))
                    }
                  />
                </label>
                <label className="text-sm text-muted-foreground">
                  To
                  <input
                    aria-label="Analysis date to"
                    type="date"
                    className="input-field mt-1 w-full"
                    value={filters.date_to}
                    onChange={(event) =>
                      setFilters((current) => ({ ...current, date_to: event.target.value }))
                    }
                  />
                </label>
                <button
                  type="submit"
                  className="btn-outline mt-auto inline-flex items-center justify-center gap-2 px-4 py-2"
                >
                  <Search className="h-4 w-4" />
                  Apply filters
                </button>
              </form>

              {historyError && (
                <p role="alert" className="mt-4 text-sm text-destructive">
                  {historyError}
                </p>
              )}
              {historyLoading ? (
                <p role="status" className="mt-5 text-sm text-muted-foreground">
                  Loading history...
                </p>
              ) : history.length === 0 ? (
                <p className="mt-5 text-sm text-muted-foreground">
                  No analysis records match the selected filters.
                </p>
              ) : (
                <div className="mt-5 overflow-x-auto">
                  <table className="w-full min-w-[600px] text-left text-sm">
                    <thead className="border-b border-border text-muted-foreground">
                      <tr>
                        <th className="px-3 py-3 font-medium">Category</th>
                        <th className="px-3 py-3 font-medium">Confidence</th>
                        <th className="px-3 py-3 font-medium">Model version</th>
                        <th className="px-3 py-3 font-medium">Analysis date</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border">
                      {history.map((item, index) => (
                        <tr key={`${item.created_at}-${index}`}>
                          <td className="px-3 py-3 font-semibold text-navy">{item.category}</td>
                          <td className="px-3 py-3">{Number(item.confidence).toFixed(2)}%</td>
                          <td className="px-3 py-3">{item.model_version}</td>
                          <td className="px-3 py-3 text-muted-foreground">
                            {formatDate(item.created_at)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <div className="mt-4 flex items-center justify-between">
                <button
                  type="button"
                  className="btn-outline px-3 py-2 text-sm"
                  onClick={() => setOffset((current) => Math.max(0, current - PAGE_SIZE))}
                  disabled={historyLoading || offset === 0}
                >
                  Newer
                </button>
                <span className="text-xs text-muted-foreground">
                  {totalHistory === 0 ? 0 : offset + 1}–
                  {Math.min(offset + history.length, totalHistory)} of {totalHistory}
                </span>
                <button
                  type="button"
                  className="btn-outline px-3 py-2 text-sm"
                  onClick={() => nextOffset !== null && setOffset(nextOffset)}
                  disabled={historyLoading || nextOffset === null}
                >
                  Older
                </button>
              </div>
            </section>
          </>
        ) : null}
      </div>
    </DashboardSidebar>
  );
}
