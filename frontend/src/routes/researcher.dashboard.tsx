import { createFileRoute } from "@tanstack/react-router";
import { ResearcherDashboard } from "@/components/ResearcherDashboard";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";

export const Route = createFileRoute("/researcher/dashboard")({
  head: () => ({
    meta: [{ title: "Researcher Dashboard — DermAI" }],
  }),
  component: ResearcherDashboardRoute,
});

function ResearcherDashboardRoute() {
  return (
    <ProtectedDashboard role="researcher">
      <ResearcherDashboard />
    </ProtectedDashboard>
  );
}
