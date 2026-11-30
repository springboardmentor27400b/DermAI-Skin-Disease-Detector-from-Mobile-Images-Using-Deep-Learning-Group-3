import { createFileRoute } from "@tanstack/react-router";
import { MLEngineerDashboard } from "@/components/MLEngineerDashboard";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";

export const Route = createFileRoute("/ml-engineer/dashboard")({
  head: () => ({
    meta: [{ title: "ML Engineer Dashboard — DermAI" }],
  }),
  component: MLEngineerDashboardRoute,
});

function MLEngineerDashboardRoute() {
  return (
    <ProtectedDashboard role="ml_engineer">
      <MLEngineerDashboard />
    </ProtectedDashboard>
  );
}
