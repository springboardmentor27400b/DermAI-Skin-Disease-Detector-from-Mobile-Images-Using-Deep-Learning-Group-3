import { createFileRoute } from "@tanstack/react-router";

import { CaseInformationList } from "@/components/CaseInformationList";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { SiteLayout } from "@/components/SiteLayout";

export const Route = createFileRoute("/my-cases")({
  head: () => ({
    meta: [
      { title: "My Cases - DermAI" },
      {
        name: "description",
        content: "View your skin lesion cases and analysis results.",
      },
    ],
  }),
  component: MyCasesRoute,
});

function MyCasesRoute() {
  return (
    <ProtectedDashboard role="patient">
      <SiteLayout>
        <DashboardSidebar active="my-cases" role="patient">
          <main className="w-full p-4 md:p-6">
            <div className="mb-6">
              <h1 className="font-display text-2xl font-bold text-navy">
                My Cases
              </h1>
              <p className="mt-2 text-sm text-muted-foreground">
                View your submitted cases, images, analysis results and clinical assessments.
              </p>
            </div>

            <CaseInformationList audience="patient" />
          </main>
        </DashboardSidebar>
      </SiteLayout>
    </ProtectedDashboard>
  );
}
