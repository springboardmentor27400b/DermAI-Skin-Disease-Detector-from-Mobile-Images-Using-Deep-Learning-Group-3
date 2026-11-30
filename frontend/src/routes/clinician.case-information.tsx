import { createFileRoute, Link } from "@tanstack/react-router";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { CaseInformationList } from "@/components/CaseInformationList";

export const Route = createFileRoute("/clinician/case-information")({
  component: ClinicianCaseInformationRoute,
});

function ClinicianCaseInformationRoute() {
  return (
    <ProtectedDashboard role="clinician">
      <DashboardSidebar active="clinician" role="clinician">
        <div className="w-full space-y-5 p-4 md:p-6">
          <div>
            <Link
              to="/clinician/dashboard"
              className="text-sm font-medium text-primary hover:underline"
            >
              ← Back to Clinician Dashboard
            </Link>
            <h1 className="mt-3 font-display text-3xl font-bold text-navy">
              Patient Case Information
            </h1>
            <p className="mt-2 text-sm text-muted-foreground">
              View completed analyses, patient details, uploaded images and capture information.
            </p>
          </div>

          <CaseInformationList audience="clinician" view="information" />
        </div>
      </DashboardSidebar>
    </ProtectedDashboard>
  );
}
