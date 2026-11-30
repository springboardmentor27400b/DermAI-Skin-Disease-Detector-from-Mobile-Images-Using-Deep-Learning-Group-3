import { createFileRoute, Link } from "@tanstack/react-router";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { CaseInformationList } from "@/components/CaseInformationList";

export const Route = createFileRoute("/admin/case-information")({
  component: AdminCaseInformationRoute,
});

function AdminCaseInformationRoute() {
  return (
    <ProtectedDashboard role="admin">
      <DashboardSidebar active="admin" role="admin">
        <div className="w-full space-y-5 p-4 md:p-6">
          <div>
            <Link
              to="/admin/dashboard"
              className="text-sm font-medium text-primary hover:underline"
            >
              ← Back to Admin Dashboard
            </Link>
            <h1 className="mt-3 font-display text-3xl font-bold text-navy">
              Patient Case Information
            </h1>
            <p className="mt-2 text-sm text-muted-foreground">
              View completed analyses, patient details, uploaded images and capture information.
            </p>
          </div>
          <CaseInformationList audience="admin" view="information" />
        </div>
      </DashboardSidebar>
    </ProtectedDashboard>
  );
}
