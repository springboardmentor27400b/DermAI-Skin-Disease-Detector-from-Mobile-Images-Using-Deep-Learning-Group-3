import React, { lazy, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';

import './style.css';
import './roles.css';

import { AuthProvider, useAuth } from './context/AuthContext';
import { getRoleDashboardPath } from './api';

import LandingPage        from './pages/LandingPage';
import RolePortalPage     from './pages/RolePortalPage';
import RoleLoginPage      from './pages/RoleLoginPage';

// Role Dashboards
import PatientDashboard   from './pages/PatientDashboard';
import ClinicianDashboard from './pages/ClinicianDashboard';
import ResearcherDashboard from './pages/ResearcherDashboard';
import MLEngineerDashboard from './pages/MLEngineerDashboard';
import AdminDashboard     from './pages/AdminDashboard';


// Sub-pages
import NewAnalysisPage    from './pages/NewAnalysisPage';
import CasesPage          from './pages/CasesPage';
import HistoryPage        from './pages/HistoryPage';
import ProfilePage        from './pages/ProfilePage';
import SettingsPage       from './pages/SettingsPage';
import NotFoundPage       from './pages/NotFoundPage';

// RBAC Guard
import RequireRole        from './components/RequireRole';

const AdvancedAnalytics = lazy(() => import('./pages/AdvancedAnalytics'));

/* ---- Dynamic Redirect to User's Authorized Role Dashboard ---- */
function DashboardRedirect() {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <span className="spinner" style={{ width: 32, height: 32, borderWidth: 3 }} />
      </div>
    );
  }
  if (!user) return <Navigate to="/login" replace />;
  return <Navigate to={getRoleDashboardPath(user.role)} replace />;
}

/* ---- Complete DermAI Multi-Role Routes ------------------- */
function AppRoutes() {
  return (
    <Routes>
      {/* Public Landing & Role Portals */}
      <Route path="/" element={<LandingPage />} />
      <Route path="/login" element={<RolePortalPage />} />
      <Route path="/login/:roleSlug" element={<RoleLoginPage />} />
      <Route path="/auth" element={<Navigate to="/login" replace />} />

      {/* 1. Patient / General User Workspace */}
      <Route
        path="/patient/dashboard"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <PatientDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/patient/cases"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <CasesPage />
          </RequireRole>
        }
      />
      <Route
        path="/patient/new-analysis"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <NewAnalysisPage />
          </RequireRole>
        }
      />
      <Route
        path="/patient/history"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <HistoryPage />
          </RequireRole>
        }
      />
      <Route
        path="/patient/profile"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <ProfilePage />
          </RequireRole>
        }
      />
      <Route
        path="/patient/settings"
        element={
          <RequireRole allowedRoles={['patient', 'admin']}>
            <SettingsPage />
          </RequireRole>
        }
      />

      {/* Patient Legacy / Nested Route Redirects */}
      <Route path="/patient/dashboard/new" element={<Navigate to="/patient/new-analysis" replace />} />
      <Route path="/patient/dashboard/cases" element={<Navigate to="/patient/cases" replace />} />
      <Route path="/patient/dashboard/history" element={<Navigate to="/patient/history" replace />} />
      <Route path="/patient/dashboard/profile" element={<Navigate to="/patient/profile" replace />} />
      <Route path="/patient/dashboard/settings" element={<Navigate to="/patient/settings" replace />} />

      {/* 2. Dermatologist / Clinician Workspace */}
      <Route
        path="/clinician/dashboard"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <ClinicianDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/clinician/cases"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <ClinicianDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/clinician/review-queue"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <ClinicianDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/clinician/history"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <ClinicianDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/clinician/profile"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <ProfilePage />
          </RequireRole>
        }
      />
      <Route
        path="/clinician/settings"
        element={
          <RequireRole allowedRoles={['clinician', 'admin']}>
            <SettingsPage />
          </RequireRole>
        }
      />

      {/* 3. Medical Researcher Workspace */}
      <Route
        path="/researcher/dashboard"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <ResearcherDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/researcher/datasets"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <ResearcherDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/researcher/cases"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <ResearcherDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/researcher/exports"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <ResearcherDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/researcher/profile"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <ProfilePage />
          </RequireRole>
        }
      />
      <Route
        path="/researcher/settings"
        element={
          <RequireRole allowedRoles={['researcher', 'admin']}>
            <SettingsPage />
          </RequireRole>
        }
      />

      {/* 4. Data Scientist / ML Engineer Workspace */}
      <Route
        path="/ml-engineer/dashboard"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <MLEngineerDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/pipeline"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <MLEngineerDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/datasets"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <MLEngineerDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/experiments"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <MLEngineerDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/evaluation"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <MLEngineerDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/profile"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <ProfilePage />
          </RequireRole>
        }
      />
      <Route
        path="/ml-engineer/settings"
        element={
          <RequireRole allowedRoles={['ml_engineer', 'admin']}>
            <SettingsPage />
          </RequireRole>
        }
      />

      {/* 5. Administrator Workspace */}
      <Route
        path="/admin/analytics"
        element={
          <RequireRole allowedRoles={['admin']}>
            <Suspense fallback={<div style={{ padding: 24 }}>Loading Advanced Analytics...</div>}>
              <AdvancedAnalytics />
            </Suspense>
          </RequireRole>
        }
      />

      <Route
        path="/admin/dashboard"
        element={
          <RequireRole allowedRoles={['admin']}>
            <AdminDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/admin/users"
        element={
          <RequireRole allowedRoles={['admin']}>
            <AdminDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/admin/cases"
        element={
          <RequireRole allowedRoles={['admin']}>
            <AdminDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/admin/audit-logs"
        element={
          <RequireRole allowedRoles={['admin']}>
            <AdminDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/admin/storage"
        element={
          <RequireRole allowedRoles={['admin']}>
            <AdminDashboard />
          </RequireRole>
        }
      />
      <Route
        path="/admin/profile"
        element={
          <RequireRole allowedRoles={['admin']}>
            <ProfilePage />
          </RequireRole>
        }
      />
      <Route
        path="/admin/settings"
        element={
          <RequireRole allowedRoles={['admin']}>
            <SettingsPage />
          </RequireRole>
        }
      />

      {/* Legacy / Universal Dashboard Redirects */}
      <Route path="/dashboard" element={<DashboardRedirect />} />
      <Route path="/dashboard/*" element={<DashboardRedirect />} />

      {/* 404 Catch-All */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}

/* ---- Mount Root ----------------------------------------- */
createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  </React.StrictMode>
);
