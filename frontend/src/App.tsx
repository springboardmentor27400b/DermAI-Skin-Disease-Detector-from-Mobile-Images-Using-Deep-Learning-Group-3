import React, { useState, useEffect, useCallback } from 'react';
import { Navbar, getPermittedNavItems, getSidebarNavItems } from './components/Navbar';
import { LandingSection } from './components/LandingSection';
import { DashboardSection } from './components/DashboardSection';
import { ImageComparisonSection } from './components/ImageComparisonSection';
import { UploadSection } from './components/UploadSection';
import { ResultsSection } from './components/ResultsSection';
import { ProfileSection } from './components/ProfileSection';
import { DatabaseSection } from './components/DatabaseSection';
import { ModelCenterSection } from './components/ModelCenterSection';
import { AdminSection } from './components/AdminSection';
import { CaseHistorySection } from './components/CaseHistorySection';
import { PatientsSection } from './components/PatientsSection';
import { ReportsSection } from './components/ReportsSection';
import { AuthModal } from './components/AuthModal';
import { NotificationCenter } from './components/NotificationCenter';
import { ClinicianConsultationsSection } from './components/ClinicianConsultationsSection';
import { WorkspaceSidebar, SidebarItem } from './components/WorkspaceSidebar';
import {
  User,
  SkinCase,
  ModelStatus,
  NotificationItem,
  fetchHealth,
  fetchDbHealth,
  fetchCases,
  fetchCurrentUser,
  fetchModelStatus,
  fetchNotifications,
  markNotificationRead,
  logoutUser,
} from './api';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('landing');
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('dermai_theme');
    return saved === 'light' || saved === 'dark' ? saved : 'dark';
  });

  const [currentUser, setCurrentUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState<boolean>(false);
  const [isAuthOpen, setIsAuthOpen] = useState<boolean>(false);
  const [authPortal, setAuthPortal] = useState<'patient' | 'clinician' | 'admin' | 'research'>('patient');
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login');
  const [selectedCaseId, setSelectedCaseId] = useState<string | number | null>(null);

  // Live Telemetry
  const [backendHealthy, setBackendHealthy] = useState<boolean>(false);
  const [dbHealthy, setDbHealthy] = useState<boolean>(false);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [cases, setCases] = useState<SkinCase[]>([]);
  const [notifications, setNotifications] = useState<NotificationItem[]>([]);
  const [unreadNotifications, setUnreadNotifications] = useState<number>(0);

  // Apply visual theme & unified workspace styling
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('dermai_theme', theme);
  }, [theme]);

  // Restore session on startup
  useEffect(() => {
    fetchCurrentUser()
      .then((user) => setCurrentUser(user))
      .catch(() => setCurrentUser(null))
      .finally(() => setAuthChecked(true));
  }, []);

  const loadData = useCallback(async () => {
    try {
      const [hRes, dbRes, modelRes, casesRes, notifRes] = await Promise.allSettled([
        fetchHealth(),
        fetchDbHealth(),
        fetchModelStatus(),
        currentUser ? fetchCases() : Promise.resolve([] as SkinCase[]),
        currentUser ? fetchNotifications(false, 50) : Promise.resolve({ notifications: [], unread_count: 0, total_count: 0 }),
      ]);

      setBackendHealthy(hRes.status === 'fulfilled');
      setDbHealthy(dbRes.status === 'fulfilled');

      if (modelRes.status === 'fulfilled') setModelStatus(modelRes.value);

      if (casesRes.status === 'fulfilled') {
        const fetchedCases = casesRes.value;
        setCases(fetchedCases);
        setSelectedCaseId((prev) => {
          if (fetchedCases.length === 0) return null;
          if (prev && fetchedCases.some((c) => c.case_id === prev || c.id === prev)) return prev;
          return fetchedCases[0].case_id || fetchedCases[0].id;
        });
      }

      if (notifRes.status === 'fulfilled') {
        setNotifications(notifRes.value.notifications || []);
        setUnreadNotifications(notifRes.value.unread_count || 0);
      }
    } catch (err) {
      console.warn('Telemetry poll:', err);
    }
  }, [currentUser]);

  useEffect(() => {
    if (!authChecked) return;
    loadData();
    const interval = setInterval(loadData, 20000);
    return () => clearInterval(interval);
  }, [authChecked, loadData]);

  // Ensure activeTab remains permitted for the current role (no admin approval lock)
  useEffect(() => {
    if (!authChecked) return;
    const role = currentUser?.role || null;
    const permittedIds = new Set(getPermittedNavItems(role).map((i) => i.id));

    if (role) {
      permittedIds.add('landing');
      permittedIds.add('dashboard');
      permittedIds.add('profile');
      permittedIds.add('notifications');
      permittedIds.add('results');

      if (role === 'patient') {
        permittedIds.add('history');
        permittedIds.add('upload');
        permittedIds.add('compare');
        permittedIds.add('reports');
        permittedIds.add('consultations');
        permittedIds.add('patient_clinician');
        permittedIds.add('patient_messages');
        permittedIds.add('patient_followups');
      }
      if (role === 'dermatologist') {
        permittedIds.add('cases');
        permittedIds.add('history');
        permittedIds.add('patients');
        permittedIds.add('upload');
        permittedIds.add('reports');
        permittedIds.add('consultations');
        permittedIds.add('clinician_requests');
        permittedIds.add('clinician_patient_cases');
        permittedIds.add('clinician_assigned_patients');
        permittedIds.add('clinician_messages');
        permittedIds.add('clinician_followups');
      }
      if (role === 'researcher' || role === 'ml_engineer') {
        permittedIds.add('dataset');
        permittedIds.add('evaluation');
        permittedIds.add('model_center');
        permittedIds.add('reports');
      }
      if (role === 'admin') {
        permittedIds.add('admin_overview');
        permittedIds.add('admin_users');
        permittedIds.add('admin_patients');
        permittedIds.add('admin_clinicians');
        permittedIds.add('admin_researchers');
        permittedIds.add('admin_ml_engineers');
        permittedIds.add('admin_analyses');
        permittedIds.add('admin_consultations');
        permittedIds.add('admin_analytics');
        permittedIds.add('admin_health');
        permittedIds.add('database');
        permittedIds.add('model_center');
        permittedIds.add('audit_logs');
        permittedIds.add('patients');
        permittedIds.add('cases');
      }
    }

    if (!permittedIds.has(activeTab as any)) {
      setActiveTab(role ? 'dashboard' : 'landing');
    }
  }, [authChecked, currentUser, activeTab]);

  const handleLogout = async () => {
    await logoutUser();
    setCurrentUser(null);
    setCases([]);
    setNotifications([]);
    setUnreadNotifications(0);
    setSelectedCaseId(null);
    setActiveTab('landing');
  };

  const handleMarkNotificationRead = async (notificationId: string) => {
    try {
      await markNotificationRead(notificationId);
      loadData();
    } catch {
      // Ignore transient mark-read failure
    }
  };

  const handleAuthSuccess = (user: User) => {
    setCurrentUser(user);
    setCases([]);
    setSelectedCaseId(null);
    setActiveTab('dashboard');
  };

  const handleCaseCreated = (caseId: string | number) => {
    setSelectedCaseId(caseId);
    loadData();
    setActiveTab('results');
  };

  const handleSelectCase = (caseId: string | number) => {
    setSelectedCaseId(caseId);
    setActiveTab('results');
  };

  const openAuthModal = (
    portal: 'patient' | 'clinician' | 'admin' | 'research' = 'patient',
    mode: 'login' | 'register' = 'login'
  ) => {
    setAuthPortal(portal);
    setAuthMode(mode);
    setIsAuthOpen(true);
  };

  const handleSelectTab = (tab: string) => {
    if (!currentUser && tab !== 'landing') {
      openAuthModal('patient', 'login');
      return;
    }
    setActiveTab(tab);
  };

  const sidebarItems: SidebarItem[] = getSidebarNavItems(
    currentUser?.role
  ).map((item) => ({
    id: item.id,
    label: item.label,
    icon: item.icon,
  }));

  const showWorkspaceSidebar = !!currentUser && activeTab !== 'landing';

  return (
    <div className="app-root-layout">

      <Navbar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        user={currentUser}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
        onOpenAuth={openAuthModal}
        onLogout={handleLogout}
      />

      <main className="content-surface-wrapper">
        <div
          className={
            showWorkspaceSidebar
              ? 'max-w-[1440px] mx-auto px-4 sm:px-6 pt-4 pb-12 flex flex-col lg:flex-row gap-6 items-start'
              : ''
          }
        >
          {showWorkspaceSidebar && currentUser && (
            <WorkspaceSidebar
              currentUser={currentUser}
              items={sidebarItems}
              activeTab={activeTab}
              onSelectTab={(tab) => setActiveTab(tab)}
              unreadNotifications={unreadNotifications}
              onLogout={handleLogout}
            />
          )}

          <div className={showWorkspaceSidebar ? 'flex-1 min-w-0 w-full' : 'w-full'}>
            {activeTab === 'landing' && (
              <LandingSection
                onGetStarted={() => {
                  if (currentUser) setActiveTab('dashboard');
                  else openAuthModal('patient', 'register');
                }}
                onLoginClick={() => openAuthModal('patient', 'login')}
                onRegisterClick={() => openAuthModal('patient', 'register')}
              />
            )}

            {activeTab === 'dashboard' && (
              <DashboardSection
                cases={cases}
                currentUser={currentUser}
                modelStatus={modelStatus}
                backendHealthy={backendHealthy}
                dbHealthy={dbHealthy}
                notifications={notifications}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onSelectCase={handleSelectCase}
              />
            )}

            {activeTab === 'compare' && currentUser && (
              <ImageComparisonSection
                onSelectCase={(c) => {
                  handleSelectCase(c.case_id);
                }}
              />
            )}

            {activeTab === 'upload' && (
              <UploadSection
                currentUser={currentUser}
                onCaseCreated={handleCaseCreated}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onOpenAuth={() => setIsAuthOpen(true)}
              />
            )}

            {activeTab === 'results' && (
              <ResultsSection
                cases={cases}
                selectedCaseId={selectedCaseId}
                onSelectCase={handleSelectCase}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onRefreshCases={loadData}
                currentUser={currentUser}
              />
            )}

            {(activeTab === 'consultations' ||
              activeTab === 'patient_clinician' ||
              activeTab === 'patient_messages' ||
              activeTab === 'patient_followups' ||
              activeTab === 'clinician_requests' ||
              activeTab === 'clinician_patient_cases' ||
              activeTab === 'clinician_assigned_patients' ||
              activeTab === 'clinician_messages' ||
              activeTab === 'clinician_followups') && (
              <ClinicianConsultationsSection
                currentUser={currentUser}
                initialModule={
                  activeTab === 'patient_clinician'
                    ? 'my_clinician'
                    : activeTab === 'patient_messages' || activeTab === 'clinician_messages'
                    ? 'messages'
                    : activeTab === 'patient_followups' || activeTab === 'clinician_followups'
                    ? 'followups'
                    : activeTab === 'clinician_requests'
                    ? 'patient_requests'
                    : activeTab === 'clinician_patient_cases'
                    ? 'patient_cases'
                    : activeTab === 'clinician_assigned_patients'
                    ? 'assigned_patients'
                    : 'consultations'
                }
                onSelectCase={handleSelectCase}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onRefreshCases={loadData}
              />
            )}

            {activeTab === 'notifications' && (
              <NotificationCenter
                notifications={notifications}
                unreadCount={unreadNotifications}
                onRefresh={loadData}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onSelectCase={handleSelectCase}
              />
            )}

            {activeTab === 'profile' && (
              <ProfileSection
                currentUser={currentUser}
                theme={theme}
                setTheme={setTheme}
                onLogout={handleLogout}
                onOpenAuth={() => setIsAuthOpen(true)}
                modelStatus={modelStatus}
                onRefreshModelStatus={loadData}
                dbHealthy={dbHealthy}
              />
            )}

            {(activeTab === 'history' || activeTab === 'cases') && (
              <CaseHistorySection
                cases={cases}
                currentUser={currentUser}
                onRefresh={loadData}
                onNavigate={(tab: string) => setActiveTab(tab)}
                onSelectCase={handleSelectCase}
              />
            )}

            {activeTab === 'patients' && (
              <PatientsSection onSelectCase={handleSelectCase} />
            )}

            {activeTab === 'reports' && (
              <ReportsSection cases={cases} onNavigate={(tab: string) => setActiveTab(tab)} />
            )}

            {activeTab === 'database' && <DatabaseSection />}

            {(activeTab === 'model_center' || activeTab === 'dataset' || activeTab === 'evaluation') && (
              <ModelCenterSection
                initialView={
                  activeTab === 'dataset'
                    ? 'dataset'
                    : activeTab === 'evaluation'
                    ? 'evaluation'
                    : 'models'
                }
                canTrain={
                  currentUser?.role === 'ml_engineer' ||
                  currentUser?.role === 'researcher' ||
                  currentUser?.role === 'admin'
                }
              />
            )}

            {(activeTab === 'admin_overview' ||
              activeTab === 'admin_users' ||
              activeTab === 'audit_logs' ||
              activeTab === 'admin_logs' ||
              activeTab === 'admin_patients' ||
              activeTab === 'admin_clinicians' ||
              activeTab === 'admin_researchers' ||
              activeTab === 'admin_ml_engineers' ||
              activeTab === 'admin_analyses' ||
              activeTab === 'admin_consultations' ||
              activeTab === 'admin_analytics' ||
              activeTab === 'admin_health') && (
              <AdminSection
                initialTab={
                  activeTab === 'audit_logs' || activeTab === 'admin_logs'
                    ? 'audit'
                    : activeTab === 'admin_patients'
                    ? 'patients'
                    : activeTab === 'admin_clinicians'
                    ? 'clinicians'
                    : activeTab === 'admin_researchers'
                    ? 'researchers'
                    : activeTab === 'admin_ml_engineers'
                    ? 'ml_engineers'
                    : activeTab === 'admin_analyses'
                    ? 'analyses'
                    : activeTab === 'admin_consultations'
                    ? 'consultations'
                    : activeTab === 'admin_analytics' || activeTab === 'admin_overview'
                    ? 'analytics'
                    : activeTab === 'admin_health'
                    ? 'health'
                    : 'users'
                }
              />
            )}
          </div>
        </div>
      </main>

      <AuthModal
        isOpen={isAuthOpen}
        onClose={() => setIsAuthOpen(false)}
        onAuthSuccess={handleAuthSuccess}
        initialPortal={authPortal}
        initialMode={authMode}
      />
    </div>
  );
};
