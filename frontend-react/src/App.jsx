import { useCallback, useEffect, useState } from 'react'
import Navbar from './components/Navbar'
import AuthView from './components/AuthView'
import DashboardOverview from './components/DashboardOverview'
import CaseManagement from './components/CaseManagement'
import ImagePreprocessing from './components/ImagePreprocessing'
import ClinicianDashboard from './components/dashboards/ClinicianDashboard'
import ResearcherDashboard from './components/dashboards/ResearcherDashboard'
import DataScientistDashboard from './components/dashboards/DataScientistDashboard'
import AdminDashboard from './components/dashboards/AdminDashboard'
import ProfileView from './components/ProfileView'
import Footer from './components/Footer'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function App() {
  const [backend, setBackend] = useState('Checking...')
  const [user, setUser] = useState(() => localStorage.getItem('dermai_email') || '')
  const [token, setToken] = useState(() => localStorage.getItem('dermai_token') || '')
  const [currentUser, setCurrentUser] = useState(null)
  const [activeTab, setActiveTab] = useState('dashboard') // 'dashboard' | 'pipeline' | 'profile'
  const [showNewCaseForm, setShowNewCaseForm] = useState(false)

  // Cases state (for Patient role)
  const [cases, setCases] = useState([])
  const [casesLoading, setCasesLoading] = useState(false)
  const [casesError, setCasesError] = useState('')

  // Active session preprocessed image name
  const [activeSessionImage, setActiveSessionImage] = useState('')

  // Health check
  const checkBackend = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/api/v1/health`)
      setBackend(response.ok ? 'Online' : 'Offline')
    } catch {
      setBackend('Offline')
    }
  }, [])

  // Logout
  const logout = useCallback(async (allSessions = false) => {
    // Only trigger all_sessions if explicitly passed boolean true (prevent DOM events from triggering it)
    const isAllSessions = allSessions === true
    const activeToken = token || localStorage.getItem('dermai_token')
    if (activeToken) {
      try {
        const queryParam = isAllSessions ? '?all_sessions=true' : ''
        const res = await fetch(`${API_URL}/api/v1/auth/logout${queryParam}`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${activeToken}`,
            Accept: 'application/json',
          },
        })
        if (!res.ok) {
          console.warn(`Server-side logout returned HTTP ${res.status}. Proceeding with local state clear.`)
        }
      } catch (err) {
        console.warn('Backend unavailable during logout; local session state cleared.', err)
      }
    }
    localStorage.removeItem('dermai_token')
    localStorage.removeItem('dermai_email')
    setToken('')
    setUser('')
    setCurrentUser(null)
    setCases([])
    setCasesError('')
    setActiveSessionImage('')
    setActiveTab('dashboard')
  }, [token])

  // Fetch Current User Profile from /api/v1/auth/me
  const fetchCurrentUser = useCallback(async (activeToken = token) => {
    const bearer = activeToken || token
    if (!bearer) {
      setCurrentUser(null)
      return null
    }

    try {
      const res = await fetch(`${API_URL}/api/v1/auth/me`, {
        headers: {
          Authorization: `Bearer ${bearer}`,
          Accept: 'application/json',
        },
      })

      if (res.status === 401) {
        logout()
        return null
      }

      if (res.status === 403) {
        const d = await res.json().catch(() => ({}))
        setCasesError(d.detail || 'Your account is deactivated. Please contact an administrator.')
        return null
      }

      if (!res.ok) {
        return null
      }

      const data = await res.json()
      setCurrentUser(data)
      setUser(data.email)
      return data
    } catch {
      return null
    }
  }, [token, logout])

  // Fetch Cases (strictly for Patient role)
  const fetchCases = useCallback(async (activeToken = token) => {
    const bearer = activeToken || token
    if (!bearer) return

    setCasesLoading(true)
    setCasesError('')
    try {
      const response = await fetch(`${API_URL}/api/v1/cases`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${bearer}`,
          Accept: 'application/json',
        },
      })

      if (response.status === 401) {
        logout()
        return
      }

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to fetch consultation cases.')
      }

      setCases(Array.isArray(data) ? data : [])
    } catch (err) {
      setCasesError(err.message || 'Could not connect to the backend server to fetch cases.')
    } finally {
      setCasesLoading(false)
    }
  }, [token, logout])

  // Create Case
  async function handleCreateCase(payload) {
    if (!token) throw new Error('You must be signed in to create a case.')

    const response = await fetch(`${API_URL}/api/v1/cases`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
        Accept: 'application/json',
      },
      body: JSON.stringify(payload),
    })

    if (response.status === 401) {
      logout()
      throw new Error('Your session has expired. Please sign in again.')
    }

    const data = await response.json()
    if (!response.ok) {
      throw new Error(data.detail || 'Failed to create case.')
    }

    await fetchCases(token)
    return data
  }

  // Delete Case
  async function handleDeleteCase(caseId) {
    if (!token) throw new Error('You must be signed in to delete a case.')

    const response = await fetch(`${API_URL}/api/v1/cases/${caseId}`, {
      method: 'DELETE',
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: 'application/json',
      },
    })

    if (response.status === 401) {
      logout()
      throw new Error('Your session has expired. Please sign in again.')
    }

    if (!response.ok && response.status !== 204) {
      const data = await response.json().catch(() => ({}))
      throw new Error(data.detail || 'Failed to delete case.')
    }

    await fetchCases(token)
  }

  // Update Case (title, status, notes, anatomical site, demographics)
  async function handleUpdateCase(caseId, payload) {
    if (!token) throw new Error('You must be signed in to update a case.')

    const response = await fetch(`${API_URL}/api/v1/cases/${caseId}`, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
        Accept: 'application/json',
      },
      body: JSON.stringify(payload),
    })

    if (response.status === 401) {
      logout()
      throw new Error('Your session has expired. Please sign in again.')
    }

    const data = await response.json()
    if (!response.ok) {
      throw new Error(data.detail || 'Failed to update case.')
    }

    await fetchCases(token)
    return data
  }

  // Handle successful login
  const handleLoginSuccess = useCallback(async (userEmail, authToken) => {
    localStorage.setItem('dermai_email', userEmail)
    localStorage.setItem('dermai_token', authToken)
    setUser(userEmail)
    setToken(authToken)
    setActiveTab('dashboard')
    const userProfile = await fetchCurrentUser(authToken)
    if (userProfile && (userProfile.role === 'patient' || !userProfile.role)) {
      fetchCases(authToken)
    }
  }, [fetchCurrentUser, fetchCases])

  // Handle OAuth callback authorization code in URL (No JWT or credentials in URL)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const authCode = params.get('code')

    if (authCode) {
      // Clear code from URL immediately to prevent reuse or exposure in history
      window.history.replaceState({}, document.title, window.location.pathname)

      async function exchangeCode() {
        try {
          const res = await fetch(`${API_URL}/api/v1/auth/oauth/exchange`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Accept: 'application/json',
            },
            body: JSON.stringify({ code: authCode }),
          })

          const data = await res.json()
          if (!res.ok) {
            console.error('OAuth code exchange failed:', data.detail)
            return
          }

          const accessToken = data.access_token
          if (accessToken) {
            const profileRes = await fetch(`${API_URL}/api/v1/auth/me`, {
              headers: { Authorization: `Bearer ${accessToken}` },
            })
            if (profileRes.ok) {
              const profile = await profileRes.json()
              handleLoginSuccess(profile.email, accessToken)
            } else {
              handleLoginSuccess('', accessToken)
            }
          }
        } catch (err) {
          console.error('OAuth exchange error:', err)
        }
      }

      exchangeCode()
    }
  }, [handleLoginSuccess])

  // Navigate Tab with optional new case form trigger
  function handleNavigateTab(tabName, triggerNewCase = false) {
    setActiveTab(tabName)
    if (triggerNewCase) {
      setShowNewCaseForm(true)
    }
  }

  // Initial backend health check
  useEffect(() => {
    Promise.resolve().then(() => {
      checkBackend()
    })
    const interval = setInterval(checkBackend, 30000)
    return () => clearInterval(interval)
  }, [checkBackend])

  // On mount or token change, load current user
  useEffect(() => {
    if (token) {
      Promise.resolve().then(async () => {
        const u = await fetchCurrentUser(token)
        if (u && (u.role === 'patient' || !u.role)) {
          fetchCases(token)
        }
      })
    }
  }, [token, fetchCurrentUser, fetchCases])

  const userRole = currentUser?.role || 'patient'

  return (
    <div className="app-layout">
      {/* Top Navigation */}
      <Navbar
        backend={backend}
        onRetryBackend={checkBackend}
        user={user}
        currentUser={currentUser}
        onLogout={logout}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        token={token}
        apiUrl={API_URL}
      />

      <main className="app-main-content">
        {!token ? (
          /* Authentication Screen */
          <AuthView
            backend={backend}
            onLoginSuccess={handleLoginSuccess}
            apiUrl={API_URL}
          />
        ) : (
          /* Authenticated Dashboard Workspace */
          <div className="dashboard-content-wrapper">
            {/* View: PROFILE & SECURITY */}
            {activeTab === 'profile' && (
              <ProfileView
                currentUser={currentUser}
                token={token}
                apiUrl={API_URL}
                onRefreshUser={() => fetchCurrentUser(token)}
                onLogout={logout}
              />
            )}

            {/* View: IMAGE PREPROCESSING PIPELINE */}
            {activeTab === 'pipeline' && (
              <ImagePreprocessing
                apiUrl={API_URL}
                token={token}
                onImagePreprocessed={filename => setActiveSessionImage(filename)}
              />
            )}

            {/* View: ROLE-BASED DASHBOARD */}
            {activeTab === 'dashboard' && (
              <>
                {/* 1. Clinician / Dermatologist Dashboard */}
                {userRole === 'clinician' && (
                  <ClinicianDashboard
                    currentUser={currentUser}
                    token={token}
                    apiUrl={API_URL}
                    onRefreshUser={() => fetchCurrentUser(token)}
                    onLogout={logout}
                  />
                )}

                {/* 2. Medical Researcher Dashboard */}
                {userRole === 'researcher' && (
                  <ResearcherDashboard
                    currentUser={currentUser}
                    token={token}
                    apiUrl={API_URL}
                    onLogout={logout}
                  />
                )}

                {/* 3. Data Scientist / ML Engineer Dashboard */}
                {userRole === 'data_scientist' && (
                  <DataScientistDashboard
                    currentUser={currentUser}
                    token={token}
                    apiUrl={API_URL}
                    onNavigateTab={handleNavigateTab}
                    onLogout={logout}
                  />
                )}

                {/* 4. System Administrator Dashboard */}
                {userRole === 'admin' && (
                  <AdminDashboard
                    currentUser={currentUser}
                    token={token}
                    apiUrl={API_URL}
                    onLogout={logout}
                  />
                )}

                {/* 5. Patient / Standard User Dashboard */}
                {userRole === 'patient' && (
                  <>
                    <DashboardOverview
                      user={user}
                      cases={cases}
                      activeSessionImage={activeSessionImage}
                      backend={backend}
                      onNavigateTab={handleNavigateTab}
                    />

                    <div className="tab-view-container">
                      <CaseManagement
                        cases={cases}
                        loading={casesLoading}
                        error={casesError}
                        onRefresh={() => fetchCases(token)}
                        onCreateCase={handleCreateCase}
                        onDeleteCase={handleDeleteCase}
                        onUpdateCase={handleUpdateCase}
                        backend={backend}
                        activeSessionImage={activeSessionImage}
                        showCreateFormByDefault={showNewCaseForm}
                        onResetCreateFormTrigger={() => setShowNewCaseForm(false)}
                        apiUrl={API_URL}
                        token={token}
                        onLogout={logout}
                      />
                    </div>
                  </>
                )}
              </>
            )}
          </div>
        )}
      </main>

      {/* Persistent Academic Footer */}
      <Footer />
    </div>
  )
}

export default App
