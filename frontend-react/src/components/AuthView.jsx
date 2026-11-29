import { useState, useEffect } from 'react'
import {
  LogoIcon,
  EyeIcon,
  EyeOffIcon,
  Spinner,
  AlertCircleIcon,
  CheckCircleIcon,
  InfoIcon,
  GoogleIcon,
} from './Icons'

export default function AuthView({
  backend,
  onLoginSuccess,
  apiUrl,
}) {
  // Modes: 'login' | 'register' | 'forgot' | 'reset'
  const [mode, setMode] = useState('login')

  // Form fields
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [resetToken, setResetToken] = useState('')

  // Registration Role & Profile Fields
  const [registerRole, setRegisterRole] = useState('patient') // 'patient' | 'clinician' | 'researcher'
  const [fullName, setFullName] = useState('')
  const [licenseNumber, setLicenseNumber] = useState('')
  const [specialization, setSpecialization] = useState('')
  const [hospitalAffiliation, setHospitalAffiliation] = useState('')
  const [institution, setInstitution] = useState('')
  const [researchFocus, setResearchFocus] = useState('')

  // UI state
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirmPassword, setShowConfirmPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  // Forgot password response details
  const [forgotResponse, setForgotResponse] = useState(null)

  // Check for OAuth error in URL on mount
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const oauthError = params.get('oauth_error') || params.get('error')
    if (oauthError) {
      setError(decodeURIComponent(oauthError))
      window.history.replaceState({}, document.title, window.location.pathname)
    }
  }, [])

  function handleGoogleSignIn() {
    setError('')
    window.location.href = `${apiUrl}/api/v1/auth/oauth/google/authorize`
  }

  function switchMode(newMode) {
    setMode(newMode)
    setError('')
    setMessage('')
    setForgotResponse(null)
    setPassword('')
    setConfirmPassword('')
  }

  // Handle Login
  async function handleLogin(e) {
    e.preventDefault()
    setError('')
    setMessage('')

    const trimmedEmail = email.trim().toLowerCase()
    if (!trimmedEmail || !password) {
      setError('Please enter your email and password.')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(`${apiUrl}/api/v1/auth/login`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({ email: trimmedEmail, password }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Incorrect email or password.')
      }

      if (!data.access_token) {
        throw new Error('Authentication succeeded but no access token was returned.')
      }

      onLoginSuccess(trimmedEmail, data.access_token)
    } catch (err) {
      setError(err.message || 'Unable to connect to the server.')
    } finally {
      setLoading(false)
    }
  }

  // Handle Register
  async function handleRegister(e) {
    e.preventDefault()
    setError('')
    setMessage('')

    const trimmedEmail = email.trim().toLowerCase()
    if (!trimmedEmail) {
      setError('Please enter a valid email address.')
      return
    }

    if (password.length < 8) {
      setError('Password must contain at least 8 characters.')
      return
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)
    try {
      const payload = {
        email: trimmedEmail,
        password,
        role: registerRole,
        full_name: fullName.trim() || undefined,
        license_number: registerRole === 'clinician' ? licenseNumber.trim() || undefined : undefined,
        specialization: registerRole === 'clinician' ? specialization.trim() || undefined : undefined,
        hospital_affiliation: registerRole === 'clinician' ? hospitalAffiliation.trim() || undefined : undefined,
        institution: registerRole === 'researcher' ? institution.trim() || undefined : undefined,
        research_focus: registerRole === 'researcher' ? researchFocus.trim() || undefined : undefined,
      }

      const response = await fetch(`${apiUrl}/api/v1/auth/register`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify(payload),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Registration failed.')
      }

      if (registerRole === 'clinician') {
        setMessage('Clinician account created successfully. Your verification status is "pending" administrator approval. You may now sign in.')
      } else {
        setMessage('Account created successfully. You can now sign in.')
      }

      setPassword('')
      setConfirmPassword('')
      setFullName('')
      setLicenseNumber('')
      setSpecialization('')
      setHospitalAffiliation('')
      setInstitution('')
      setResearchFocus('')
      setMode('login')
    } catch (err) {
      setError(err.message || 'Unable to connect to the server.')
    } finally {
      setLoading(false)
    }
  }

  // Handle Forgot Password
  async function handleForgotPassword(e) {
    e.preventDefault()
    setError('')
    setMessage('')
    setForgotResponse(null)

    const trimmedEmail = email.trim().toLowerCase()
    if (!trimmedEmail) {
      setError('Please enter your registered email address.')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(`${apiUrl}/api/v1/auth/forgot-password`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({ email: trimmedEmail }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Password reset request failed.')
      }

      setForgotResponse(data)
      setMessage(data.message)

      if (data.dev_token) {
        setResetToken(data.dev_token)
      }
    } catch (err) {
      setError(err.message || 'Unable to connect to the server.')
    } finally {
      setLoading(false)
    }
  }

  // Handle Reset Password with token
  async function handleResetPassword(e) {
    e.preventDefault()
    setError('')
    setMessage('')

    const trimmedToken = resetToken.trim()
    if (!trimmedToken) {
      setError('Please enter your reset token.')
      return
    }

    if (password.length < 8) {
      setError('New password must contain at least 8 characters.')
      return
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)
    try {
      const response = await fetch(`${apiUrl}/api/v1/auth/reset-password`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({
          token: trimmedToken,
          new_password: password,
        }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Password reset failed. Token may be expired or invalid.')
      }

      setMessage('Password successfully reset. Please sign in with your new password.')
      setPassword('')
      setConfirmPassword('')
      setResetToken('')
      setForgotResponse(null)
      setMode('login')
    } catch (err) {
      setError(err.message || 'Unable to connect to the server.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="auth-page-wrapper">
      <div className="auth-card">
        {/* Header with Logo and Brand */}
        <div className="auth-header">
          <div className="auth-brand-row">
            <LogoIcon size={38} />
            <span className="auth-brand-name">DermAI</span>
          </div>

          <h1 className="auth-title">
            {mode === 'login' && 'Welcome to DermAI'}
            {mode === 'register' && 'Create Account'}
            {mode === 'forgot' && 'Reset Password'}
            {mode === 'reset' && 'Set New Password'}
          </h1>

          <p className="auth-subtitle">
            {mode === 'login' && 'AI-assisted skin image research'}
            {mode === 'register' && 'Sign up to manage cases and preprocess skin images'}
            {mode === 'forgot' && 'Enter your email to request a reset token'}
            {mode === 'reset' && 'Enter your token and set a new password'}
          </p>
        </div>

        {/* Tab Switcher (Sign In / Register) */}
        {(mode === 'login' || mode === 'register') && (
          <div className="auth-tabs" role="tablist" aria-label="Sign In or Register">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={`auth-tab-btn ${mode === 'login' ? 'active' : ''}`}
              onClick={() => switchMode('login')}
            >
              Sign In
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={`auth-tab-btn ${mode === 'register' ? 'active' : ''}`}
              onClick={() => switchMode('register')}
            >
              Register
            </button>
          </div>
        )}

        {/* Alert Feedback */}
        {error && (
          <div className="alert alert-error" role="alert">
            <AlertCircleIcon size={18} />
            <span>{error}</span>
          </div>
        )}

        {message && (
          <div className="alert alert-success" role="status">
            <CheckCircleIcon size={18} />
            <span>{message}</span>
          </div>
        )}

        {/* Form: LOGIN */}
        {mode === 'login' && (
          <form className="auth-form" onSubmit={handleLogin} noValidate>
            <div className="form-group">
              <label htmlFor="login-email" className="form-label">
                Email
              </label>
              <input
                id="login-email"
                type="email"
                className="form-input"
                value={email}
                onChange={e => setEmail(e.target.value)}
                placeholder="name@example.com"
                required
                autoComplete="email"
                disabled={loading}
              />
            </div>

            <div className="form-group">
              <div className="label-with-action">
                <label htmlFor="login-password" className="form-label">
                  Password
                </label>
                <button
                  type="button"
                  className="link-btn-text forgot-link"
                  onClick={() => switchMode('forgot')}
                >
                  Forgot Password?
                </button>
              </div>
              <div className="password-input-wrapper">
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  className="form-input"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  required
                  autoComplete="current-password"
                  disabled={loading}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowPassword(prev => !prev)}
                  title={showPassword ? 'Hide password' : 'Show password'}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOffIcon size={18} /> : <EyeIcon size={18} />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="btn-primary btn-block"
              disabled={loading || backend !== 'Online'}
            >
              {loading ? (
                <>
                  <Spinner size={16} /> Signing In...
                </>
              ) : (
                'Sign In'
              )}
            </button>

            <div className="auth-divider">
              <span>or</span>
            </div>

            <button
              type="button"
              className="btn-google-oauth btn-block"
              onClick={handleGoogleSignIn}
              disabled={loading || backend !== 'Online'}
            >
              <GoogleIcon size={18} />
              <span>Sign in with Google</span>
            </button>

            <div className="auth-card-footer">
              <span>Don't have an account?</span>{' '}
              <button
                type="button"
                className="link-btn-inline"
                onClick={() => switchMode('register')}
              >
                Create an account
              </button>
            </div>
          </form>
        )}

        {/* Form: REGISTER */}
        {mode === 'register' && (
          <form className="auth-form" onSubmit={handleRegister} noValidate>
            {/* Role Selector Tabs */}
            <div className="form-group">
              <label className="form-label">Select Your Account Type:</label>
              <div className="role-selector-pills">
                <button
                  type="button"
                  className={`role-pill-btn ${registerRole === 'patient' ? 'active' : ''}`}
                  onClick={() => setRegisterRole('patient')}
                >
                  Patient
                </button>
                <button
                  type="button"
                  className={`role-pill-btn ${registerRole === 'clinician' ? 'active' : ''}`}
                  onClick={() => setRegisterRole('clinician')}
                >
                  Clinician
                </button>
                <button
                  type="button"
                  className={`role-pill-btn ${registerRole === 'researcher' ? 'active' : ''}`}
                  onClick={() => setRegisterRole('researcher')}
                >
                  Researcher
                </button>
              </div>
            </div>

            {registerRole === 'clinician' && (
              <div className="role-info-alert alert-amber">
                <AlertCircleIcon size={16} />
                <span>Clinician accounts start in <strong>pending verification</strong> status until approved by a system administrator.</span>
              </div>
            )}

            {registerRole === 'researcher' && (
              <div className="role-info-alert alert-blue">
                <InfoIcon size={16} />
                <span>Researchers receive access to <strong>de-identified clinical records</strong> (direct identifiers stripped).</span>
              </div>
            )}

            <div className="form-group">
              <label htmlFor="register-email" className="form-label">
                Email Address
              </label>
              <input
                id="register-email"
                type="email"
                className="form-input"
                value={email}
                onChange={e => setEmail(e.target.value)}
                placeholder="name@example.com"
                required
                autoComplete="email"
                disabled={loading}
              />
            </div>

            <div className="form-group">
              <label htmlFor="register-fullname" className="form-label">
                Full Name <span className="field-hint">(optional)</span>
              </label>
              <input
                id="register-fullname"
                type="text"
                className="form-input"
                value={fullName}
                onChange={e => setFullName(e.target.value)}
                placeholder={registerRole === 'clinician' ? 'Dr. Jane Smith' : 'Jane Smith'}
                disabled={loading}
              />
            </div>

            {/* Clinician Specific Fields */}
            {registerRole === 'clinician' && (
              <>
                <div className="form-group">
                  <label htmlFor="register-license" className="form-label">
                    Medical License Number
                  </label>
                  <input
                    id="register-license"
                    type="text"
                    className="form-input"
                    value={licenseNumber}
                    onChange={e => setLicenseNumber(e.target.value)}
                    placeholder="e.g. MED-882319"
                    disabled={loading}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="register-specialization" className="form-label">
                    Specialization
                  </label>
                  <input
                    id="register-specialization"
                    type="text"
                    className="form-input"
                    value={specialization}
                    onChange={e => setSpecialization(e.target.value)}
                    placeholder="e.g. General Dermatology"
                    disabled={loading}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="register-hospital" className="form-label">
                    Hospital / Clinic Affiliation
                  </label>
                  <input
                    id="register-hospital"
                    type="text"
                    className="form-input"
                    value={hospitalAffiliation}
                    onChange={e => setHospitalAffiliation(e.target.value)}
                    placeholder="e.g. City Dermatology Center"
                    disabled={loading}
                  />
                </div>
              </>
            )}

            {/* Researcher Specific Fields */}
            {registerRole === 'researcher' && (
              <>
                <div className="form-group">
                  <label htmlFor="register-institution" className="form-label">
                    Academic Institution / University
                  </label>
                  <input
                    id="register-institution"
                    type="text"
                    className="form-input"
                    value={institution}
                    onChange={e => setInstitution(e.target.value)}
                    placeholder="e.g. University School of Medicine"
                    disabled={loading}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="register-focus" className="form-label">
                    Research Focus
                  </label>
                  <input
                    id="register-focus"
                    type="text"
                    className="form-input"
                    value={researchFocus}
                    onChange={e => setResearchFocus(e.target.value)}
                    placeholder="e.g. Computer vision for skin lesion screening"
                    disabled={loading}
                  />
                </div>
              </>
            )}

            <div className="form-group">
              <label htmlFor="register-password" className="form-label">
                Password <span className="field-hint">(at least 8 characters)</span>
              </label>
              <div className="password-input-wrapper">
                <input
                  id="register-password"
                  type={showPassword ? 'text' : 'password'}
                  className="form-input"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder="Create password"
                  required
                  minLength={8}
                  autoComplete="new-password"
                  disabled={loading}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowPassword(prev => !prev)}
                  title={showPassword ? 'Hide password' : 'Show password'}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOffIcon size={18} /> : <EyeIcon size={18} />}
                </button>
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="register-confirm-password" className="form-label">
                Confirm Password
              </label>
              <div className="password-input-wrapper">
                <input
                  id="register-confirm-password"
                  type={showConfirmPassword ? 'text' : 'password'}
                  className="form-input"
                  value={confirmPassword}
                  onChange={e => setConfirmPassword(e.target.value)}
                  placeholder="Confirm password"
                  required
                  autoComplete="new-password"
                  disabled={loading}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowConfirmPassword(prev => !prev)}
                  title={showConfirmPassword ? 'Hide password' : 'Show password'}
                  aria-label={showConfirmPassword ? 'Hide password' : 'Show password'}
                >
                  {showConfirmPassword ? <EyeOffIcon size={18} /> : <EyeIcon size={18} />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="btn-primary btn-block"
              disabled={loading || backend !== 'Online'}
            >
              {loading ? (
                <>
                  <Spinner size={16} /> Creating Account...
                </>
              ) : (
                `Register as ${registerRole.charAt(0).toUpperCase() + registerRole.slice(1)}`
              )}
            </button>

            <div className="privileged-role-callout">
              <InfoIcon size={14} className="icon-slate" />
              <span>Data Scientist & Administrator accounts must be provisioned by a system administrator.</span>
            </div>

            <div className="auth-card-footer">
              <span>Already have an account?</span>{' '}
              <button
                type="button"
                className="link-btn-inline"
                onClick={() => switchMode('login')}
              >
                Sign In
              </button>
            </div>
          </form>
        )}

        {/* Form: FORGOT PASSWORD */}
        {mode === 'forgot' && (
          <div className="auth-form">
            <form onSubmit={handleForgotPassword} noValidate>
              <div className="form-group">
                <label htmlFor="forgot-email" className="form-label">
                  Registered Email
                </label>
                <input
                  id="forgot-email"
                  type="email"
                  className="form-input"
                  value={email}
                  onChange={e => setEmail(e.target.value)}
                  placeholder="name@example.com"
                  required
                  autoComplete="email"
                  disabled={loading}
                />
              </div>

              <button
                type="submit"
                className="btn-primary btn-block"
                disabled={loading || backend !== 'Online' || !email.trim()}
              >
                {loading ? (
                  <>
                    <Spinner size={16} /> Generating Token...
                  </>
                ) : (
                  'Request Password Reset'
                )}
              </button>
            </form>

            {/* Development reset token workflow */}
            {forgotResponse && (
              <div className="dev-reset-panel">
                <div className="dev-reset-header">
                  <InfoIcon size={18} />
                  <strong>Reset Token Ready</strong>
                </div>

                {forgotResponse.email_sent ? (
                  <p className="dev-reset-desc">
                    A password reset link has been dispatched to your email address.
                  </p>
                ) : (
                  <div className="dev-token-box">
                    <p className="dev-reset-desc">
                      SMTP is unconfigured in development. Use this one-time reset token:
                    </p>
                    {forgotResponse.dev_token && (
                      <div className="token-code-row">
                        <code className="token-code">{forgotResponse.dev_token}</code>
                      </div>
                    )}
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      onClick={() => {
                        setMode('reset')
                        setError('')
                        setMessage('Token loaded. Please enter your new password.')
                      }}
                    >
                      Proceed to Reset Password →
                    </button>
                  </div>
                )}
              </div>
            )}

            <div className="auth-card-footer back-to-login">
              <button
                type="button"
                className="link-btn-text"
                onClick={() => switchMode('login')}
              >
                ← Back to Sign In
              </button>
              {resetToken && (
                <button
                  type="button"
                  className="link-btn-inline"
                  onClick={() => switchMode('reset')}
                >
                  I have a token →
                </button>
              )}
            </div>
          </div>
        )}

        {/* Form: RESET PASSWORD WITH TOKEN */}
        {mode === 'reset' && (
          <form className="auth-form" onSubmit={handleResetPassword} noValidate>
            <div className="form-group">
              <label htmlFor="reset-token" className="form-label">
                Reset Token
              </label>
              <input
                id="reset-token"
                type="text"
                className="form-input font-mono"
                value={resetToken}
                onChange={e => setResetToken(e.target.value)}
                placeholder="Paste token here"
                required
                disabled={loading}
              />
            </div>

            <div className="form-group">
              <label htmlFor="new-password" className="form-label">
                New Password <span className="field-hint">(at least 8 characters)</span>
              </label>
              <div className="password-input-wrapper">
                <input
                  id="new-password"
                  type={showPassword ? 'text' : 'password'}
                  className="form-input"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder="Enter new password"
                  required
                  minLength={8}
                  autoComplete="new-password"
                  disabled={loading}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowPassword(prev => !prev)}
                  title={showPassword ? 'Hide password' : 'Show password'}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOffIcon size={18} /> : <EyeIcon size={18} />}
                </button>
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="confirm-new-password" className="form-label">
                Confirm New Password
              </label>
              <div className="password-input-wrapper">
                <input
                  id="confirm-new-password"
                  type={showConfirmPassword ? 'text' : 'password'}
                  className="form-input"
                  value={confirmPassword}
                  onChange={e => setConfirmPassword(e.target.value)}
                  placeholder="Confirm new password"
                  required
                  autoComplete="new-password"
                  disabled={loading}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowConfirmPassword(prev => !prev)}
                  title={showConfirmPassword ? 'Hide password' : 'Show password'}
                  aria-label={showConfirmPassword ? 'Hide password' : 'Show password'}
                >
                  {showConfirmPassword ? <EyeOffIcon size={18} /> : <EyeIcon size={18} />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="btn-primary btn-block"
              disabled={loading || backend !== 'Online' || !resetToken.trim()}
            >
              {loading ? (
                <>
                  <Spinner size={16} /> Updating Password...
                </>
              ) : (
                'Set New Password'
              )}
            </button>

            <div className="auth-card-footer back-to-login">
              <button
                type="button"
                className="link-btn-text"
                onClick={() => switchMode('login')}
              >
                ← Back to Sign In
              </button>
            </div>
          </form>
        )}

        {/* Short, non-intrusive Medical Disclaimer */}
        <div className="auth-disclaimer">
          <p>DermAI is an academic research prototype. Not for medical diagnosis.</p>
        </div>
      </div>
    </section>
  )
}
