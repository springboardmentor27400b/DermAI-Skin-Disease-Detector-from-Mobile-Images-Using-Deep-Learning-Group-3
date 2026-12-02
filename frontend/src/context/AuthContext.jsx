import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { authApi, setStoredToken, clearStoredToken, getStoredToken } from '../api';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(getStoredToken);
  const [loading, setLoading] = useState(true);

  const normalizeUser = (u) => {
    if (!u) return null;
    return {
      ...u,
      role: u.role === 'user' ? 'patient' : (u.role || 'patient'),
    };
  };

  const fetchMe = useCallback(async (tok) => {
    const t = tok || getStoredToken();
    if (!t) {
      setLoading(false);
      return;
    }
    try {
      const me = await authApi.me();
      setUser(normalizeUser(me));
    } catch {
      clearStoredToken();
      setToken('');
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchMe();
  }, [fetchMe]);

  const login = async (credentials) => {
    const result = await authApi.login(credentials);
    setStoredToken(result.access_token);
    setToken(result.access_token);
    const me = await authApi.me();
    const normalized = normalizeUser(me);
    setUser(normalized);
    return normalized;
  };

  const register = async (data) => {
    await authApi.register(data);
    return login({ email: data.email, password: data.password });
  };

  const googleLogin = async (credential) => {
    const result = await authApi.googleCallback(credential);
    setStoredToken(result.access_token);
    setToken(result.access_token);
    const me = await authApi.me();
    const normalized = normalizeUser(me);
    setUser(normalized);
    return normalized;
  };

  const quickLogin = async (params) => {
    const result = await authApi.quickLogin(params);
    setStoredToken(result.access_token);
    setToken(result.access_token);
    const me = await authApi.me();
    const normalized = normalizeUser(me);
    setUser(normalized);
    return normalized;
  };

  const resetPassword = async (data) => {
    return await authApi.resetPassword(data);
  };

  const logout = () => {
    clearStoredToken();
    setToken('');
    setUser(null);
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        role: user?.role || null,
        token,
        loading,
        login,
        register,
        logout,
        googleLogin,
        quickLogin,
        resetPassword,
        refetchUser: fetchMe,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
