import { useCallback, useEffect, useState } from 'react';
import { authService } from '../services/authService';

export function useAuth() {
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [authLoading, setAuthLoading] = useState(false);
  const [authError, setAuthError] = useState(null);
  const [authMessage, setAuthMessage] = useState(null);

  const checkSession = useCallback(async () => {
    setChecking(true);
    try {
      const me = await authService.getMe();
      setUser(me);
    } catch {
      setUser(null);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    checkSession();
  }, [checkSession]);

  useEffect(() => {
    const handleUnauthorized = () => {
      setUser(null);
      setAuthError('Your session has expired. Please sign in again.');
    };
    window.addEventListener('documind:unauthorized', handleUnauthorized);
    return () =>
      window.removeEventListener('documind:unauthorized', handleUnauthorized);
  }, []);

  const login = useCallback(async ({ email, password }) => {
    setAuthLoading(true);
    setAuthError(null);
    setAuthMessage(null);
    try {
      const res = await authService.login({ email, password });
      setUser(res.user);
      return true;
    } catch (err) {
      setAuthError(err.message || 'Login failed.');
      return false;
    } finally {
      setAuthLoading(false);
    }
  }, []);

  const register = useCallback(async ({ name, email, password }) => {
    setAuthLoading(true);
    setAuthError(null);
    setAuthMessage(null);
    try {
      await authService.register({ name, email, password });
      setAuthMessage('Account created successfully. You can now sign in.');
      return true;
    } catch (err) {
      setAuthError(err.message || 'Registration failed.');
      return false;
    } finally {
      setAuthLoading(false);
    }
  }, []);

  const logout = useCallback(async () => {
    setAuthError(null);
    setAuthMessage(null);
    try {
      await authService.logout();
    } finally {
      setUser(null);
    }
  }, []);

  return {
    user,
    checking,
    authLoading,
    authError,
    authMessage,
    login,
    register,
    logout,
    clearAuthFeedback: () => {
      setAuthError(null);
      setAuthMessage(null);
    },
  };
}
