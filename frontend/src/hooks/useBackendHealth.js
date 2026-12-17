import { useCallback, useEffect, useState } from 'react';
import { fetchHealthStatus } from '../services/healthService';

export function useBackendHealth() {
  const [status, setStatus] = useState('checking'); // 'checking' | 'connected' | 'disconnected'
  const [health, setHealth] = useState(null);
  const [error, setError] = useState(null);

  const checkHealth = useCallback(async (signal) => {
    setStatus('checking');
    setError(null);
    try {
      const data = await fetchHealthStatus(signal);
      setHealth(data);
      setStatus('connected');
    } catch (err) {
      if (err.name === 'AbortError') return;
      setHealth(null);
      setError(err.message || 'Unable to reach backend service.');
      setStatus('disconnected');
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    checkHealth(controller.signal);
    return () => controller.abort();
  }, [checkHealth]);

  return {
    status,
    health,
    error,
    refresh: () => checkHealth(),
  };
}
