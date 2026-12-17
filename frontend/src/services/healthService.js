import { apiClient } from './apiClient';

export function fetchHealthStatus(signal) {
  return apiClient.get('/health', { signal });
}
