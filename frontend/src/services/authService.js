import { apiClient } from './apiClient';

export const authService = {
  register: ({ name, email, password }) =>
    apiClient.post('/auth/register', { name, email, password }),

  login: ({ email, password }) =>
    apiClient.post('/auth/login', { email, password }),

  logout: () => apiClient.post('/auth/logout', {}),

  getMe: () => apiClient.get('/auth/me'),
};
