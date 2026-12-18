import { apiClient } from './apiClient';

export const conversationService = {
  listConversations: (limit = null) => {
    const query = limit ? `?limit=${encodeURIComponent(limit)}` : '';
    return apiClient.get(`/conversations${query}`);
  },

  createConversation: (title = null) =>
    apiClient.post('/conversations', title ? { title } : {}),

  getConversation: (conversationId) =>
    apiClient.get(`/conversations/${encodeURIComponent(conversationId)}`),

  renameConversation: (conversationId, title) =>
    apiClient.patch(`/conversations/${encodeURIComponent(conversationId)}`, {
      title,
    }),

  deleteConversation: (conversationId) =>
    apiClient.delete(`/conversations/${encodeURIComponent(conversationId)}`),

  clearMessages: (conversationId) =>
    apiClient.delete(
      `/conversations/${encodeURIComponent(conversationId)}/messages`
    ),

  sendMessage: (conversationId, payload) =>
    apiClient.post(
      `/conversations/${encodeURIComponent(conversationId)}/messages`,
      payload
    ),
};
