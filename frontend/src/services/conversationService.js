import { ApiError, apiClient } from './apiClient.js';

const API_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || '/api').replace(
  /\/+$/,
  ''
);

function getCsrfCookie() {
  if (typeof document === 'undefined') return null;
  const match = document.cookie
    .split('; ')
    .find((row) => row.startsWith('documind_csrf_token='));
  return match ? decodeURIComponent(match.split('=')[1]) : null;
}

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

  streamMessage: async (conversationId, payload, { signal, onEvent } = {}) => {
    const csrf = getCsrfCookie();
    const headers = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      'Cache-Control': 'no-cache',
    };
    if (csrf) {
      headers['X-CSRF-Token'] = csrf;
    }

    const response = await fetch(
      `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}/messages/stream`,
      {
        method: 'POST',
        credentials: 'include',
        headers,
        body: JSON.stringify(payload),
        signal,
      }
    );

    if (!response.ok) {
      if (response.status === 401) {
        window.dispatchEvent(new CustomEvent('documind:unauthorized'));
      }
      let errData = null;
      try {
        errData = await response.json();
      } catch {
        errData = null;
      }
      throw new ApiError(
        errData?.error?.message || `Streaming failed with status ${response.status}`,
        response.status
      );
    }

    if (!response.body) {
      throw new ApiError('Streaming response body is unavailable.', 502);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    const processFrame = (frame) => {
      const lines = frame.split('\n');
      let eventName = 'message';
      const dataLines = [];
      for (const rawLine of lines) {
        const line = rawLine.replace(/\r$/, '');
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const parsed = JSON.parse(dataLines.join('\n'));
      onEvent?.(eventName, parsed);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || '';
      for (const part of parts) {
        if (part.trim()) {
          processFrame(part);
        }
      }
    }

    if (buffer.trim()) {
      processFrame(buffer);
    }
  },
};
