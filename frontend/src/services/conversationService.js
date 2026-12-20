import {
  ApiError,
  apiClient,
  buildApiUrl,
  extractErrorMessage,
  getCsrfToken,
  notifyUnauthorized,
} from './apiClient.js';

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
    const csrf = getCsrfToken();
    const headers = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      'Cache-Control': 'no-cache',
    };
    if (csrf) {
      headers['X-CSRF-Token'] = csrf;
    }

    let response;
    try {
      response = await fetch(
        buildApiUrl(`/conversations/${encodeURIComponent(conversationId)}/messages/stream`),
        {
          method: 'POST',
          credentials: 'include',
          headers,
          body: JSON.stringify(payload),
          signal,
        }
      );
    } catch (err) {
      if (err?.name === 'AbortError') {
        throw err;
      }
      throw new ApiError(
        'Unable to reach the server while starting response stream.',
        0
      );
    }

    if (!response.ok) {
      if (response.status === 401) {
        notifyUnauthorized();
      }
      let errData = null;
      try {
        const rawErr = await response.text();
        errData = rawErr && rawErr.trim() ? JSON.parse(rawErr) : null;
      } catch {
        errData = null;
      }
      throw new ApiError(
        extractErrorMessage(response.status, errData, 'Streaming failed'),
        response.status,
        errData?.error?.details ?? null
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
      let parsed;
      try {
        parsed = JSON.parse(dataLines.join('\n'));
      } catch {
        throw new ApiError('Received a malformed streaming event from the server.', 502);
      }
      onEvent?.(eventName, parsed);
    };

    try {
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
    } catch (err) {
      if (err?.name === 'AbortError' || err instanceof ApiError) {
        throw err;
      }
      throw new ApiError('The response stream was interrupted.', 502);
    }
  },
};
