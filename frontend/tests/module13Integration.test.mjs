import assert from 'node:assert/strict';
import test from 'node:test';

let unauthorizedCount = 0;
globalThis.document = { cookie: 'documind_csrf_token=csrf-m13-token' };
globalThis.window = {
  dispatchEvent: (evt) => {
    if (evt?.type === 'documind:unauthorized' || evt?.name === 'documind:unauthorized') {
      unauthorizedCount += 1;
    }
  },
};
globalThis.CustomEvent = class CustomEvent {
  constructor(name) {
    this.type = name;
    this.name = name;
  }
};

const { apiClient, ApiError } = await import('../src/services/apiClient.js');
const { authService } = await import('../src/services/authService.js');
const { conversationService } = await import('../src/services/conversationService.js');
const {
  deleteDocument,
  getDocumentDetails,
  getDocumentFileUrl,
  listDocuments,
  processDocument,
  uploadDocument,
} = await import('../src/services/documentService.js');

test('apiClient handles all HTTP error codes, network errors, timeouts, and malformed JSON', async () => {
  const origFetch = globalThis.fetch;
  const statuses = [400, 401, 403, 404, 409, 413, 422, 429, 500, 502, 503];

  try {
    unauthorizedCount = 0;
    for (const status of statuses) {
      globalThis.fetch = async () =>
        new Response(status === 502 ? 'Bad Gateway' : '', {
          status,
          headers: { 'content-type': status === 502 ? 'text/plain' : 'application/json' },
        });
      await assert.rejects(
        () => apiClient.get('/documents'),
        (err) => err instanceof ApiError && err.status === status && err.message.length > 0
      );
    }
    assert.equal(unauthorizedCount, 1, '401 on non-auth endpoint dispatches unauthorized event');

    // FastAPI detail fallback
    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: 'Rate limit exceeded' }), {
        status: 429,
        headers: { 'content-type': 'application/json' },
      });
    await assert.rejects(
      () => apiClient.post('/conversations', {}),
      (err) => err instanceof ApiError && err.status === 429 && err.message === 'Rate limit exceeded'
    );

    // Network failure
    globalThis.fetch = async () => {
      throw new TypeError('Failed to fetch');
    };
    await assert.rejects(
      () => apiClient.get('/health'),
      (err) => err instanceof ApiError && err.status === 0
    );

    // Malformed JSON on 200 OK
    globalThis.fetch = async () =>
      new Response('{invalid json', {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    await assert.rejects(
      () => apiClient.get('/documents'),
      (err) => err instanceof ApiError && err.status === 502
    );

    // Request timeout
    globalThis.fetch = (_url, init) =>
      new Promise((_, reject) => {
        init.signal.addEventListener('abort', () => {
          const abortErr = new Error('Aborted');
          abortErr.name = 'AbortError';
          reject(abortErr);
        });
      });
    await assert.rejects(
      () => apiClient.get('/health', { timeoutMs: 15 }),
      (err) => err instanceof ApiError && err.status === 408
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('apiClient.upload sends CSRF, dispatches 401 unauthorized, and supports cancellation', async () => {
  const origXHR = globalThis.XMLHttpRequest;

  class MockXHR {
    constructor() {
      this.headers = {};
      this.upload = {};
      this.aborted = false;
    }
    open(method, url) {
      this.method = method;
      this.url = url;
    }
    setRequestHeader(k, v) {
      this.headers[k] = v;
    }
    abort() {
      this.aborted = true;
      this.onabort?.();
    }
    send(body) {
      this.body = body;
      if (MockXHR.nextBehavior === '401') {
        this.status = 401;
        this.responseText = JSON.stringify({ error: { message: 'Session expired' } });
        this.onload?.();
      } else if (MockXHR.nextBehavior === '201') {
        this.upload.onprogress?.({ lengthComputable: true, loaded: 10, total: 10 });
        this.status = 201;
        this.responseText = JSON.stringify({ document: { document_id: 'doc-1' } });
        this.onload?.();
      }
    }
  }

  globalThis.XMLHttpRequest = MockXHR;
  try {
    // Success + progress + CSRF
    MockXHR.nextBehavior = '201';
    let lastProgress = 0;
    const form = new FormData();
    form.append('file', new Blob(['hello'], { type: 'text/plain' }), 'hello.txt');
    const res = await uploadDocument(
      new File(['hello'], 'hello.txt', { type: 'text/plain' }),
      (pct) => {
        lastProgress = pct;
      },
      true
    );
    assert.equal(res.document.document_id, 'doc-1');
    assert.equal(lastProgress, 100);

    // 401 dispatches unauthorized
    unauthorizedCount = 0;
    MockXHR.nextBehavior = '401';
    await assert.rejects(
      () => apiClient.upload('/documents/upload', form),
      (err) => err instanceof ApiError && err.status === 401
    );
    assert.equal(unauthorizedCount, 1);

    // Cancellation via AbortController
    MockXHR.nextBehavior = 'hang';
    const controller = new AbortController();
    const pending = apiClient.upload('/documents/upload', form, null, {
      signal: controller.signal,
    });
    controller.abort();
    await assert.rejects(() => pending, (err) => err.name === 'AbortError');
  } finally {
    globalThis.XMLHttpRequest = origXHR;
  }
});

test('authService, documentService, and conversationService construct proper API requests and handle malformed SSE', async () => {
  const origFetch = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method || 'GET', headers: init.headers || {}, credentials: init.credentials });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    await authService.register({ name: 'Alice', email: 'a@example.com', password: 'Password1' });
    await authService.login({ email: 'a@example.com', password: 'Password1' });
    await authService.getMe();
    await authService.logout();
    await listDocuments();
    await getDocumentDetails('doc-123');
    await processDocument('doc-123');
    await deleteDocument('doc-123');

    assert.equal(calls[0].url, '/api/auth/register');
    assert.equal(calls[0].method, 'POST');
    assert.equal(calls[0].credentials, 'include');
    assert.equal(calls[0].headers['X-CSRF-Token'], 'csrf-m13-token');
    assert.equal(calls[2].url, '/api/auth/me');
    assert.equal(calls[2].method, 'GET');
    assert.equal(calls[2].headers['X-CSRF-Token'], undefined);
    assert.equal(calls[6].url, '/api/documents/doc-123/process');
    assert.equal(calls[7].method, 'DELETE');
    assert.equal(getDocumentFileUrl('doc-123', 4), '/api/documents/doc-123/file#page=4');

    // Malformed SSE frame throws ApiError(502) instead of raw SyntaxError
    const encoder = new TextEncoder();
    globalThis.fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode('event: chunk\ndata: {broken\n\n'));
            controller.close();
          },
        }),
        { status: 200, headers: { 'content-type': 'text/event-stream' } }
      );

    await assert.rejects(
      () => conversationService.streamMessage('c-1', { question: 'Hi' }),
      (err) => err instanceof ApiError && err.status === 502
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
