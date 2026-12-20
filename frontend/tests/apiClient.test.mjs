import assert from 'node:assert/strict';
import test from 'node:test';

// Minimal browser-global stubs for apiClient in Node test runner
globalThis.document = { cookie: 'documind_csrf_token=test-csrf-123' };
globalThis.window = { dispatchEvent: () => {} };
globalThis.CustomEvent = class CustomEvent {
  constructor(name) {
    this.name = name;
  }
};

const { apiClient, ApiError } = await import('../src/services/apiClient.js');

test('apiClient.delete handles 204 No Content even with application/json header and empty body', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(null, {
      status: 204,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const result = await apiClient.delete('/conversations/abc');
    assert.equal(result, null);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('apiClient handles 200 OK with empty body and application/json header without SyntaxError', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response('', {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const result = await apiClient.get('/conversations');
    assert.equal(result, null);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('apiClient parses valid JSON and throws ApiError on 404 JSON or empty 500', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  try {
    assert.deepEqual(await apiClient.get('/health'), { ok: true });

    globalThis.fetch = async () =>
      new Response(
        JSON.stringify({ error: { message: 'Conversation not found.' } }),
        { status: 404, headers: { 'content-type': 'application/json' } }
      );
    await assert.rejects(
      () => apiClient.delete('/conversations/missing'),
      (err) => err instanceof ApiError && err.status === 404 && err.message === 'Conversation not found.'
    );

    globalThis.fetch = async () => new Response('', { status: 500 });
    await assert.rejects(
      () => apiClient.delete('/conversations/err'),
      (err) => err instanceof ApiError && err.status === 500
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
