import assert from 'node:assert/strict';
import test from 'node:test';

globalThis.document = { cookie: 'documind_csrf_token=test-csrf-123' };
globalThis.window = { dispatchEvent: () => {} };
globalThis.CustomEvent = class CustomEvent {
  constructor(name) {
    this.name = name;
  }
};

const { conversationService } = await import('../src/services/conversationService.js');

test('streamMessage parses incremental SSE chunks (LF and CRLF) in arrival order', async () => {
  const origFetch = globalThis.fetch;
  const encoder = new TextEncoder();
  const frames = [
    'event: status\ndata: {"stage":"retrieving"}\n\n',
    'event: start\r\ndata: {"conversation_id":"c1","sources":[{"source_number":1}]}\r\n\r\n',
    'event: chunk\ndata: {"delta":"Hello "}\n\n',
    'event: chunk\ndata: {"delta":"world!"}\n\n',
    'event: complete\ndata: {"conversation":{"conversation_id":"c1","message_count":2}}\n\n',
  ];

  globalThis.fetch = async () => {
    const stream = new ReadableStream({
      async start(controller) {
        for (const f of frames) {
          controller.enqueue(encoder.encode(f));
          await new Promise((r) => setTimeout(r, 5));
        }
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });
  };

  const seen = [];
  try {
    await conversationService.streamMessage(
      'c1',
      { question: 'Hi' },
      { onEvent: (ev, data) => seen.push([ev, data]) }
    );
    assert.deepEqual(
      seen.map((s) => s[0]),
      ['status', 'start', 'chunk', 'chunk', 'complete']
    );
    assert.equal(seen[2][1].delta + seen[3][1].delta, 'Hello world!');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('streamMessage propagates AbortError when Stop Generation cancels request', async () => {
  const origFetch = globalThis.fetch;
  const controller = new AbortController();

  globalThis.fetch = async (_url, init) => {
    assert.equal(init.signal, controller.signal);
    controller.abort();
    const err = new Error('Aborted');
    err.name = 'AbortError';
    throw err;
  };

  try {
    await assert.rejects(
      () =>
        conversationService.streamMessage(
          'c1',
          { question: 'Hi' },
          { signal: controller.signal }
        ),
      (err) => err.name === 'AbortError'
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('conversation-scoped drafts map isolates, restores, clears, and deletes cleanly', () => {
  let drafts = {};
  const setDraftFor = (key, val) => {
    drafts = { ...drafts, [key]: val };
  };
  const getDraftFor = (key) => drafts[key] || '';
  const deleteDraftFor = (key) => {
    const next = { ...drafts };
    delete next[key];
    drafts = next;
  };

  // Type draft in Conversation A
  setDraftFor('convo-a', 'Draft for A');
  // Switch to Conversation B -> empty
  assert.equal(getDraftFor('convo-b'), '');
  // Type draft in Conversation B -> A remains intact
  setDraftFor('convo-b', 'Draft for B');
  assert.equal(getDraftFor('convo-a'), 'Draft for A');
  assert.equal(getDraftFor('convo-b'), 'Draft for B');
  // Send in A -> clears only A
  setDraftFor('convo-a', '');
  assert.equal(getDraftFor('convo-a'), '');
  assert.equal(getDraftFor('convo-b'), 'Draft for B');
  // Delete B -> removes B's draft
  deleteDraftFor('convo-b');
  assert.equal(getDraftFor('convo-b'), '');
});
