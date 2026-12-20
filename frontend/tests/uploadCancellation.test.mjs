import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { transformSync } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

globalThis.document = { cookie: 'documind_csrf_token=csrf-cancel-test' };
globalThis.window = { dispatchEvent: () => {} };
globalThis.CustomEvent = class CustomEvent {
  constructor(name) {
    this.type = name;
    this.name = name;
  }
};

const { apiClient, ApiError } = await import('../src/services/apiClient.js');
const { cancelDocumentUpload, uploadDocument } = await import('../src/services/documentService.js');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const uploadComponentSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/DocumentUpload.jsx'),
  'utf8'
);
const { code: compiledCjs } = transformSync(uploadComponentSrc, {
  loader: 'jsx',
  jsx: 'transform',
  format: 'cjs',
});
const cjsModule = { exports: {} };
new Function('require', 'module', 'exports', 'React', compiledCjs)(
  require,
  cjsModule,
  cjsModule.exports,
  React
);
const { DocumentUpload } = cjsModule.exports;

test('DocumentUpload renders Cancel Upload button during upload at both 40% and 100% progress, and hides when idle', () => {
  const noop = () => {};

  const idleHtml = renderToStaticMarkup(
    React.createElement(DocumentUpload, {
      uploading: false,
      uploadProgress: 0,
      onUpload: noop,
      onCancelUpload: noop,
    })
  );
  assert.equal(idleHtml.includes('Cancel Upload'), false);

  const midUploadHtml = renderToStaticMarkup(
    React.createElement(DocumentUpload, {
      uploading: true,
      uploadProgress: 40,
      onUpload: noop,
      onCancelUpload: noop,
    })
  );
  assert.equal(midUploadHtml.includes('Cancel Upload'), true);
  assert.equal(midUploadHtml.includes('disabled=""'), true);

  // Critical regression: Cancel Upload must remain visible even after uploadProgress reaches 100% while waiting for server
  const waitingServerHtml = renderToStaticMarkup(
    React.createElement(DocumentUpload, {
      uploading: true,
      uploadProgress: 100,
      processingStage: 'extracting',
      onUpload: noop,
      onCancelUpload: noop,
    })
  );
  assert.equal(waitingServerHtml.includes('Cancel Upload'), true);
});

test('upload cancellation aborts XHR, stops progress updates, isolates concurrent uploads, and allows subsequent uploads', async () => {
  const origXHR = globalThis.XMLHttpRequest;
  const instances = [];

  class MockXHR {
    constructor() {
      this.headers = {};
      this.upload = {};
      this.aborted = false;
      instances.push(this);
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
    }
  }

  globalThis.XMLHttpRequest = MockXHR;
  try {
    const controller1 = new AbortController();
    const controller2 = new AbortController();
    const progress1 = [];
    const progress2 = [];

    const file1 = new File(['one'], 'one.pdf', { type: 'application/pdf' });
    const file2 = new File(['two'], 'two.pdf', { type: 'application/pdf' });

    const p1 = uploadDocument(file1, (pct) => progress1.push(pct), true, {
      signal: controller1.signal,
    });
    const p2 = uploadDocument(file2, (pct) => progress2.push(pct), true, {
      signal: controller2.signal,
    });

    assert.equal(instances.length, 2);
    const [xhr1, xhr2] = instances;

    // Progress updates before abort
    xhr1.upload.onprogress({ lengthComputable: true, loaded: 25, total: 100 });
    assert.deepEqual(progress1, [25]);

    // Cancel upload 1
    controller1.abort();
    assert.equal(xhr1.aborted, true);
    assert.equal(xhr2.aborted, false, 'Cancelling upload 1 must not abort upload 2');

    // Late progress event after abort must be ignored
    xhr1.upload.onprogress({ lengthComputable: true, loaded: 80, total: 100 });
    assert.deepEqual(progress1, [25]);

    await assert.rejects(
      () => p1,
      (err) => err.name === 'AbortError' && !(err instanceof ApiError)
    );

    // Upload 2 completes normally
    xhr2.upload.onprogress({ lengthComputable: true, loaded: 100, total: 100 });
    xhr2.status = 201;
    xhr2.responseText = JSON.stringify({
      document: { document_id: 'doc-2', original_filename: 'two.pdf', processing_status: 'indexed' },
    });
    xhr2.onload();
    const res2 = await p2;
    assert.equal(res2.document.document_id, 'doc-2');
    assert.deepEqual(progress2, [100]);

    // A new upload can start immediately after cancellation
    const controller3 = new AbortController();
    const p3 = uploadDocument(
      new File(['three'], 'three.pdf', { type: 'application/pdf' }),
      null,
      true,
      { signal: controller3.signal }
    );
    const xhr3 = instances[2];
    xhr3.status = 201;
    xhr3.responseText = JSON.stringify({
      document: { document_id: 'doc-3', original_filename: 'three.pdf', processing_status: 'indexed' },
    });
    xhr3.onload();
    const res3 = await p3;
    assert.equal(res3.document.document_id, 'doc-3');
  } finally {
    globalThis.XMLHttpRequest = origXHR;
  }
});

test('pre-aborted signal (e.g. unmounted component) rejects immediately without opening XHR', async () => {
  const origXHR = globalThis.XMLHttpRequest;
  let opened = false;
  globalThis.XMLHttpRequest = class {
    open() {
      opened = true;
    }
  };

  try {
    const controller = new AbortController();
    controller.abort();
    await assert.rejects(
      () => apiClient.upload('/documents/upload', new FormData(), null, { signal: controller.signal }),
      (err) => err.name === 'AbortError'
    );
    assert.equal(opened, false);
  } finally {
    globalThis.XMLHttpRequest = origXHR;
  }
});

test('DocumentUpload renders cancellation message with Confirm button, hides when dismissed, and re-shows on new cancellation', () => {
  const noop = () => {};
  const cancelledHtml = renderToStaticMarkup(
    React.createElement(DocumentUpload, {
      uploading: false,
      uploadProgress: 0,
      uploadCancelledMessage: 'Document upload was cancelled.',
      onUpload: noop,
      onCancelUpload: noop,
      onDismissCancelled: noop,
    })
  );
  assert.equal(cancelledHtml.includes('Document upload was cancelled.'), true);
  assert.equal(cancelledHtml.includes('Confirm'), true);

  const dismissedHtml = renderToStaticMarkup(
    React.createElement(DocumentUpload, {
      uploading: false,
      uploadProgress: 0,
      uploadCancelledMessage: null,
      uploadError: null,
      uploadSuccess: null,
      onUpload: noop,
      onCancelUpload: noop,
      onDismissCancelled: noop,
    })
  );
  assert.equal(dismissedHtml.includes('Document upload was cancelled.'), false);
  assert.equal(dismissedHtml.includes('Confirm'), false);
});

test('uploadDocument includes client_upload_id and cancelDocumentUpload notifies backend cancel endpoint', async () => {
  const origXHR = globalThis.XMLHttpRequest;
  const origFetch = globalThis.fetch;
  let openedUrl = null;
  let fetchCall = null;

  globalThis.XMLHttpRequest = class {
    constructor() {
      this.upload = {};
    }
    open(_method, url) {
      openedUrl = url;
    }
    setRequestHeader() {}
    send() {
      this.status = 201;
      this.responseText = JSON.stringify({ document: { document_id: 'd1' } });
      this.onload();
    }
  };
  globalThis.fetch = async (url, init) => {
    fetchCall = { url, method: init.method, headers: init.headers };
    return new Response(
      JSON.stringify({ status: 'cancelled', cancelled: true, message: 'Cancelled' }),
      { status: 200, headers: { 'content-type': 'application/json' } }
    );
  };

  try {
    await uploadDocument(
      new File(['abc'], 'a.pdf', { type: 'application/pdf' }),
      null,
      true,
      { clientUploadId: 'cid-123' }
    );
    assert.equal(openedUrl, '/api/documents/upload?auto_process=true&client_upload_id=cid-123');

    const cancelRes = await cancelDocumentUpload('cid-123');
    assert.equal(cancelRes.cancelled, true);
    assert.equal(fetchCall.url, '/api/documents/upload/cid-123/cancel');
    assert.equal(fetchCall.method, 'POST');
    assert.equal(fetchCall.headers['X-CSRF-Token'], 'csrf-cancel-test');
  } finally {
    globalThis.XMLHttpRequest = origXHR;
    globalThis.fetch = origFetch;
  }
});
