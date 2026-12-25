import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { transformSync } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function loadJsx(relPath, mocks = {}) {
  const fullPath = path.resolve(__dirname, relPath);
  const req = createRequire(fullPath);
  const customReq = (specifier) => {
    if (specifier in mocks) return mocks[specifier];
    return req(specifier);
  };
  const src = fs.readFileSync(fullPath, 'utf8');
  const { code } = transformSync(src, {
    loader: 'jsx',
    jsx: 'transform',
    format: 'cjs',
  });
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', 'React', code)(
    customReq,
    mod,
    mod.exports,
    React
  );
  return mod.exports;
}

const { getDocumentFileUrl } = await import('../src/services/documentService.js');
const { MarkdownRenderer } = loadJsx('../src/components/MarkdownRenderer.jsx');
const { ChatPanel } = loadJsx('../src/components/ChatPanel.jsx', {
  '../services/documentService': { getDocumentFileUrl },
  './MarkdownRenderer': { MarkdownRenderer },
});

test('ChatPanel renders document disambiguation buttons when disambiguation_candidates is present', () => {
  const html = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'c1', title: 'Test' },
      messages: [
        {
          message_id: 'm1',
          role: 'assistant',
          content: "Multiple documents match 'python'. Please select the document you want to search:",
          insufficient_context: true,
          context_sufficiency: 'insufficient',
          pending_question: 'Explain Chapter 2 of the Python book.',
          disambiguation_candidates: [
            { document_id: 'd1', filename: 'py_book.pdf' },
            { document_id: 'd2', filename: 'python-for-beginners.pdf' },
          ],
          sources: [],
        },
      ],
      documents: [
        { document_id: 'd1', original_filename: 'py_book.pdf', processing_status: 'indexed' },
        { document_id: 'd2', original_filename: 'python-for-beginners.pdf', processing_status: 'indexed' },
      ],
      draft: '',
      onDraftChange: () => {},
      sending: false,
      loading: false,
      error: null,
      onSendMessage: () => {},
      onStopStreaming: () => {},
    })
  );

  assert.match(html, /Choose a document to continue:/);
  assert.match(html, /py_book\.pdf/);
  assert.match(html, /python-for-beginners\.pdf/);
});

test('ChatPanel does not render disambiguation selector when disambiguation_candidates is empty', () => {
  const html = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'c1', title: 'Test' },
      messages: [
        {
          message_id: 'm1',
          role: 'assistant',
          content: 'A variable is a name that refers to a value [Source 1].',
          insufficient_context: false,
          context_sufficiency: 'sufficient',
          disambiguation_candidates: [],
          sources: [],
        },
      ],
      documents: [],
      draft: '',
      onDraftChange: () => {},
      sending: false,
      loading: false,
      error: null,
      onSendMessage: () => {},
      onStopStreaming: () => {},
    })
  );

  assert.doesNotMatch(html, /Choose a document to continue:/);
});
