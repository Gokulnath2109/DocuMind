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
const { ChatPanel, extractCitedSourceNumbers, formatCitationLocation } = loadJsx(
  '../src/components/ChatPanel.jsx',
  {
    '../services/documentService': { getDocumentFileUrl },
    './MarkdownRenderer': { MarkdownRenderer },
  }
);

test('extractCitedSourceNumbers parses single, multiple, and zero citations', () => {
  assert.deepEqual(
    [...extractCitedSourceNumbers('Answer [Source 1] and [Source 2].')],
    [1, 2]
  );
  assert.deepEqual([...extractCitedSourceNumbers('No citations here.')], []);
});

test('ChatPanel labels Retrieved Context with cited count and preserves uncited sources', () => {
  const sources = [
    {
      source_number: 1,
      document_id: 'doc-py',
      chunk_id: 'c-84',
      chunk_index: 128,
      similarity_score: 0.803,
      content_type: 'text',
      source_metadata: { type: 'pdf', page_number: 84 },
      content_preview: '...7.1 Reassignment makes an existing variable refer to a new value.',
      content: 'Full chunk text on page 84...',
    },
    {
      source_number: 2,
      document_id: 'doc-py',
      chunk_id: 'c-85',
      chunk_index: 129,
      similarity_score: 0.817,
      content_type: 'text',
      source_metadata: { type: 'pdf', page_number: 85 },
      content_preview: '7.2 Updating variables is a common kind of reassignment.',
      content: 'Full chunk text on page 85...',
    },
  ];

  const htmlWithOneCited = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'conv-1', title: 'Test' },
      messages: [
        {
          message_id: 'm-1',
          role: 'assistant',
          content: 'Reassignment updates a variable [Source 1].',
          sources,
        },
      ],
      documents: [],
      onSendMessage: () => {},
      onStopGeneration: () => {},
      onClearMessages: () => {},
    })
  );
  assert.equal(htmlWithOneCited.includes('Retrieved Context (2 · 1 cited)'), true);

  const htmlNoCitations = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'conv-1', title: 'Test' },
      messages: [
        {
          message_id: 'm-2',
          role: 'assistant',
          content: 'A general answer without explicit source tags.',
          sources,
        },
      ],
      documents: [],
      onSendMessage: () => {},
      onStopGeneration: () => {},
      onClearMessages: () => {},
    })
  );
  assert.equal(htmlNoCitations.includes('Retrieved Context (2)'), true);
  assert.equal(htmlNoCitations.includes('1 cited'), false);
});

test('getDocumentFileUrl builds exact PDF page fragment for citation navigation', () => {
  assert.equal(
    getDocumentFileUrl('doc-py', 84),
    '/api/documents/doc-py/file#page=84'
  );
  assert.equal(
    getDocumentFileUrl('doc-py', 85),
    '/api/documents/doc-py/file#page=85'
  );
});

test('formatCitationLocation formats multi-page range and single-page metadata', () => {
  assert.equal(
    formatCitationLocation({
      type: 'pdf',
      page_number: 37,
      page_numbers: [36, 37, 38],
    }),
    'PDF · Pages 36–38'
  );
  assert.equal(
    formatCitationLocation({ type: 'pdf', page_number: 31, page_numbers: [31] }),
    'PDF · Page 31'
  );
  assert.equal(
    formatCitationLocation({
      type: 'pdf',
      page_number: 32,
      sliced_to_page: 32,
      page_numbers: [32, 33],
    }),
    'PDF · Page 32'
  );
});
