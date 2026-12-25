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

test('ChatPanel surfaces truncation and invalid-citation warnings on sufficient/partial answers', () => {
  const html = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'c1', title: 'Test' },
      messages: [
        {
          message_id: 'm1',
          role: 'assistant',
          content: 'Equation (10.16b) is the mean update [Source 1] [Source 99].',
          context_sufficiency: 'sufficient',
          warnings: [
            'Answer referenced non-existent source numbers: [99].',
            'Generation was truncated (finish_reason=MAX_TOKENS); the answer may be incomplete.',
          ],
          generation_metadata: { finish_reason: 'MAX_TOKENS' },
          sources: [],
        },
      ],
      documents: [],
      draft: '',
      onDraftChange: () => {},
      onSendMessage: async () => {},
    })
  );

  assert.match(html, /non-existent source numbers: \[99\]/);
  assert.match(html, /truncated/i);
});

test('ChatPanel surfaces fallback truncation warning from finish_reason even when warnings is empty', () => {
  const html = renderToStaticMarkup(
    React.createElement(ChatPanel, {
      conversation: { conversation_id: 'c1', title: 'Test' },
      messages: [
        {
          message_id: 'm2',
          role: 'assistant',
          content: 'Partial answer [Source 1]',
          context_sufficiency: 'sufficient',
          warnings: [],
          generation_metadata: { finish_reason: 'MAX_TOKENS' },
          sources: [],
        },
      ],
      documents: [],
      draft: '',
      onDraftChange: () => {},
      onSendMessage: async () => {},
    })
  );

  assert.match(html, /Generation was truncated; the answer may be incomplete\./);
});
