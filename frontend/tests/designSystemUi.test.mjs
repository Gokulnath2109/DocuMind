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

function loadJsxComponent(relPath, mocks = {}) {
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

const { BackendStatusBadge } = loadJsxComponent('../src/components/BackendStatusBadge.jsx');
const { AppShell } = loadJsxComponent('../src/components/AppShell.jsx');
const { SettingsView } = loadJsxComponent('../src/components/SettingsView.jsx', {
  './BackendStatusBadge': { BackendStatusBadge },
});
const { DashboardView } = loadJsxComponent('../src/components/DashboardView.jsx', {
  '../services/evaluationService': {
    evaluationService: { listHistory: async () => [] },
  },
});

test('AppShell renders Sidebar navigation, user profile, header, and active tab state', () => {
  const html = renderToStaticMarkup(
    React.createElement(
      AppShell,
      {
        user: { name: 'Alice Johnson', email: 'alice@example.com' },
        activeTab: 'documents',
        onSelectTab: () => {},
        pageTitle: 'Documents',
        pageDescription: 'Manage your knowledge base.',
        backendStatus: 'connected',
        counts: { documents: 4, conversations: 2 },
        onLogout: () => {},
      },
      React.createElement('div', null, 'Workspace body')
    )
  );
  assert.equal(html.includes('DocuMind'), true);
  assert.equal(html.includes('Dashboard'), true);
  assert.equal(html.includes('Documents'), true);
  assert.equal(html.includes('AI Chat'), true);
  assert.equal(html.includes('Evaluation'), true);
  assert.equal(html.includes('Settings'), true);
  assert.equal(html.includes('Alice Johnson'), true);
  assert.equal(html.includes('System Online'), true);
  assert.equal(html.includes('Workspace body'), true);
});

test('SettingsView renders profile, RAG preferences, and backend status cleanly', () => {
  const html = renderToStaticMarkup(
    React.createElement(SettingsView, {
      user: { id: 'u-1', name: 'Alice Johnson', email: 'alice@example.com', is_active: true },
      healthStatus: 'connected',
      health: { app_name: 'DocuMind', version: '0.1.0', environment: 'development', status: 'ok' },
      chatPrefs: { searchMode: 'hybrid', provider: 'gemini', rerank: true },
      onSaveChatPrefs: () => {},
      onRefreshHealth: () => {},
      onLogout: () => {},
    })
  );
  assert.equal(html.includes('Account Profile'), true);
  assert.equal(html.includes('Default RAG Preferences'), true);
  assert.equal(html.includes('HttpOnly JWT + CSRF'), true);
  assert.equal(html.includes('Save Preferences'), true);
});

test('DashboardView renders all six required sections cleanly', () => {
  const html = renderToStaticMarkup(
    React.createElement(DashboardView, {
      documents: [
        {
          document_id: 'doc-1',
          original_filename: 'ml_book.pdf',
          file_extension: '.pdf',
          file_size: 1048576,
          upload_timestamp: '2026-12-20T10:00:00Z',
          processing_status: 'indexed',
        },
      ],
      docsLoading: false,
      docsError: null,
      onRefreshDocs: () => {},
      conversations: [
        {
          conversation_id: 'conv-1',
          title: 'ML Fundamentals',
          message_count: 4,
          updated_at: '2026-12-20T11:00:00Z',
        },
      ],
      convosLoading: false,
      convosError: null,
      onRefreshConvos: () => {},
      onNavigateTab: () => {},
      onSelectDocument: () => {},
      onSelectConversation: () => {},
      onCreateConversation: () => {},
      onAskSuggestedQuestion: () => {},
    })
  );
  assert.equal(html.includes('AI Research Assistant'), true);
  assert.equal(html.includes('Document Intelligence Status'), true);
  assert.equal(html.includes('Pipeline Telemetry'), true);
  assert.equal(html.includes('Knowledge Base'), true);
  assert.equal(html.includes('Recent Research Threads'), true);
  assert.equal(html.includes('Retrieval Insights'), true);
  assert.equal(html.includes('ml_book.pdf'), true);
  assert.equal(html.includes('ML Fundamentals'), true);
});
