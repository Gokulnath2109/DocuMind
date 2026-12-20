import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { transformSync } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

globalThis.document = { cookie: 'documind_csrf_token=csrf-eval-test' };
globalThis.window = { dispatchEvent: () => {} };
globalThis.CustomEvent = class CustomEvent {
  constructor(name) {
    this.type = name;
    this.name = name;
  }
};

const { evaluationService } = await import('../src/services/evaluationService.js');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const evalViewPath = path.resolve(__dirname, '../src/components/EvaluationView.jsx');
const require = createRequire(evalViewPath);
const evalViewSrc = fs.readFileSync(evalViewPath, 'utf8');
const { code: compiledCjs } = transformSync(evalViewSrc, {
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
const { EvaluationView } = cjsModule.exports;

test('evaluationService constructs dataset, run, history, and report requests with CSRF', async () => {
  const origFetch = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method || 'GET', headers: init.headers || {} });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    await evaluationService.getDataset();
    await evaluationService.runEvaluation({ k_values: [3, 5] });
    await evaluationService.listHistory();
    await evaluationService.getReport('eval-123');

    assert.equal(calls[0].url, '/api/evaluation/dataset');
    assert.equal(calls[1].url, '/api/evaluation/run');
    assert.equal(calls[1].method, 'POST');
    assert.equal(calls[1].headers['X-CSRF-Token'], 'csrf-eval-test');
    assert.equal(calls[2].url, '/api/evaluation/history');
    assert.equal(calls[3].url, '/api/evaluation/reports/eval-123');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('EvaluationView renders empty state cleanly in SSR', () => {
  const html = renderToStaticMarkup(React.createElement(EvaluationView));
  assert.equal(html.includes('RAG Evaluation'), true);
  assert.equal(html.includes('Run Evaluation (Deterministic)'), true);
});
