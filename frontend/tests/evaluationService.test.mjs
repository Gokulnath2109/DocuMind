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
    calls.push({
      url,
      method: init.method || 'GET',
      headers: init.headers || {},
      body: init.body ? JSON.parse(init.body) : null,
    });
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    await evaluationService.getDataset();
    await evaluationService.getDataset('documind-eval-v2');
    await evaluationService.listDatasets();
    await evaluationService.runEvaluation({
      k_values: [3, 5],
      dataset_id: 'documind-eval-v2',
      use_real_retrieval: true,
      rerank: true,
      deduplicate: true,
      select_context: true,
      metadata_aware: true,
    });
    await evaluationService.listHistory();
    await evaluationService.getReport('eval-123');

    assert.equal(calls[0].url, '/api/evaluation/dataset');
    assert.equal(calls[1].url, '/api/evaluation/dataset?dataset_id=documind-eval-v2');
    assert.equal(calls[2].url, '/api/evaluation/datasets');
    assert.equal(calls[3].url, '/api/evaluation/run');
    assert.equal(calls[3].method, 'POST');
    assert.equal(calls[3].headers['X-CSRF-Token'], 'csrf-eval-test');
    assert.equal(calls[3].body.use_real_retrieval, true);
    assert.equal(calls[3].body.rerank, true);
    assert.equal(calls[3].body.deduplicate, true);
    assert.equal(calls[3].body.select_context, true);
    assert.equal(calls[3].body.metadata_aware, true);
    assert.equal(calls[4].url, '/api/evaluation/history');
    assert.equal(calls[5].url, '/api/evaluation/reports/eval-123');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('EvaluationView renders empty state cleanly in SSR', () => {
  const html = renderToStaticMarkup(React.createElement(EvaluationView));
  assert.equal(html.includes('RAG Evaluation'), true);
  assert.equal(html.includes('Run Evaluation (Deterministic)'), true);
  assert.equal(html.includes('Real Retrieval (Qdrant)'), true);
  assert.equal(html.includes('documind-eval-v2'), true);
});

test('EvaluationView renders unavailable ground-truth state for real retrieval', () => {
  const realReport = {
    evaluation_id: 'eval-real-1',
    execution_mode: 'mocked',
    dataset_id: 'documind-eval-v2',
    configuration: { retrieval_mode: 'real_retrieval_service' },
    aggregate_faithfulness: 0.9,
    aggregate_answer_relevancy: 0.91,
    aggregate_citation_correctness: 1.0,
    insufficient_context_accuracy: 1.0,
    retrieval: {
      total_queries: 2,
      k_values: [3, 5],
      ground_truth_available: false,
      unavailable_reason: 'Static dataset chunk IDs do not match live Qdrant UUIDs.',
      mean_mrr: null,
      constraint_accuracy: 0.85,
      document_scope_violation_rate: null,
      aggregate_by_k: {
        3: { k: 3, chunk_precision: null, chunk_recall: null, hit_rate: null, map_score: null, document_precision: null, document_recall: null, ndcg: null },
        5: { k: 5, chunk_precision: null, chunk_recall: null, hit_rate: null, map_score: null, document_precision: null, document_recall: null, ndcg: null },
      },
    },
    limitations: ['Static dataset chunk IDs do not match live Qdrant UUIDs.'],
    cases: [],
  };
  const html = renderToStaticMarkup(React.createElement(EvaluationView, { initialReport: realReport }));
  assert.equal(html.includes('Real Retrieval (Qdrant)'), true);
  assert.equal(html.includes('MRR: Unavailable'), true);
  assert.equal(html.includes('Evaluation Notes &amp; Limitations'), true);
  assert.equal(html.includes('Static dataset chunk IDs do not match live Qdrant UUIDs.'), true);
});

test('EvaluationView renders Module 4 metrics and case breakdown cleanly', () => {
  const mockReport = {
    evaluation_id: 'eval-m4-1',
    execution_mode: 'mocked',
    dataset_id: 'documind-eval-v2',
    dataset_version: '2.0.0',
    judge_provider: 'deterministic',
    created_at: '2026-12-22T00:00:00Z',
    total_cases: 2,
    passed_cases: 1,
    failed_cases: ['q-fail-1'],
    judge_failure_count: 0,
    aggregate_faithfulness: 0.92,
    aggregate_answer_relevancy: 0.95,
    aggregate_citation_correctness: 0.9,
    aggregate_citation_coverage: 0.88,
    insufficient_context_accuracy: 1.0,
    retrieval: {
      total_queries: 2,
      k_values: [3, 5],
      mean_mrr: 0.85,
      constraint_accuracy: 0.95,
      document_scope_violation_rate: 0.0,
      duplicate_context_rate: 0.0,
      irrelevant_context_rate: 0.05,
      context_utilization: 0.8,
      aggregate_by_k: {
        3: { k: 3, chunk_precision: 0.75, chunk_recall: 0.9, hit_rate: 1.0, map_score: 0.82, document_precision: 1.0, document_recall: 1.0, ndcg: 0.87 },
        5: { k: 5, chunk_precision: 0.65, chunk_recall: 1.0, hit_rate: 1.0, map_score: 0.85, document_precision: 1.0, document_recall: 1.0, ndcg: 0.9 },
      },
    },
    performance: {
      execution_mode: 'mocked',
      metrics: [
        {
          operation: 'retrieval',
          count: 3,
          warmup_count: 1,
          concurrency: 1,
          avg_ms: 1.5,
          median_ms: 1.4,
          p95_ms: 2.3,
          qps: 666.7,
          failures: 0,
        },
      ],
    },
    cases: [
      {
        query_id: 'q-pass-1',
        question: 'What is Python?',
        category: 'factual',
        passed: true,
        failure_reasons: [],
        faithfulness: { score: 1.0, judge_status: 'ok' },
        answer_relevancy: { score: 1.0, judge_status: 'ok' },
        citation: { citation_correctness: 1.0, citation_coverage: 1.0 },
      },
      {
        query_id: 'q-fail-1',
        question: 'Explain Quantum Gravity?',
        category: 'insufficient_context',
        passed: false,
        failure_reasons: ['citation_correctness_below_threshold'],
        faithfulness: { score: 0.5, judge_status: 'ok' },
        answer_relevancy: { score: 0.5, judge_status: 'ok' },
        citation: { citation_correctness: 0.0, citation_coverage: 0.0 },
      },
    ],
  };

  const html = renderToStaticMarkup(React.createElement(EvaluationView, { initialReport: mockReport }));
  assert.equal(html.includes('Citation Correctness'), true);
  assert.equal(html.includes('Constraint Accuracy'), true);
  assert.equal(html.includes('Scope Violations'), true);
  assert.equal(html.includes('Insufficient-Context Acc'), true);
  assert.equal(html.includes('q-pass-1'), true);
  assert.equal(html.includes('q-fail-1'), true);
  assert.equal(html.includes('citation_correctness_below_threshold'), true);
  assert.equal(html.includes('666.7'), true);
});
