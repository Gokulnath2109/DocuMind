import { useCallback, useEffect, useRef, useState } from 'react';
import { evaluationService } from '../services/evaluationService';
import { formatTimestamp } from '../utils/formatters';

function pct(val) {
  if (typeof val !== 'number') return '—';
  return `${(val * 100).toFixed(1)}%`;
}

export function EvaluationView() {
  const [report, setReport] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const reportRef = useRef(null);
  reportRef.current = report;

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await evaluationService.listHistory();
      setHistory(items || []);
      if (items && items.length > 0 && !reportRef.current) {
        const latest = await evaluationService.getReport(items[0].evaluation_id);
        setReport(latest);
      }
    } catch (err) {
      setError(err.message || 'Failed to load evaluation history.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleRunMockEvaluation = async () => {
    setRunning(true);
    setError(null);
    try {
      const result = await evaluationService.runEvaluation({
        k_values: [3, 5, 10],
        use_mock_judge: true,
        include_performance: true,
      });
      setReport(result);
      const items = await evaluationService.listHistory();
      setHistory(items || []);
    } catch (err) {
      setError(err.message || 'Failed to run RAG evaluation.');
    } finally {
      setRunning(false);
    }
  };

  const handleSelectHistory = async (evaluationId) => {
    setLoading(true);
    setError(null);
    try {
      const selected = await evaluationService.getReport(evaluationId);
      setReport(selected);
    } catch (err) {
      setError(err.message || 'Failed to load evaluation report.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="dashboard">
      <section className="panel panel--illuminated dashboard-hero" aria-label="RAG Evaluation">
        <div>
          <h2 className="panel__title">RAG Evaluation & Benchmarks</h2>
          <p className="dashboard-hero__subtitle">
            Inspect Retrieval Precision@K, Recall@K, Faithfulness, Answer Relevancy, and latency metrics.
          </p>
        </div>
        <div className="dashboard-hero__actions">
          <button
            type="button"
            className="btn btn--primary btn--sm"
            onClick={handleRunMockEvaluation}
            disabled={running}
          >
            {running ? 'Running Evaluation...' : 'Run Evaluation (Deterministic)'}
          </button>
          <button
            type="button"
            className="btn-refresh"
            onClick={loadHistory}
            disabled={loading}
          >
            Refresh
          </button>
        </div>
      </section>

      {error && (
        <p className="feedback feedback--error" role="alert">
          {error}
        </p>
      )}

      {report ? (
        <>
          <section className="stat-grid" aria-label="Evaluation Summary">
            <div className="stat-card">
              <span className="stat-card__label">Precision@5 (Chunk)</span>
              <strong className="stat-card__value stat-card__value--cyan">
                {pct(report.retrieval?.aggregate_by_k?.[5]?.chunk_precision)}
              </strong>
            </div>
            <div className="stat-card">
              <span className="stat-card__label">Recall@5 (Chunk)</span>
              <strong className="stat-card__value stat-card__value--violet">
                {pct(report.retrieval?.aggregate_by_k?.[5]?.chunk_recall)}
              </strong>
            </div>
            <div className="stat-card">
              <span className="stat-card__label">Faithfulness</span>
              <strong className="stat-card__value stat-card__value--success">
                {pct(report.aggregate_faithfulness)}
              </strong>
            </div>
            <div className="stat-card">
              <span className="stat-card__label">Answer Relevancy</span>
              <strong className="stat-card__value stat-card__value--success">
                {pct(report.aggregate_answer_relevancy)}
              </strong>
            </div>
          </section>

          <section className="panel" aria-label="Retrieval Metrics by K">
            <div className="panel__header">
              <h3 className="panel__title">
                Retrieval Metrics ({report.execution_mode})
              </h3>
              <span className="panel__meta">
                Dataset: {report.dataset_id} · MRR: {report.retrieval?.mean_mrr?.toFixed(3)}
              </span>
            </div>
            <div className="table-wrap">
              <table className="doc-table">
                <thead>
                  <tr>
                    <th>K</th>
                    <th>Chunk Precision@K</th>
                    <th>Chunk Recall@K</th>
                    <th>Doc Precision@K</th>
                    <th>Doc Recall@K</th>
                    <th>NDCG@K</th>
                  </tr>
                </thead>
                <tbody>
                  {(report.retrieval?.k_values || []).map((k) => {
                    const row = report.retrieval?.aggregate_by_k?.[k];
                    if (!row) return null;
                    return (
                      <tr key={k}>
                        <td>{k}</td>
                        <td>{pct(row.chunk_precision)}</td>
                        <td>{pct(row.chunk_recall)}</td>
                        <td>{pct(row.document_precision)}</td>
                        <td>{pct(row.document_recall)}</td>
                        <td>{pct(row.ndcg)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {report.performance?.metrics?.length > 0 && (
            <section className="panel" aria-label="Performance Measurements">
              <div className="panel__header">
                <h3 className="panel__title">Performance Measurements</h3>
                <span className="panel__meta">
                  Mode: {report.performance.execution_mode}
                </span>
              </div>
              <div className="table-wrap">
                <table className="doc-table">
                  <thead>
                    <tr>
                      <th>Operation</th>
                      <th>Count</th>
                      <th>Avg (ms)</th>
                      <th>Median (ms)</th>
                      <th>P95 (ms)</th>
                      <th>Failures</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.performance.metrics.map((m) => (
                      <tr key={m.operation}>
                        <td>{m.operation}</td>
                        <td>{m.count}</td>
                        <td>{m.avg_ms.toFixed(2)}</td>
                        <td>{m.median_ms.toFixed(2)}</td>
                        <td>{m.p95_ms.toFixed(2)}</td>
                        <td>{m.failures}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      ) : (
        <section className="panel">
          <p className="empty-state">
            {loading
              ? 'Loading evaluation reports...'
              : 'No evaluation runs recorded yet. Click "Run Evaluation (Deterministic)" above to generate a report.'}
          </p>
        </section>
      )}

      {history.length > 0 && (
        <section className="panel" aria-label="Evaluation History">
          <div className="panel__header">
            <h3 className="panel__title">Evaluation History ({history.length})</h3>
          </div>
          <div className="table-wrap">
            <table className="doc-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Mode</th>
                  <th>P@5</th>
                  <th>R@5</th>
                  <th>Faithfulness</th>
                  <th>Relevancy</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.evaluation_id}>
                    <td>{formatTimestamp(item.timestamp)}</td>
                    <td>{item.execution_mode}</td>
                    <td>{pct(item.mean_precision_at_5)}</td>
                    <td>{pct(item.mean_recall_at_5)}</td>
                    <td>{pct(item.aggregate_faithfulness)}</td>
                    <td>{pct(item.aggregate_answer_relevancy)}</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={() => handleSelectHistory(item.evaluation_id)}
                      >
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
