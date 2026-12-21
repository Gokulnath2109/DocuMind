import { useEffect, useState } from 'react';
import { evaluationService } from '../services/evaluationService';

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(isoString) {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function getStatusPillClass(status) {
  if (status === 'indexed') return 'status-pill status-pill--indexed';
  if (status === 'failed') return 'status-pill status-pill--failed';
  return 'status-pill status-pill--progress';
}

function pct(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(0)}%`;
}

const SUGGESTED_PROMPTS = [
  'Summarize the core concepts across my indexed documents.',
  'Compare the main methods or architectures discussed in the PDFs.',
  'List key definitions and cite their exact page numbers.',
];

export function DashboardView({
  documents,
  docsLoading,
  docsError,
  onRefreshDocs,
  conversations,
  convosLoading,
  convosError,
  onRefreshConvos,
  onNavigateTab,
  onSelectDocument,
  onSelectConversation,
  onCreateConversation,
  onAskSuggestedQuestion,
}) {
  const [latestEval, setLatestEval] = useState(null);

  useEffect(() => {
    let cancelled = false;
    evaluationService
      .listHistory()
      .then((items) => {
        if (!cancelled && Array.isArray(items) && items.length > 0) {
          setLatestEval(items[0]);
        }
      })
      .catch(() => {
        // Non-blocking insight widget
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const totalDocs = documents.length;
  const indexedDocs = documents.filter(
    (doc) => doc.processing_status === 'indexed'
  ).length;
  const failedDocs = documents.filter(
    (doc) => doc.processing_status === 'failed'
  ).length;
  const activeDocs = documents.filter(
    (doc) =>
      doc.processing_status !== 'indexed' &&
      doc.processing_status !== 'failed'
  ).length;

  const indexedRatio = totalDocs > 0 ? Math.round((indexedDocs / totalDocs) * 100) : 0;
  const radius = 32;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference - (indexedRatio / 100) * circumference;

  const recentDocuments = [...documents]
    .sort(
      (a, b) =>
        new Date(b.upload_timestamp || 0) - new Date(a.upload_timestamp || 0)
    )
    .slice(0, 5);

  const recentConversations = [...conversations]
    .sort((a, b) => new Date(b.updated_at || 0) - new Date(a.updated_at || 0))
    .slice(0, 4);

  const precisionVal =
    typeof latestEval?.retrieval?.aggregate_by_k?.[5]?.chunk_precision === 'number'
      ? latestEval.retrieval.aggregate_by_k[5].chunk_precision
      : null;
  const faithfulnessVal =
    typeof latestEval?.aggregate_faithfulness === 'number'
      ? latestEval.aggregate_faithfulness
      : null;
  const relevancyVal =
    typeof latestEval?.aggregate_answer_relevancy === 'number'
      ? latestEval.aggregate_answer_relevancy
      : null;

  return (
    <div className="dashboard">
      <div className="control-grid">
        {/* Left Column: Document Intelligence Status + Knowledge Base */}
        <div className="control-col">
          <section className="panel panel--illuminated" aria-label="Document Intelligence Status">
            <div className="panel__header">
              <h2 className="panel__title">
                <span className="hud-dot" aria-hidden="true" />
                Document Intelligence Status
              </h2>
              <button
                type="button"
                className="btn-refresh"
                onClick={onRefreshDocs}
                disabled={docsLoading}
              >
                {docsLoading ? 'Syncing...' : 'Sync'}
              </button>
            </div>

            <div className="ring-card">
              <div className="ring-wrap" aria-label={`Indexed ratio ${indexedRatio}%`}>
                <svg className="ring-svg" viewBox="0 0 78 78">
                  <circle className="ring-track" cx="39" cy="39" r={radius} />
                  <circle
                    className="ring-fill"
                    cx="39"
                    cy="39"
                    r={radius}
                    strokeDasharray={circumference}
                    strokeDashoffset={dashOffset}
                  />
                </svg>
                <div className="ring-center">
                  <span>{indexedRatio}%</span>
                  <small>Indexed</small>
                </div>
              </div>

              <div className="mini-metrics">
                <div className="mini-metric">
                  <span className="mini-metric__label">Total Docs</span>
                  <span className="mini-metric__val">
                    {docsLoading && totalDocs === 0 ? '—' : totalDocs}
                  </span>
                </div>
                <div className="mini-metric">
                  <span className="mini-metric__label">Indexed</span>
                  <span className="mini-metric__val stat-card__value--cyan">
                    {docsLoading && totalDocs === 0 ? '—' : indexedDocs}
                  </span>
                </div>
                <div className="mini-metric">
                  <span className="mini-metric__label">In Pipeline</span>
                  <span className="mini-metric__val stat-card__value--warning">
                    {docsLoading && totalDocs === 0 ? '—' : activeDocs}
                  </span>
                </div>
                <div className="mini-metric">
                  <span className="mini-metric__label">Failed</span>
                  <span className="mini-metric__val stat-card__value--danger">
                    {docsLoading && totalDocs === 0 ? '—' : failedDocs}
                  </span>
                </div>
              </div>
            </div>
          </section>

          <section className="panel" aria-label="Knowledge Base">
            <div className="panel__header">
              <h2 className="panel__title">Knowledge Base</h2>
              <div className="dashboard-panel__actions">
                <button
                  type="button"
                  className="btn btn--ghost btn--xs"
                  onClick={() => onNavigateTab('documents')}
                >
                  Manage All
                </button>
              </div>
            </div>

            {docsError && (
              <p className="feedback feedback--error" role="alert">
                {docsError}
              </p>
            )}

            {docsLoading && documents.length === 0 ? (
              <p className="empty-state">Loading knowledge base...</p>
            ) : recentDocuments.length === 0 ? (
              <div className="empty-state">
                <p>No documents indexed yet.</p>
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={() => onNavigateTab('documents')}
                >
                  Upload Document
                </button>
              </div>
            ) : (
              <ul className="dashboard-list">
                {recentDocuments.map((doc) => (
                  <li key={doc.document_id} className="dashboard-item">
                    <div className="dashboard-item__main">
                      <span
                        className="dashboard-item__title"
                        title={doc.original_filename}
                      >
                        {doc.original_filename}
                      </span>
                      <span className="dashboard-item__meta">
                        {doc.file_extension.replace('.', '').toUpperCase()} ·{' '}
                        {formatFileSize(doc.file_size)} ·{' '}
                        {formatTimestamp(doc.upload_timestamp)}
                      </span>
                    </div>
                    <div className="dashboard-item__side">
                      <span className={getStatusPillClass(doc.processing_status)}>
                        {doc.processing_status}
                      </span>
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={() => onSelectDocument(doc.document_id)}
                      >
                        Inspect
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>

        {/* Center Column: AI Research Assistant Command Panel + Processing Activity */}
        <div className="control-col">
          <section className="panel panel--command" aria-label="AI Research Assistant">
            <div className="panel__header">
              <h2 className="panel__title">
                <span className="hud-dot" aria-hidden="true" />
                AI Research Assistant
              </h2>
              <span className="panel__meta">
                {indexedDocs} source{indexedDocs === 1 ? '' : 's'} ready
              </span>
            </div>

            <div className="assistant-banner">
              <p className="assistant-banner__title">
                Grounded Multi-Turn Document Intelligence
              </p>
              <p className="assistant-banner__desc">
                Query your indexed vector collection using hybrid semantic + BM25
                retrieval with verifiable page-level citations.
              </p>
            </div>

            <div className="prompt-chips" aria-label="Suggested Prompts">
              {SUGGESTED_PROMPTS.map((promptText) => (
                <button
                  key={promptText}
                  type="button"
                  className="prompt-chip"
                  onClick={() =>
                    onAskSuggestedQuestion
                      ? onAskSuggestedQuestion(promptText)
                      : onCreateConversation()
                  }
                >
                  <span>{promptText}</span>
                  <span className="prompt-chip__arrow" aria-hidden="true">
                    →
                  </span>
                </button>
              ))}
            </div>

            <div className="dashboard-hero__actions">
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => onCreateConversation()}
              >
                + Launch AI Chat
              </button>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={() => onNavigateTab('documents')}
              >
                Upload & Index PDFs
              </button>
            </div>
          </section>

          <section className="panel" aria-label="Recent Conversations">
            <div className="panel__header">
              <h2 className="panel__title">Recent Research Threads</h2>
              <div className="dashboard-panel__actions">
                <button
                  type="button"
                  className="btn-refresh"
                  onClick={onRefreshConvos}
                  disabled={convosLoading}
                >
                  {convosLoading ? 'Loading...' : 'Refresh'}
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--xs"
                  onClick={() => onNavigateTab('chat')}
                >
                  Open Chat
                </button>
              </div>
            </div>

            {convosError && (
              <p className="feedback feedback--error" role="alert">
                {convosError}
              </p>
            )}

            {convosLoading && conversations.length === 0 ? (
              <p className="empty-state">Loading conversations...</p>
            ) : recentConversations.length === 0 ? (
              <div className="empty-state">
                <p>No research threads started yet.</p>
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={() => onCreateConversation()}
                >
                  Start First Thread
                </button>
              </div>
            ) : (
              <ul className="dashboard-list">
                {recentConversations.map((convo) => (
                  <li key={convo.conversation_id} className="dashboard-item">
                    <div className="dashboard-item__main">
                      <span
                        className="dashboard-item__title"
                        title={convo.title}
                      >
                        {convo.title}
                      </span>
                      <span className="dashboard-item__meta">
                        {convo.message_count} message
                        {convo.message_count === 1 ? '' : 's'} ·{' '}
                        {formatTimestamp(convo.updated_at)}
                      </span>
                    </div>
                    <div className="dashboard-item__side">
                      <button
                        type="button"
                        className="btn btn--primary btn--xs"
                        onClick={() =>
                          onSelectConversation(convo.conversation_id)
                        }
                      >
                        Resume
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>

        {/* Right Column: Retrieval Insights */}
        <div className="control-col">
          <section className="panel panel--violet" aria-label="Retrieval Insights">
            <div className="panel__header">
              <h2 className="panel__title">
                <span className="hud-dot hud-dot--violet" aria-hidden="true" />
                Retrieval Insights
              </h2>
              <button
                type="button"
                className="btn btn--ghost btn--xs"
                onClick={() => onNavigateTab('evaluation')}
              >
                Full Report
              </button>
            </div>

            {latestEval ? (
              <>
                <p className="panel__meta" style={{ marginTop: 0, marginBottom: '12px' }}>
                  Latest run: {latestEval.execution_mode} · {latestEval.dataset_id}
                </p>

                <div className="metric-bar-row">
                  <div className="metric-bar-row__top">
                    <span>Precision@5</span>
                    <strong>{pct(precisionVal)}</strong>
                  </div>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar-fill"
                      style={{
                        width: `${Math.round((precisionVal || 0) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="metric-bar-row">
                  <div className="metric-bar-row__top">
                    <span>Faithfulness</span>
                    <strong>{pct(faithfulnessVal)}</strong>
                  </div>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar-fill metric-bar-fill--success"
                      style={{
                        width: `${Math.round((faithfulnessVal || 0) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="metric-bar-row">
                  <div className="metric-bar-row__top">
                    <span>Answer Relevancy</span>
                    <strong>{pct(relevancyVal)}</strong>
                  </div>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar-fill metric-bar-fill--violet"
                      style={{
                        width: `${Math.round((relevancyVal || 0) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              </>
            ) : (
              <div className="empty-state">
                <p>No RAG evaluation benchmark recorded yet.</p>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => onNavigateTab('evaluation')}
                >
                  Open Evaluation Suite
                </button>
              </div>
            )}
          </section>

          <section className="panel" aria-label="Workspace Telemetry">
            <div className="panel__header">
              <h2 className="panel__title">Pipeline Telemetry</h2>
              <span className="panel__meta">Real-time</span>
            </div>
            <div className="mini-metrics">
              <div className="mini-metric">
                <span className="mini-metric__label">Conversations</span>
                <span className="mini-metric__val">{conversations.length}</span>
              </div>
              <div className="mini-metric">
                <span className="mini-metric__label">Vector Store</span>
                <span className="mini-metric__val stat-card__value--cyan">Qdrant</span>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
