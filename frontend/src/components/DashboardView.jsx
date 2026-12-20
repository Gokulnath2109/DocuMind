import { formatFileSize, formatTimestamp } from '../utils/formatters';

function getStatusPillClass(status) {
  if (status === 'indexed') return 'status-pill status-pill--indexed';
  if (status && status.endsWith('_failed')) return 'status-pill status-pill--failed';
  if (['extracting', 'chunking', 'embedding', 'indexing'].includes(status)) {
    return 'status-pill status-pill--progress';
  }
  return 'status-pill';
}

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
}) {
  const totalDocs = documents.length;
  const indexedDocs = documents.filter(
    (doc) => doc.processing_status === 'indexed'
  ).length;
  const failedDocs = documents.filter((doc) =>
    doc.processing_status?.endsWith('_failed')
  ).length;
  const totalStorageBytes = documents.reduce(
    (sum, doc) => sum + (Number(doc.file_size) || 0),
    0
  );

  const recentDocuments = [...documents]
    .sort(
      (a, b) =>
        new Date(b.upload_timestamp).getTime() -
        new Date(a.upload_timestamp).getTime()
    )
    .slice(0, 5);

  const recentConversations = [...conversations]
    .sort(
      (a, b) =>
        new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime()
    )
    .slice(0, 5);

  return (
    <div className="dashboard">
      <section className="panel dashboard-hero" aria-label="Workspace Overview">
        <div>
          <h2 className="panel__title">Workspace Overview</h2>
          <p className="dashboard-hero__subtitle">
            Monitor indexed documents, storage usage, and recent RAG conversations.
          </p>
        </div>
        <div className="dashboard-hero__actions">
          <button
            type="button"
            className="btn btn--primary btn--sm"
            onClick={() => onCreateConversation()}
          >
            + New Chat
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={() => onNavigateTab('chat')}
          >
            Open Chat
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={() => onNavigateTab('documents')}
          >
            Manage Documents
          </button>
        </div>
      </section>

      <section className="stat-grid" aria-label="Document Statistics">
        <div className="stat-card">
          <span className="stat-card__label">Total Documents</span>
          <strong className="stat-card__value">
            {docsLoading && totalDocs === 0 ? '—' : totalDocs}
          </strong>
        </div>
        <div className="stat-card">
          <span className="stat-card__label">Indexed Ready</span>
          <strong className="stat-card__value stat-card__value--success">
            {docsLoading && totalDocs === 0 ? '—' : indexedDocs}
          </strong>
        </div>
        <div className="stat-card">
          <span className="stat-card__label">Failed Jobs</span>
          <strong
            className={`stat-card__value ${
              failedDocs > 0 ? 'stat-card__value--danger' : ''
            }`}
          >
            {docsLoading && totalDocs === 0 ? '—' : failedDocs}
          </strong>
        </div>
        <div className="stat-card">
          <span className="stat-card__label">Storage Used</span>
          <strong className="stat-card__value">
            {docsLoading && totalDocs === 0
              ? '—'
              : formatFileSize(totalStorageBytes)}
          </strong>
        </div>
      </section>

      <div className="dashboard-grid">
        <section className="panel" aria-label="Recent Documents">
          <div className="panel__header">
            <h3 className="panel__title">Recent Documents</h3>
            <div className="dashboard-panel__actions">
              <button
                type="button"
                className="btn-refresh"
                onClick={onRefreshDocs}
                disabled={docsLoading}
              >
                {docsLoading ? 'Loading...' : 'Refresh'}
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--xs"
                onClick={() => onNavigateTab('documents')}
              >
                View All
              </button>
            </div>
          </div>

          {docsError && (
            <p className="feedback feedback--error" role="alert">
              {docsError}
            </p>
          )}

          {docsLoading && documents.length === 0 ? (
            <p className="empty-state">Loading recent documents...</p>
          ) : recentDocuments.length === 0 ? (
            <div className="empty-state">
              <p>No documents uploaded yet.</p>
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => onNavigateTab('documents')}
              >
                Upload First Document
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
                      Details
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel" aria-label="Recent Conversations">
          <div className="panel__header">
            <h3 className="panel__title">Recent Conversations</h3>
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
            <p className="empty-state">Loading recent conversations...</p>
          ) : recentConversations.length === 0 ? (
            <div className="empty-state">
              <p>No conversations started yet.</p>
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => onCreateConversation()}
              >
                Start Conversation
              </button>
            </div>
          ) : (
            <ul className="dashboard-list">
              {recentConversations.map((convo) => (
                <li key={convo.conversation_id} className="dashboard-item">
                  <div className="dashboard-item__main">
                    <span className="dashboard-item__title" title={convo.title}>
                      {convo.title}
                    </span>
                    <span className="dashboard-item__meta">
                      {convo.message_count} messages ·{' '}
                      {formatTimestamp(convo.updated_at)}
                    </span>
                    {convo.last_message_preview && (
                      <span className="dashboard-item__preview">
                        {convo.last_message_preview}
                      </span>
                    )}
                  </div>
                  <div className="dashboard-item__side">
                    <button
                      type="button"
                      className="btn btn--ghost btn--xs"
                      onClick={() => onSelectConversation(convo.conversation_id)}
                    >
                      Open
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
