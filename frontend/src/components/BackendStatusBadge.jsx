export function BackendStatusBadge({ status, health, error, onRefresh }) {
  const statusConfig = {
    checking: {
      label: 'Checking connection...',
      className: 'status-badge--checking',
    },
    connected: {
      label: 'Backend Connected',
      className: 'status-badge--connected',
    },
    disconnected: {
      label: 'Backend Disconnected',
      className: 'status-badge--disconnected',
    },
  };

  const current = statusConfig[status] || statusConfig.disconnected;

  return (
    <section className="status-card" aria-live="polite">
      <div className="status-card__header">
        <span className={`status-badge ${current.className}`}>
          <span className="status-badge__dot" />
          {current.label}
        </span>
        <button
          type="button"
          className="btn-refresh"
          onClick={onRefresh}
          disabled={status === 'checking'}
        >
          {status === 'checking' ? 'Checking...' : 'Retry'}
        </button>
      </div>

      {status === 'connected' && health && (
        <dl className="status-meta">
          <div>
            <dt>Service</dt>
            <dd>{health.app_name}</dd>
          </div>
          <div>
            <dt>Version</dt>
            <dd>{health.version}</dd>
          </div>
          <div>
            <dt>Environment</dt>
            <dd>{health.environment}</dd>
          </div>
          <div>
            <dt>Status</dt>
            <dd>{health.status}</dd>
          </div>
        </dl>
      )}

      {status === 'disconnected' && error && (
        <p className="status-error">{error}</p>
      )}
    </section>
  );
}
