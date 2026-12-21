import { useState } from 'react';
import { BackendStatusBadge } from './BackendStatusBadge';

export function SettingsView({
  user,
  healthStatus,
  health,
  healthError,
  onRefreshHealth,
  chatPrefs,
  onSaveChatPrefs,
  onLogout,
}) {
  const [searchMode, setSearchMode] = useState(chatPrefs?.searchMode || 'hybrid');
  const [provider, setProvider] = useState(chatPrefs?.provider || '');
  const [rerank, setRerank] = useState(
    chatPrefs?.rerank !== undefined ? Boolean(chatPrefs.rerank) : true
  );
  const [savedNotice, setSavedNotice] = useState(null);

  const handleSave = (event) => {
    event.preventDefault();
    onSaveChatPrefs?.({ searchMode, provider, rerank });
    setSavedNotice('Default workspace chat preferences saved.');
    setTimeout(() => setSavedNotice(null), 3000);
  };

  const handleReset = () => {
    setSearchMode(chatPrefs?.searchMode || 'hybrid');
    setProvider(chatPrefs?.provider || '');
    setRerank(
      chatPrefs?.rerank !== undefined ? Boolean(chatPrefs.rerank) : true
    );
    setSavedNotice(null);
  };

  return (
    <div className="dashboard">
      <div className="settings-grid">
        <section className="panel" aria-label="Account Profile">
          <div className="panel__header">
            <h3 className="panel__title">Account Profile</h3>
            <span className="status-pill status-pill--indexed">
              {user?.is_active !== false ? 'Active' : 'Inactive'}
            </span>
          </div>

          <dl className="status-meta">
            <div>
              <dt>Full Name</dt>
              <dd>{user?.name || '—'}</dd>
            </div>
            <div>
              <dt>Email Address</dt>
              <dd>{user?.email || '—'}</dd>
            </div>
            <div>
              <dt>User ID</dt>
              <dd className="mono">{user?.id || '—'}</dd>
            </div>
            <div>
              <dt>Session Security</dt>
              <dd>HttpOnly JWT + CSRF</dd>
            </div>
          </dl>

          <div style={{ marginTop: 'var(--space-4)' }}>
            <button
              type="button"
              className="btn btn--danger btn--sm"
              onClick={onLogout}
            >
              Sign Out of Workspace
            </button>
          </div>
        </section>

        <section className="panel" aria-label="Default Chat Preferences">
          <div className="panel__header">
            <h3 className="panel__title">Default RAG Preferences</h3>
            <span className="panel__meta">Applied to new chat sessions</span>
          </div>

          <form className="settings-form" onSubmit={handleSave}>
            <label className="settings-field">
              <span className="settings-field__label">Default Search Mode</span>
              <select
                className="input"
                value={searchMode}
                onChange={(e) => setSearchMode(e.target.value)}
              >
                <option value="hybrid">Hybrid (BM25 + Semantic RRF)</option>
                <option value="semantic">Semantic (BGE Cosine)</option>
                <option value="keyword">Keyword (BM25)</option>
              </select>
              <span className="settings-field__hint">
                Controls retrieval mode used in the AI Chat workspace.
              </span>
            </label>

            <label className="settings-field">
              <span className="settings-field__label">Default LLM Provider</span>
              <select
                className="input"
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
              >
                <option value="">Backend Default (Gemini)</option>
                <option value="gemini">Gemini</option>
                <option value="ollama">Ollama (Qwen)</option>
              </select>
              <span className="settings-field__hint">
                Selects the preferred model provider for new questions.
              </span>
            </label>

            <label className="chat-checkbox">
              <input
                type="checkbox"
                checked={rerank}
                onChange={(e) => setRerank(e.target.checked)}
              />
              <span>Enable CrossEncoder reranking by default</span>
            </label>

            {savedNotice && (
              <p className="feedback--success" role="status">
                {savedNotice}
              </p>
            )}

            <div className="dashboard-hero__actions">
              <button type="submit" className="btn btn--primary btn--sm">
                Save Preferences
              </button>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={handleReset}
              >
                Cancel
              </button>
            </div>
          </form>
        </section>
      </div>

      <BackendStatusBadge
        status={healthStatus}
        health={health}
        error={healthError}
        onRefresh={onRefreshHealth}
      />
    </div>
  );
}
