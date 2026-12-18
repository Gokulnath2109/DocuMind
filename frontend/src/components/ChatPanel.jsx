import { useState } from 'react';

function formatCitationLocation(meta) {
  if (!meta) return '';
  const parts = [];
  if (meta.type) parts.push(meta.type.toUpperCase());
  if (meta.page_number != null) parts.push(`Page ${meta.page_number}`);
  if (meta.slide_number != null) parts.push(`Slide ${meta.slide_number}`);
  if (meta.sheet_name) parts.push(`Sheet: ${meta.sheet_name}`);
  if (meta.line_start != null) {
    parts.push(
      meta.line_end && meta.line_end !== meta.line_start
        ? `Lines ${meta.line_start}-${meta.line_end}`
        : `Line ${meta.line_start}`
    );
  }
  return parts.join(' · ');
}

export function ChatPanel({
  conversation,
  messages,
  detailLoading,
  sending,
  error,
  onSendMessage,
  onClearMessages,
}) {
  const [question, setQuestion] = useState('');
  const [searchMode, setSearchMode] = useState('hybrid');
  const [provider, setProvider] = useState('');
  const [rerank, setRerank] = useState(true);
  const [expandedSources, setExpandedSources] = useState({});

  const toggleSources = (messageId) => {
    setExpandedSources((prev) => ({ ...prev, [messageId]: !prev[messageId] }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (!question.trim() || sending) return;
    const ok = await onSendMessage(question, {
      search_mode: searchMode,
      provider: provider || null,
      rerank,
      select_context: true,
    });
    if (ok) {
      setQuestion('');
    }
  };

  return (
    <section className="chat-main">
      <div className="chat-main__header">
        <div>
          <h2 className="chat-main__title">
            {conversation ? conversation.title : 'Conversational RAG'}
          </h2>
          <p className="chat-main__subtitle">
            Ask multi-turn questions grounded in your indexed documents.
          </p>
        </div>

        <div className="chat-main__controls">
          <select
            aria-label="Search mode"
            className="chat-select"
            value={searchMode}
            onChange={(e) => setSearchMode(e.target.value)}
            disabled={sending}
          >
            <option value="hybrid">Hybrid</option>
            <option value="semantic">Semantic</option>
            <option value="keyword">Keyword</option>
          </select>

          <select
            aria-label="LLM provider"
            className="chat-select"
            value={provider}
            onChange={(e) => setProvider(e.target.value)}
            disabled={sending}
          >
            <option value="">Default Provider</option>
            <option value="gemini">Gemini</option>
            <option value="ollama">Ollama (Qwen)</option>
          </select>

          <label className="chat-checkbox">
            <input
              type="checkbox"
              checked={rerank}
              onChange={(e) => setRerank(e.target.checked)}
              disabled={sending}
            />
            <span>Rerank</span>
          </label>

          {conversation && messages.length > 0 && (
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => onClearMessages(conversation.conversation_id)}
              disabled={sending}
            >
              Clear Chat
            </button>
          )}
        </div>
      </div>

      {error && <div className="chat-error">{error}</div>}

      <div className="chat-messages">
        {detailLoading ? (
          <p className="chat-empty">Loading conversation history...</p>
        ) : messages.length === 0 ? (
          <div className="chat-empty">
            <p className="chat-empty__title">Start a document-grounded conversation</p>
            <p className="chat-empty__hint">
              Ask a question below. Follow-up questions automatically resolve
              references from previous turns and retrieve fresh document
              evidence.
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === 'user';
            const showSources = Boolean(expandedSources[msg.message_id]);

            return (
              <div
                key={msg.message_id}
                className={`chat-message ${
                  isUser ? 'chat-message--user' : 'chat-message--assistant'
                }`}
              >
                <div className="chat-message__meta">
                  <span className="chat-message__role">
                    {isUser ? 'You' : 'DocuMind'}
                  </span>
                  {!isUser && msg.provider && (
                    <span className="chat-badge">
                      {msg.provider}
                      {msg.model ? ` · ${msg.model}` : ''}
                    </span>
                  )}
                  {isUser && msg.rewritten_query && (
                    <span className="chat-badge chat-badge--info">
                      Rewritten query: {msg.rewritten_query}
                    </span>
                  )}
                </div>

                {!isUser && msg.insufficient_context && (
                  <div className="chat-warning">
                    Insufficient context in retrieved documents
                    {msg.warnings?.length ? `: ${msg.warnings[0]}` : '.'}
                  </div>
                )}

                <div className="chat-message__content">{msg.content}</div>

                {!isUser && msg.sources && msg.sources.length > 0 && (
                  <div className="chat-citations">
                    <button
                      type="button"
                      className="btn btn--ghost btn--xs"
                      onClick={() => toggleSources(msg.message_id)}
                    >
                      {showSources
                        ? `Hide Sources (${msg.sources.length})`
                        : `View Sources (${msg.sources.length})`}
                    </button>

                    {showSources && (
                      <ul className="chat-citations__list">
                        {msg.sources.map((src) => (
                          <li key={src.chunk_id} className="chat-citations__item">
                            <div className="chat-citations__header">
                              <strong>[Source {src.source_number}]</strong>
                              <span>
                                {formatCitationLocation(src.source_metadata)}
                              </span>
                              <span>
                                Score: {src.similarity_score.toFixed(3)}
                              </span>
                            </div>
                            <div className="chat-citations__ids">
                              Doc: {src.document_id} · Chunk: {src.chunk_id}
                            </div>
                            <p className="chat-citations__preview">
                              {src.content_preview}
                            </p>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}

        {sending && (
          <div className="chat-message chat-message--assistant chat-message--loading">
            Retrieving relevant chunks and generating answer...
          </div>
        )}
      </div>

      <form className="chat-input-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask a question or follow-up about your documents..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={sending}
        />
        <button
          type="submit"
          className="btn btn--primary"
          disabled={sending || !question.trim()}
        >
          {sending ? 'Sending...' : 'Send'}
        </button>
      </form>
    </section>
  );
}
