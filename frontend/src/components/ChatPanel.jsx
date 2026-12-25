import { useEffect, useRef, useState } from 'react';
import { getDocumentFileUrl } from '../services/documentService';
import { MarkdownRenderer } from './MarkdownRenderer';

export function extractCitedSourceNumbers(text) {
  const cited = new Set();
  if (!text) return cited;
  const regex = /\[Source\s+(\d+)\]/gi;
  let match;
  while ((match = regex.exec(text)) !== null) {
    const num = Number.parseInt(match[1], 10);
    if (Number.isFinite(num)) cited.add(num);
  }
  return cited;
}

function getCitationPageNumber(meta) {
  if (!meta) return null;
  if (meta.sliced_to_page != null) return meta.sliced_to_page;
  if (meta.page_number != null) return meta.page_number;
  if (Array.isArray(meta.page_numbers) && meta.page_numbers.length > 0) {
    return meta.page_numbers[0];
  }
  return null;
}

export function formatCitationLocation(meta) {
  if (!meta) return '';
  const parts = [];
  if (meta.type) parts.push(meta.type.toUpperCase());
  if (meta.sliced_to_page != null) {
    parts.push(`Page ${meta.sliced_to_page}`);
  } else if (Array.isArray(meta.page_numbers) && meta.page_numbers.length > 1) {
    const minP = Math.min(...meta.page_numbers);
    const maxP = Math.max(...meta.page_numbers);
    parts.push(minP !== maxP ? `Pages ${minP}–${maxP}` : `Page ${minP}`);
  } else if (meta.page_number != null) {
    parts.push(`Page ${meta.page_number}`);
  }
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
  documents = [],
  draft = '',
  onDraftChange,
  detailLoading,
  sending,
  error,
  defaultPrefs,
  showSourcesRail = true,
  onToggleSourcesRail,
  onSendMessage,
  onStopGeneration,
  onClearMessages,
}) {
  const [searchMode, setSearchMode] = useState(defaultPrefs?.searchMode || 'hybrid');
  const [provider, setProvider] = useState(defaultPrefs?.provider ?? '');
  const [rerank, setRerank] = useState(defaultPrefs?.rerank ?? true);
  const [selectedDocumentId, setSelectedDocumentId] = useState('');
  const [expandedSources, setExpandedSources] = useState({});
  const [expandedChunks, setExpandedChunks] = useState({});
  const [citationNotice, setCitationNotice] = useState(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  const toggleSources = (messageId) => {
    setExpandedSources((prev) => ({ ...prev, [messageId]: !prev[messageId] }));
  };

  const toggleChunkExcerpt = (chunkId) => {
    setExpandedChunks((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  const indexedDocuments = documents.filter(
    (doc) => doc.processing_status === 'indexed'
  );

  const submitQuestion = async () => {
    if (!draft.trim() || sending) return;
    await onSendMessage(draft, {
      search_mode: searchMode,
      provider: provider || null,
      rerank,
      select_context: true,
      filters: selectedDocumentId ? { document_id: selectedDocumentId } : null,
    });
  };

  const handleSelectDisambiguationDocument = async (candidate, pendingQuestion) => {
    if (!candidate?.document_id || !pendingQuestion?.trim() || sending) return;
    setSelectedDocumentId(candidate.document_id);
    await onSendMessage(pendingQuestion, {
      search_mode: searchMode,
      provider: provider || null,
      rerank,
      select_context: true,
      filters: { document_id: candidate.document_id },
    });
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    await submitQuestion();
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submitQuestion();
    }
  };

  const handleOpenCitation = async (src) => {
    setCitationNotice(null);
    const docType = src?.source_metadata?.type?.toLowerCase();
    const pageNo = getCitationPageNumber(src.source_metadata);
    const fileUrl = getDocumentFileUrl(src.document_id, pageNo);

    if (docType && docType !== 'pdf') {
      setCitationNotice({
        type: 'info',
        message: `Source ${src.source_number} is a ${docType.toUpperCase()} document (page-level PDF preview is only available for PDFs).`,
        fallbackUrl: fileUrl,
      });
      return;
    }

    try {
      const resp = await fetch(fileUrl.split('#')[0], {
        method: 'GET',
        credentials: 'include',
      });
      if (resp.status === 401) {
        window.dispatchEvent(new CustomEvent('documind:unauthorized'));
        setCitationNotice({
          type: 'error',
          message: 'Your session has expired. Please log in again to open this PDF.',
        });
        return;
      }
      if (resp.status === 404) {
        setCitationNotice({
          type: 'error',
          message:
            'The cited PDF is no longer available (it may have been deleted).',
        });
        return;
      }
      if (!resp.ok) {
        setCitationNotice({
          type: 'error',
          message: `Unable to load cited PDF (status ${resp.status}).`,
        });
        return;
      }

      const opened = window.open(fileUrl, '_blank', 'noopener,noreferrer');
      if (!opened) {
        setCitationNotice({
          type: 'info',
          message: 'Popup blocked by browser. Use the direct link to open the PDF.',
          fallbackUrl: fileUrl,
        });
      }
    } catch {
      setCitationNotice({
        type: 'error',
        message: 'Network error while verifying the cited PDF file.',
      });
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
            aria-label="Document scope"
            className="chat-select"
            value={selectedDocumentId}
            onChange={(e) => setSelectedDocumentId(e.target.value)}
            disabled={sending}
          >
            <option value="">All Documents</option>
            {indexedDocuments.map((doc) => (
              <option key={doc.document_id} value={doc.document_id}>
                {doc.original_filename}
              </option>
            ))}
          </select>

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

          {onToggleSourcesRail && (
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={onToggleSourcesRail}
            >
              {showSourcesRail ? 'Hide Sources' : 'Show Sources'}
            </button>
          )}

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

      {error && (
        <div className="chat-error" role="alert">
          {error}
        </div>
      )}

      {citationNotice && (
        <div
          className={
            citationNotice.type === 'error'
              ? 'chat-error'
              : 'chat-warning chat-warning--partial'
          }
          role="status"
        >
          <span>{citationNotice.message}</span>{' '}
          {citationNotice.fallbackUrl && (
            <a
              href={citationNotice.fallbackUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="chat-citations__link"
            >
              Open Document
            </a>
          )}
        </div>
      )}

      <div className="chat-messages">
        {detailLoading ? (
          <p className="chat-empty">Loading conversation history...</p>
        ) : messages.length === 0 ? (
          <div className="chat-empty">
            <p className="chat-empty__title">Start a document-grounded conversation</p>
            <p className="chat-empty__hint">
              Ask a question below. Press Enter to send or Shift+Enter for a new
              line.
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === 'user';
            const showSources = Boolean(expandedSources[msg.message_id]);
            const sufficiency =
              msg.context_sufficiency ||
              (msg.insufficient_context ? 'insufficient' : 'sufficient');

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
                  {!isUser && msg.isStreaming && (
                    <span className="chat-badge chat-badge--info">
                      Streaming...
                    </span>
                  )}
                  {!isUser && msg.isStopped && (
                    <span className="chat-badge">Stopped</span>
                  )}
                  {isUser && msg.rewritten_query && (
                    <span className="chat-badge chat-badge--info">
                      Rewritten query: {msg.rewritten_query}
                    </span>
                  )}
                </div>

                {!isUser && !msg.isStreaming && sufficiency === 'insufficient' && (
                  <div className="chat-warning">
                    Insufficient context in retrieved documents
                    {msg.warnings?.length ? `: ${msg.warnings[0]}` : '.'}
                  </div>
                )}

                {!isUser && !msg.isStreaming && sufficiency === 'partial' && (
                  <div className="chat-warning chat-warning--partial">
                    Partial context: Answer is limited to facts found in your
                    documents; missing details were not inferred.
                  </div>
                )}

                {!isUser &&
                  !msg.isStreaming &&
                  sufficiency !== 'insufficient' &&
                  (() => {
                    const extraWarnings = (msg.warnings || []).filter(
                      (w) =>
                        w &&
                        !w.includes('partially answered the question')
                    );
                    const finishReason = String(
                      msg.generation_metadata?.finish_reason || ''
                    ).toLowerCase();
                    const isTruncated =
                      finishReason === 'max_tokens' ||
                      finishReason === 'length' ||
                      finishReason.includes('max_token');
                    if (
                      isTruncated &&
                      !extraWarnings.some((w) =>
                        w.toLowerCase().includes('truncated')
                      )
                    ) {
                      extraWarnings.unshift(
                        'Generation was truncated; the answer may be incomplete.'
                      );
                    }
                    if (extraWarnings.length === 0) return null;
                    return (
                      <div className="chat-warning chat-warning--partial">
                        {extraWarnings.join(' ')}
                      </div>
                    );
                  })()}

                <div className="chat-message__content">
                  {isUser ? (
                    msg.content
                  ) : msg.content ? (
                    <MarkdownRenderer
                      content={msg.content}
                      sources={msg.sources}
                      onOpenCitation={handleOpenCitation}
                    />
                  ) : (
                    <span className="chat-streaming-cursor">
                      Retrieving context and generating answer...
                    </span>
                  )}
                </div>

                {!isUser &&
                  !msg.isStreaming &&
                  Array.isArray(msg.disambiguation_candidates) &&
                  msg.disambiguation_candidates.length > 0 && (
                    <div
                      className="chat-disambiguation"
                      role="group"
                      aria-label="Select matching document"
                    >
                      <span className="chat-disambiguation__label">
                        Choose a document to continue:
                      </span>
                      <div className="chat-disambiguation__actions">
                        {msg.disambiguation_candidates.map((cand) => (
                          <button
                            key={cand.document_id}
                            type="button"
                            className="btn btn--secondary btn--xs"
                            disabled={sending}
                            onClick={() =>
                              handleSelectDisambiguationDocument(
                                cand,
                                msg.pending_question
                              )
                            }
                          >
                            {cand.filename}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                {!isUser && msg.sources && msg.sources.length > 0 && (() => {
                  const citedNumbers = extractCitedSourceNumbers(msg.content);
                  const citedCount = msg.sources.filter((s) =>
                    citedNumbers.has(s.source_number)
                  ).length;

                  return (
                    <div className="chat-citations">
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={() => toggleSources(msg.message_id)}
                      >
                        {showSources
                          ? `Hide Retrieved Context (${msg.sources.length})`
                          : `Retrieved Context (${msg.sources.length}${
                              citedCount > 0 ? ` · ${citedCount} cited` : ''
                            })`}
                      </button>

                      {showSources && (
                        <ul className="chat-citations__list">
                          {msg.sources.map((src) => {
                            const pageNo = getCitationPageNumber(src.source_metadata);
                            const isPdf =
                              !src.source_metadata?.type ||
                              src.source_metadata.type.toLowerCase() === 'pdf';
                            const isCited = citedNumbers.has(src.source_number);
                            const hasFullContent =
                              typeof src.content === 'string' &&
                              src.content.length > (src.content_preview?.length || 0);
                            const isChunkExpanded = Boolean(expandedChunks[src.chunk_id]);

                            return (
                              <li key={src.chunk_id} className="chat-citations__item">
                                <div className="chat-citations__header">
                                  <button
                                    type="button"
                                    className="chat-citations__link chat-inline-cite--btn"
                                    onClick={() => handleOpenCitation(src)}
                                  >
                                    <strong>[Source {src.source_number}]</strong>
                                  </button>
                                  <span
                                    className={
                                      isCited
                                        ? 'chat-badge chat-badge--info'
                                        : 'chat-badge'
                                    }
                                  >
                                    {isCited ? 'Cited' : 'Retrieved · Uncited'}
                                  </span>
                                  <span>
                                    {formatCitationLocation(src.source_metadata)}
                                  </span>
                                  {(src.source_metadata?.section || src.source_metadata?.chapter) && (
                                    <span className="chat-badge">
                                      {src.source_metadata.section || src.source_metadata.chapter}
                                    </span>
                                  )}
                                  {src.source_metadata?.content_type && (
                                    <span className="chat-badge">
                                      {src.source_metadata.content_type}
                                    </span>
                                  )}
                                  <span>
                                    Score: {src.similarity_score.toFixed(3)}
                                  </span>
                                  {hasFullContent && (
                                    <button
                                      type="button"
                                      className="btn btn--ghost btn--xs"
                                      onClick={() => toggleChunkExcerpt(src.chunk_id)}
                                    >
                                      {isChunkExpanded ? 'Show Preview' : 'Show Full Excerpt'}
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className="btn btn--ghost btn--xs"
                                    onClick={() => handleOpenCitation(src)}
                                  >
                                    {isPdf && pageNo != null
                                      ? `Open PDF (Page ${pageNo})`
                                      : 'Open Document'}
                                  </button>
                                </div>
                                <div className="chat-citations__ids">
                                  Doc: {src.document_id} · Chunk: {src.chunk_id}
                                </div>
                                <p className="chat-citations__preview">
                                  {isChunkExpanded && hasFullContent
                                    ? src.content
                                    : src.content_preview}
                                </p>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                  );
                })()}
              </div>
            );
          })
        )}
        <div ref={messagesEndRef} />
      </div>

      <form className="chat-input-form" onSubmit={handleSubmit}>
        <textarea
          rows={2}
          className="chat-input chat-textarea"
          placeholder="Ask a question (Enter to send, Shift+Enter for newline)..."
          value={draft}
          onChange={(e) => onDraftChange?.(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={sending}
        />
        {sending ? (
          <button
            type="button"
            className="btn-danger"
            onClick={onStopGeneration}
          >
            Stop
          </button>
        ) : (
          <button
            type="submit"
            className="btn btn--primary"
            disabled={!draft.trim()}
          >
            Send
          </button>
        )}
      </form>
    </section>
  );
}
