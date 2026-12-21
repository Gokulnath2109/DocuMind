import { useState } from 'react';

export function ConversationSidebar({
  conversations,
  documents = [],
  activeConversationId,
  loading,
  deletingId,
  onSelect,
  onCreate,
  onRename,
  onDelete,
}) {
  const [editingId, setEditingId] = useState(null);
  const [draftTitle, setDraftTitle] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filteredConversations = normalizedQuery
    ? conversations.filter(
        (c) =>
          (c.title || '').toLowerCase().includes(normalizedQuery) ||
          (c.last_message_preview || '').toLowerCase().includes(normalizedQuery)
      )
    : conversations;

  const indexedDocs = documents
    .filter((doc) => doc.processing_status === 'indexed')
    .slice(0, 6);

  const startRename = (event, convo) => {
    event.stopPropagation();
    setEditingId(convo.conversation_id);
    setDraftTitle(convo.title);
  };

  const submitRename = async (event, conversationId) => {
    event.preventDefault();
    event.stopPropagation();
    const ok = await onRename(conversationId, draftTitle);
    if (ok) {
      setEditingId(null);
    }
  };

  const cancelRename = (event) => {
    event.stopPropagation();
    setEditingId(null);
  };

  const handleDelete = (event, conversationId) => {
    event.stopPropagation();
    onDelete(conversationId);
  };

  return (
    <aside className="chat-sidebar">
      <div className="chat-sidebar__header">
        <h2 className="chat-sidebar__title">Conversations</h2>
        <button
          type="button"
          className="btn btn--primary btn--sm"
          onClick={() => onCreate()}
        >
          + New Chat
        </button>
      </div>

      <div className="chat-sidebar__search">
        <input
          type="search"
          className="input"
          placeholder="Search threads..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          aria-label="Search conversations"
        />
      </div>

      {loading && conversations.length === 0 ? (
        <p className="chat-sidebar__empty">Loading conversations...</p>
      ) : filteredConversations.length === 0 ? (
        <p className="chat-sidebar__empty">
          {normalizedQuery
            ? 'No matching conversations.'
            : 'No conversations yet. Start a new chat or ask a question.'}
        </p>
      ) : (
        <ul className="chat-sidebar__list">
          {filteredConversations.map((convo) => {
            const isActive = convo.conversation_id === activeConversationId;
            const isEditing = editingId === convo.conversation_id;
            const isDeleting = deletingId === convo.conversation_id;

            return (
              <li
                key={convo.conversation_id}
                className={`chat-sidebar__item ${isActive ? 'is-active' : ''}`}
                onClick={() => {
                  if (!isDeleting) onSelect(convo.conversation_id);
                }}
              >
                {isEditing ? (
                  <form
                    className="chat-sidebar__rename-form"
                    onSubmit={(e) => submitRename(e, convo.conversation_id)}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <input
                      type="text"
                      className="chat-sidebar__rename-input"
                      value={draftTitle}
                      onChange={(e) => setDraftTitle(e.target.value)}
                      autoFocus
                      maxLength={120}
                    />
                    <div className="chat-sidebar__rename-actions">
                      <button type="submit" className="btn btn--primary btn--xs">
                        Save
                      </button>
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={cancelRename}
                      >
                        Cancel
                      </button>
                    </div>
                  </form>
                ) : (
                  <>
                    <div className="chat-sidebar__item-top">
                      <span className="chat-sidebar__item-title">
                        {convo.title}
                      </span>
                      <span className="chat-sidebar__count">
                        {convo.message_count}
                      </span>
                    </div>
                    {convo.last_message_preview && (
                      <p className="chat-sidebar__preview">
                        {convo.last_message_preview}
                      </p>
                    )}
                    <div className="chat-sidebar__item-actions">
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={(e) => startRename(e, convo)}
                      >
                        Rename
                      </button>
                      <button
                        type="button"
                        className="btn btn--danger btn--xs"
                        onClick={(e) => handleDelete(e, convo.conversation_id)}
                        disabled={isDeleting}
                      >
                        {isDeleting ? 'Deleting...' : 'Delete'}
                      </button>
                    </div>
                  </>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {indexedDocs.length > 0 && (
        <div className="chat-sidebar__docs" aria-label="Indexed Documents">
          <p className="chat-sidebar__docs-title">Indexed Sources ({indexedDocs.length})</p>
          {indexedDocs.map((doc) => (
            <div key={doc.document_id} className="chat-sidebar__doc-pill" title={doc.original_filename}>
              <span className="dashboard-item__title">{doc.original_filename}</span>
              <span className="status-pill status-pill--indexed">ready</span>
            </div>
          ))}
        </div>
      )}
    </aside>
  );
}
