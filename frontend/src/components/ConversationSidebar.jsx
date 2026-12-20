import { useState } from 'react';

export function ConversationSidebar({
  conversations,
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

      {loading && conversations.length === 0 ? (
        <p className="chat-sidebar__empty">Loading conversations...</p>
      ) : conversations.length === 0 ? (
        <p className="chat-sidebar__empty">
          No conversations yet. Start a new chat or ask a question.
        </p>
      ) : (
        <ul className="chat-sidebar__list">
          {conversations.map((convo) => {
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
    </aside>
  );
}
