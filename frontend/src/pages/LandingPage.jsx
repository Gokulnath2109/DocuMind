import { useState } from 'react';
import { BackendStatusBadge } from '../components/BackendStatusBadge';
import { ChatPanel } from '../components/ChatPanel';
import { ConversationSidebar } from '../components/ConversationSidebar';
import { DocumentDetailsModal } from '../components/DocumentDetailsModal';
import { DocumentList } from '../components/DocumentList';
import { DocumentUpload } from '../components/DocumentUpload';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useConversations } from '../hooks/useConversations';
import { useDocuments } from '../hooks/useDocuments';

export function LandingPage() {
  const [activeTab, setActiveTab] = useState('chat');
  const { status, health, error, refresh } = useBackendHealth();
  const {
    documents,
    loading,
    listError,
    uploading,
    uploadProgress,
    uploadError,
    uploadSuccess,
    selectedDocument,
    detailsLoading,
    deletingId,
    refreshDocuments,
    uploadFile,
    selectDocument,
    clearSelectedDocument,
    removeDocument,
  } = useDocuments();

  const {
    conversations,
    activeConversation,
    messages,
    listLoading,
    detailLoading,
    sending,
    error: chatError,
    selectConversation,
    createConversation,
    renameConversation,
    deleteConversation,
    clearMessages,
    sendMessage,
  } = useConversations();

  return (
    <main className="landing">
      <div className="landing__container landing__container--wide">
        <header className="landing__header">
          <div className="landing__header-row">
            <div>
              <span className="landing__eyebrow">DocuMind · Conversational RAG</span>
              <h1 className="landing__title">RAG Document Intelligence System</h1>
              <p className="landing__subtitle">
                Upload documents, ask multi-turn grounded questions, and inspect
                traceable source citations.
              </p>
            </div>
            <nav className="tab-nav" aria-label="Workspace views">
              <button
                type="button"
                className={`tab-nav__btn ${activeTab === 'chat' ? 'is-active' : ''}`}
                onClick={() => setActiveTab('chat')}
              >
                Conversational RAG
              </button>
              <button
                type="button"
                className={`tab-nav__btn ${activeTab === 'documents' ? 'is-active' : ''}`}
                onClick={() => setActiveTab('documents')}
              >
                Documents ({documents.length})
              </button>
            </nav>
          </div>
        </header>

        <div className="stack">
          <BackendStatusBadge
            status={status}
            health={health}
            error={error}
            onRefresh={refresh}
          />

          {activeTab === 'chat' ? (
            <div className="chat-layout">
              <ConversationSidebar
                conversations={conversations}
                activeConversationId={activeConversation?.conversation_id}
                loading={listLoading}
                onSelect={selectConversation}
                onCreate={createConversation}
                onRename={renameConversation}
                onDelete={deleteConversation}
              />
              <ChatPanel
                conversation={activeConversation}
                messages={messages}
                detailLoading={detailLoading}
                sending={sending}
                error={chatError}
                onSendMessage={sendMessage}
                onClearMessages={clearMessages}
              />
            </div>
          ) : (
            <>
              <DocumentUpload
                uploading={uploading}
                uploadProgress={uploadProgress}
                uploadError={uploadError}
                uploadSuccess={uploadSuccess}
                onUpload={uploadFile}
              />

              <DocumentList
                documents={documents}
                loading={loading}
                error={listError}
                deletingId={deletingId}
                detailsLoading={detailsLoading}
                onRefresh={refreshDocuments}
                onSelect={selectDocument}
                onDelete={removeDocument}
              />
            </>
          )}
        </div>

        <DocumentDetailsModal
          document={selectedDocument}
          onClose={clearSelectedDocument}
        />
      </div>
    </main>
  );
}
