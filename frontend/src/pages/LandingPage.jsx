import { useState } from 'react';
import { AuthPage } from '../components/AuthPage';
import { BackendStatusBadge } from '../components/BackendStatusBadge';
import { ChatPanel } from '../components/ChatPanel';
import { ConversationSidebar } from '../components/ConversationSidebar';
import { DashboardView } from '../components/DashboardView';
import { DocumentDetailsModal } from '../components/DocumentDetailsModal';
import { DocumentList } from '../components/DocumentList';
import { DocumentUpload } from '../components/DocumentUpload';
import { EvaluationView } from '../components/EvaluationView';
import { useAuth } from '../hooks/useAuth';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useConversations } from '../hooks/useConversations';
import { useDocuments } from '../hooks/useDocuments';

function AuthenticatedWorkspace({ user, onLogout }) {
  const [activeTab, setActiveTab] = useState('dashboard');
  const {
    documents,
    loading,
    listError,
    uploading,
    uploadProgress,
    uploadError,
    uploadSuccess,
    uploadCancelledMessage,
    selectedDocument,
    detailsLoading,
    deletingId,
    processingId,
    activeUploadStage,
    refreshDocuments,
    uploadFile,
    cancelUpload,
    dismissUploadCancelledMessage,
    processDocumentItem,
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
    deletingId: deletingConvoId,
    currentDraft,
    setDraft,
    error: chatError,
    refreshConversations,
    selectConversation,
    createConversation,
    renameConversation,
    deleteConversation,
    clearMessages,
    sendMessage,
    stopGeneration,
  } = useConversations();

  const handleOpenConversationFromDashboard = async (conversationId) => {
    setActiveTab('chat');
    await selectConversation(conversationId);
  };

  const handleCreateConversationFromDashboard = async () => {
    setActiveTab('chat');
    await createConversation();
  };

  return (
    <>
      <div className="workspace-bar">
        <div className="workspace-user">
          <span className="workspace-user__name">{user.name}</span>
          <span className="workspace-user__email">{user.email}</span>
        </div>
        <div className="workspace-bar__actions">
          <nav className="tab-nav" aria-label="Workspace views">
            <button
              type="button"
              className={`tab-nav__btn ${activeTab === 'dashboard' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('dashboard')}
            >
              Dashboard
            </button>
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
            <button
              type="button"
              className={`tab-nav__btn ${activeTab === 'evaluation' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('evaluation')}
            >
              Evaluation
            </button>
          </nav>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onLogout}
          >
            Logout
          </button>
        </div>
      </div>

      {activeTab === 'dashboard' ? (
        <DashboardView
          documents={documents}
          docsLoading={loading}
          docsError={listError}
          onRefreshDocs={refreshDocuments}
          conversations={conversations}
          convosLoading={listLoading}
          convosError={chatError}
          onRefreshConvos={refreshConversations}
          onNavigateTab={setActiveTab}
          onSelectDocument={selectDocument}
          onSelectConversation={handleOpenConversationFromDashboard}
          onCreateConversation={handleCreateConversationFromDashboard}
        />
      ) : activeTab === 'chat' ? (
        <div className="chat-layout">
          <ConversationSidebar
            conversations={conversations}
            activeConversationId={activeConversation?.conversation_id}
            loading={listLoading}
            deletingId={deletingConvoId}
            onSelect={selectConversation}
            onCreate={createConversation}
            onRename={renameConversation}
            onDelete={deleteConversation}
          />
          <ChatPanel
            key={activeConversation?.conversation_id || 'new'}
            conversation={activeConversation}
            messages={messages}
            draft={currentDraft}
            onDraftChange={setDraft}
            detailLoading={detailLoading}
            sending={sending}
            error={chatError}
            onSendMessage={sendMessage}
            onStopGeneration={stopGeneration}
            onClearMessages={clearMessages}
          />
        </div>
      ) : activeTab === 'evaluation' ? (
        <EvaluationView />
      ) : (
        <>
          <DocumentUpload
            uploading={uploading}
            uploadProgress={uploadProgress}
            processingStage={activeUploadStage}
            uploadError={uploadError}
            uploadSuccess={uploadSuccess}
            uploadCancelledMessage={uploadCancelledMessage}
            onUpload={uploadFile}
            onCancelUpload={cancelUpload}
            onDismissCancelled={dismissUploadCancelledMessage}
          />

          <DocumentList
            documents={documents}
            loading={loading}
            error={listError}
            deletingId={deletingId}
            processingId={processingId}
            detailsLoading={detailsLoading}
            onRefresh={refreshDocuments}
            onSelect={selectDocument}
            onProcess={processDocumentItem}
            onDelete={removeDocument}
          />
        </>
      )}

      <DocumentDetailsModal
        document={selectedDocument}
        onClose={clearSelectedDocument}
      />
    </>
  );
}

export function LandingPage() {
  const { status, health, error, refresh } = useBackendHealth();
  const {
    user,
    checking,
    authLoading,
    authError,
    authMessage,
    login,
    register,
    logout,
    clearAuthFeedback,
  } = useAuth();

  return (
    <main className="landing">
      <div className="landing__container landing__container--wide">
        <header className="landing__header">
          <span className="landing__eyebrow">DocuMind · Multi-User RAG</span>
          <h1 className="landing__title">RAG Document Intelligence System</h1>
          <p className="landing__subtitle">
            Upload documents, ask multi-turn grounded questions, and inspect
            traceable source citations.
          </p>
        </header>

        <div className="stack">
          <BackendStatusBadge
            status={status}
            health={health}
            error={error}
            onRefresh={refresh}
          />

          {checking ? (
            <div className="status-card">Checking authentication session...</div>
          ) : user ? (
            <AuthenticatedWorkspace user={user} onLogout={logout} />
          ) : (
            <AuthPage
              loading={authLoading}
              error={authError}
              message={authMessage}
              onLogin={login}
              onRegister={register}
              onClearFeedback={clearAuthFeedback}
            />
          )}
        </div>
      </div>
    </main>
  );
}
