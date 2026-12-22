import { useState } from 'react';
import { AppShell } from '../components/AppShell';
import { AuthPage } from '../components/AuthPage';
import { BackendStatusBadge } from '../components/BackendStatusBadge';
import { ChatPanel, extractCitedSourceNumbers } from '../components/ChatPanel';
import { ConversationSidebar } from '../components/ConversationSidebar';
import { DashboardView } from '../components/DashboardView';
import { DocumentDetailsModal } from '../components/DocumentDetailsModal';
import { DocumentList } from '../components/DocumentList';
import { DocumentUpload } from '../components/DocumentUpload';
import { EvaluationView } from '../components/EvaluationView';
import { SettingsView } from '../components/SettingsView';
import { useAuth } from '../hooks/useAuth';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useConversations } from '../hooks/useConversations';
import { useDocuments } from '../hooks/useDocuments';

const CHAT_PREFS_STORAGE_KEY = 'documind_chat_prefs';
const DEFAULT_CHAT_PREFS = {
  searchMode: 'hybrid',
  provider: '',
  rerank: true,
};

function loadChatPrefs() {
  try {
    const raw = window.localStorage.getItem(CHAT_PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_CHAT_PREFS;
    const parsed = JSON.parse(raw);
    return {
      searchMode: parsed.searchMode || 'hybrid',
      provider: parsed.provider ?? '',
      rerank: typeof parsed.rerank === 'boolean' ? parsed.rerank : true,
    };
  } catch {
    return DEFAULT_CHAT_PREFS;
  }
}

const PAGE_META = {
  dashboard: {
    title: 'Command Dashboard',
    description:
      'Monitor document indexing, launch grounded research threads, and inspect retrieval quality.',
  },
  documents: {
    title: 'Knowledge Base & Ingestion',
    description:
      'Upload PDF, DOCX, PPTX, XLSX, and TXT files into your isolated vector workspace.',
  },
  chat: {
    title: 'AI Research Assistant',
    description:
      'Multi-turn conversational RAG with hybrid retrieval, reranking, and page-level citations.',
  },
  evaluation: {
    title: 'RAG Evaluation & Benchmarks',
    description:
      'Measure Precision@K, Recall@K, MRR, Faithfulness, and Answer Relevancy.',
  },
  settings: {
    title: 'Workspace Settings',
    description:
      'Manage your account profile, default RAG retrieval preferences, and system health.',
  },
};

function AuthenticatedWorkspace({
  user,
  onLogout,
  healthStatus,
  health,
  healthError,
  onRefreshHealth,
}) {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [chatPrefs, setChatPrefs] = useState(loadChatPrefs);
  const [showSourcesRail, setShowSourcesRail] = useState(true);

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

  const handleSaveChatPrefs = (nextPrefs) => {
    setChatPrefs(nextPrefs);
    try {
      window.localStorage.setItem(
        CHAT_PREFS_STORAGE_KEY,
        JSON.stringify(nextPrefs)
      );
    } catch {
      // Ignore storage quota errors
    }
  };

  const handleOpenConversationFromDashboard = async (conversationId) => {
    setActiveTab('chat');
    await selectConversation(conversationId);
  };

  const handleCreateConversationFromDashboard = async () => {
    setActiveTab('chat');
    await createConversation();
  };

  const handleAskSuggestedQuestion = async (questionText) => {
    setActiveTab('chat');
    if (!activeConversation) {
      await createConversation();
    }
    setDraft(questionText);
  };

  const latestAssistantWithCitations = [...messages]
    .reverse()
    .find(
      (m) =>
        m.role === 'assistant' &&
        Array.isArray(m.sources || m.citations) &&
        (m.sources || m.citations).length > 0
    );
  const activeCitations =
    latestAssistantWithCitations?.sources ||
    latestAssistantWithCitations?.citations ||
    [];
  const activeCitedNumbers = extractCitedSourceNumbers(
    latestAssistantWithCitations?.content
  );

  const meta = PAGE_META[activeTab] || PAGE_META.dashboard;

  const headerActions = (
    <div className="dashboard-hero__actions">
      <button
        type="button"
        className="btn btn--secondary btn--sm"
        onClick={() => setActiveTab('documents')}
      >
        Upload Document
      </button>
      <button
        type="button"
        className="btn btn--primary btn--sm"
        onClick={handleCreateConversationFromDashboard}
      >
        + New Chat
      </button>
    </div>
  );

  return (
    <AppShell
      user={user}
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      pageTitle={meta.title}
      pageDescription={meta.description}
      headerActions={headerActions}
      backendStatus={healthStatus}
      counts={{
        documents: documents.length,
        conversations: conversations.length,
      }}
      onLogout={onLogout}
    >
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
          onAskSuggestedQuestion={handleAskSuggestedQuestion}
        />
      ) : activeTab === 'chat' ? (
        <div
          className={`chat-layout ${
            showSourcesRail ? 'chat-layout--with-sources' : ''
          }`}
        >
          <ConversationSidebar
            conversations={conversations}
            documents={documents}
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
            documents={documents}
            draft={currentDraft}
            onDraftChange={setDraft}
            detailLoading={detailLoading}
            sending={sending}
            error={chatError}
            defaultPrefs={chatPrefs}
            showSourcesRail={showSourcesRail}
            onToggleSourcesRail={() => setShowSourcesRail((prev) => !prev)}
            onSendMessage={sendMessage}
            onStopGeneration={stopGeneration}
            onClearMessages={clearMessages}
          />
          {showSourcesRail && (
            <aside className="chat-sources-rail" aria-label="Retrieved Context">
              <div className="chat-sidebar__header">
                <h2 className="chat-sidebar__title">Retrieved Context</h2>
                <span className="chat-sidebar__count">
                  {activeCitations.length}
                </span>
              </div>
              <div className="chat-sources-rail__body">
                {activeCitations.length === 0 ? (
                  <p className="chat-sidebar__empty">
                    Ask a question to inspect retrieved document chunks and page
                    citations here.
                  </p>
                ) : (
                  activeCitations.map((cite) => {
                    const isCited = activeCitedNumbers.has(cite.source_number);
                    const meta = cite.source_metadata || {};
                    const pageNums = Array.isArray(meta.page_numbers)
                      ? meta.page_numbers
                      : [];
                    const pageLabel =
                      pageNums.length > 1
                        ? `pp. ${Math.min(...pageNums)}–${Math.max(...pageNums)}`
                        : (meta.page_number ?? cite.page_number) != null
                        ? `p. ${meta.page_number ?? cite.page_number}`
                        : null;
                    return (
                    <div
                      key={`${cite.source_number}-${cite.chunk_id}`}
                      className="chat-citations__item"
                    >
                      <div className="chat-citations__header">
                        <strong>[{cite.source_number}]</strong>
                        <span
                          className={
                            isCited
                              ? 'chat-badge chat-badge--info'
                              : 'chat-badge'
                          }
                        >
                          {isCited ? 'Cited' : 'Retrieved · Uncited'}
                        </span>
                        <span>{cite.document_name || 'Document'}</span>
                        {pageLabel && (
                          <span className="chat-badge">
                            {pageLabel}
                          </span>
                        )}
                        {typeof cite.similarity_score === 'number' && (
                          <span className="chat-badge chat-badge--info">
                            {cite.similarity_score.toFixed(3)}
                          </span>
                        )}
                      </div>
                      {cite.content_preview && (
                        <p className="chat-citations__preview">
                          {cite.content_preview}
                        </p>
                      )}
                    </div>
                  );
                  })
                )}
              </div>
            </aside>
          )}
        </div>
      ) : activeTab === 'evaluation' ? (
        <EvaluationView />
      ) : activeTab === 'settings' ? (
        <SettingsView
          user={user}
          healthStatus={healthStatus}
          health={health}
          healthError={healthError}
          onRefreshHealth={onRefreshHealth}
          chatPrefs={chatPrefs}
          onSaveChatPrefs={handleSaveChatPrefs}
          onLogout={onLogout}
        />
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
    </AppShell>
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

  if (user) {
    return (
      <AuthenticatedWorkspace
        user={user}
        onLogout={logout}
        healthStatus={status}
        health={health}
        healthError={error}
        onRefreshHealth={refresh}
      />
    );
  }

  return (
    <main className="landing">
      <div className="landing__container">
        <header className="landing__header">
          <span className="landing__eyebrow">DocuMind · Multi-User RAG</span>
          <h1 className="landing__title">Document Intelligence Workspace</h1>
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
