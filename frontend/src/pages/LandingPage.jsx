import { BackendStatusBadge } from '../components/BackendStatusBadge';
import { DocumentDetailsModal } from '../components/DocumentDetailsModal';
import { DocumentList } from '../components/DocumentList';
import { DocumentUpload } from '../components/DocumentUpload';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useDocuments } from '../hooks/useDocuments';

export function LandingPage() {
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

  return (
    <main className="landing">
      <div className="landing__container">
        <header className="landing__header">
          <span className="landing__eyebrow">Module 2 · Document Management</span>
          <h1 className="landing__title">RAG Document Intelligence System</h1>
          <p className="landing__subtitle">
            Upload, inspect, and manage source documents for downstream
            retrieval-augmented generation.
          </p>
        </header>

        <div className="stack">
          <BackendStatusBadge
            status={status}
            health={health}
            error={error}
            onRefresh={refresh}
          />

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
        </div>

        <DocumentDetailsModal
          document={selectedDocument}
          onClose={clearSelectedDocument}
        />
      </div>
    </main>
  );
}
