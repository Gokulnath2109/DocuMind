import { useMemo, useState } from 'react';
import { formatFileSize, formatTimestamp } from '../utils/formatters';

const IN_PROGRESS_STATUSES = new Set([
  'extracting',
  'chunking',
  'embedding',
  'indexing',
]);

const STATUS_LABELS = {
  uploaded: 'Uploaded',
  extracting: 'Extracting...',
  extracted: 'Extracted',
  extraction_failed: 'Extraction failed',
  chunking: 'Chunking...',
  chunked: 'Chunked',
  chunking_failed: 'Chunking failed',
  embedding: 'Embedding...',
  embedded: 'Embedded',
  embedding_failed: 'Embedding failed',
  indexing: 'Indexing...',
  indexed: 'Indexed',
  indexing_failed: 'Indexing failed',
};

function formatStatusLabel(status) {
  return STATUS_LABELS[status] || status;
}

function getStatusClass(status) {
  if (status === 'indexed') return 'status-pill status-pill--indexed';
  if (status && status.endsWith('_failed')) return 'status-pill status-pill--failed';
  if (IN_PROGRESS_STATUSES.has(status)) return 'status-pill status-pill--progress';
  return 'status-pill';
}

function matchesStatusFilter(status, filter) {
  if (filter === 'all') return true;
  if (filter === 'indexed') return status === 'indexed';
  if (filter === 'failed') return Boolean(status && status.endsWith('_failed'));
  if (filter === 'pending') {
    return (
      status !== 'indexed' &&
      !(status && status.endsWith('_failed'))
    );
  }
  return true;
}

export function DocumentList({
  documents,
  loading,
  error,
  deletingId,
  processingId,
  detailsLoading,
  onRefresh,
  onSelect,
  onProcess,
  onDelete,
}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [typeFilter, setTypeFilter] = useState('all');
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);

  const availableTypes = useMemo(() => {
    const types = new Set(
      documents.map((d) => d.file_extension?.toLowerCase()).filter(Boolean)
    );
    return Array.from(types).sort();
  }, [documents]);

  const filteredDocuments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return documents.filter((doc) => {
      if (q && !doc.original_filename.toLowerCase().includes(q)) {
        return false;
      }
      if (!matchesStatusFilter(doc.processing_status, statusFilter)) {
        return false;
      }
      if (
        typeFilter !== 'all' &&
        doc.file_extension?.toLowerCase() !== typeFilter
      ) {
        return false;
      }
      return true;
    });
  }, [documents, searchQuery, statusFilter, typeFilter]);

  const hasActiveFilters =
    searchQuery.trim() !== '' || statusFilter !== 'all' || typeFilter !== 'all';

  const clearFilters = () => {
    setSearchQuery('');
    setStatusFilter('all');
    setTypeFilter('all');
  };

  return (
    <section className="panel" aria-label="Uploaded Documents">
      <div className="panel__header">
        <h2 className="panel__title">
          Uploaded Documents ({filteredDocuments.length}
          {hasActiveFilters ? ` of ${documents.length}` : ''})
        </h2>
        <button
          type="button"
          className="btn-refresh"
          onClick={onRefresh}
          disabled={loading}
        >
          {loading ? 'Loading...' : 'Refresh'}
        </button>
      </div>

      {documents.length > 0 && (
        <div className="doc-filters">
          <input
            type="search"
            className="doc-filters__search"
            placeholder="Search by filename..."
            aria-label="Search documents"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
          <select
            className="doc-filters__select"
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="all">All Statuses</option>
            <option value="indexed">Indexed</option>
            <option value="pending">Uploaded / In Progress</option>
            <option value="failed">Failed</option>
          </select>
          <select
            className="doc-filters__select"
            aria-label="Filter by file type"
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
          >
            <option value="all">All Types</option>
            {availableTypes.map((ext) => (
              <option key={ext} value={ext}>
                {ext.replace('.', '').toUpperCase()}
              </option>
            ))}
          </select>
          {hasActiveFilters && (
            <button
              type="button"
              className="btn btn--ghost btn--xs"
              onClick={clearFilters}
            >
              Clear Filters
            </button>
          )}
        </div>
      )}

      {error && (
        <p className="feedback feedback--error" role="alert">
          {error}
        </p>
      )}

      {loading && documents.length === 0 ? (
        <p className="empty-state">Loading documents...</p>
      ) : documents.length === 0 ? (
        <p className="empty-state">
          No documents uploaded yet. Upload a PDF, DOCX, PPTX, TXT, CSV, or Excel file above.
        </p>
      ) : filteredDocuments.length === 0 ? (
        <div className="empty-state">
          <p>No documents match your current search or filters.</p>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={clearFilters}
          >
            Clear Filters
          </button>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="doc-table">
            <thead>
              <tr>
                <th>Filename</th>
                <th>Type</th>
                <th>Size</th>
                <th>Uploaded</th>
                <th>Status</th>
                <th className="doc-table__actions-col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredDocuments.map((doc) => {
                const isDeleting = deletingId === doc.document_id;
                const isConfirming = confirmDeleteId === doc.document_id;
                const isProcessing =
                  processingId === doc.document_id ||
                  IN_PROGRESS_STATUSES.has(doc.processing_status);
                const canProcess =
                  doc.processing_status !== 'indexed' && !isProcessing;
                const isFailed = doc.processing_status?.endsWith('_failed');
                return (
                  <tr key={doc.document_id}>
                    <td className="doc-table__filename" title={doc.original_filename}>
                      {doc.original_filename}
                    </td>
                    <td>
                      <span className="type-pill">
                        {doc.file_extension.replace('.', '').toUpperCase()}
                      </span>
                    </td>
                    <td>{formatFileSize(doc.file_size)}</td>
                    <td>{formatTimestamp(doc.upload_timestamp)}</td>
                    <td>
                      <span
                        className={getStatusClass(doc.processing_status)}
                        title={doc.processing_status}
                      >
                        {IN_PROGRESS_STATUSES.has(doc.processing_status)
                          ? formatStatusLabel(doc.processing_status)
                          : isProcessing
                          ? 'Starting...'
                          : formatStatusLabel(doc.processing_status)}
                      </span>
                    </td>
                    <td className="doc-table__actions">
                      {canProcess && (
                        <button
                          type="button"
                          className="btn-primary btn--sm"
                          onClick={() => onProcess?.(doc.document_id)}
                          disabled={isDeleting || isProcessing}
                        >
                          {isFailed ? 'Retry Process & Index' : 'Process & Index'}
                        </button>
                      )}
                      {isProcessing && (
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled
                        >
                          Processing...
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => onSelect(doc.document_id)}
                        disabled={detailsLoading || isDeleting || isProcessing}
                      >
                        Details
                      </button>
                      {isConfirming ? (
                        <>
                          <button
                            type="button"
                            className="btn-danger"
                            onClick={() => {
                              setConfirmDeleteId(null);
                              onDelete(doc.document_id);
                            }}
                            disabled={isDeleting}
                          >
                            {isDeleting ? 'Deleting...' : 'Confirm'}
                          </button>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => setConfirmDeleteId(null)}
                            disabled={isDeleting}
                          >
                            Cancel
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="btn-danger"
                          onClick={() => setConfirmDeleteId(doc.document_id)}
                          disabled={isDeleting || isProcessing}
                        >
                          {isDeleting ? 'Deleting...' : 'Delete'}
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
