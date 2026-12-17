import { formatFileSize, formatTimestamp } from '../utils/formatters';

export function DocumentList({
  documents,
  loading,
  error,
  deletingId,
  detailsLoading,
  onRefresh,
  onSelect,
  onDelete,
}) {
  return (
    <section className="panel" aria-label="Uploaded Documents">
      <div className="panel__header">
        <h2 className="panel__title">Uploaded Documents ({documents.length})</h2>
        <button
          type="button"
          className="btn-refresh"
          onClick={onRefresh}
          disabled={loading}
        >
          {loading ? 'Loading...' : 'Refresh'}
        </button>
      </div>

      {error && (
        <p className="feedback feedback--error" role="alert">
          {error}
        </p>
      )}

      {loading && documents.length === 0 ? (
        <p className="empty-state">Loading documents...</p>
      ) : documents.length === 0 ? (
        <p className="empty-state">
          No documents uploaded yet. Upload a PDF, DOCX, TXT, or CSV file above.
        </p>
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
              {documents.map((doc) => {
                const isDeleting = deletingId === doc.document_id;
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
                      <span className="status-pill">{doc.processing_status}</span>
                    </td>
                    <td className="doc-table__actions">
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => onSelect(doc.document_id)}
                        disabled={detailsLoading || isDeleting}
                      >
                        Details
                      </button>
                      <button
                        type="button"
                        className="btn-danger"
                        onClick={() => onDelete(doc.document_id)}
                        disabled={isDeleting}
                      >
                        {isDeleting ? 'Deleting...' : 'Delete'}
                      </button>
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
