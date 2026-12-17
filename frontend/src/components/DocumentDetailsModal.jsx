import { formatFileSize, formatTimestamp } from '../utils/formatters';

export function DocumentDetailsModal({ document, onClose }) {
  if (!document) return null;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Document Details">
      <div className="modal-card">
        <div className="panel__header">
          <h3 className="panel__title">Document Details</h3>
          <button type="button" className="btn-refresh" onClick={onClose}>
            Close
          </button>
        </div>

        <dl className="status-meta">
          <div>
            <dt>Original Filename</dt>
            <dd>{document.original_filename}</dd>
          </div>
          <div>
            <dt>Document ID</dt>
            <dd className="mono">{document.document_id}</dd>
          </div>
          <div>
            <dt>Stored Filename</dt>
            <dd className="mono">{document.stored_filename}</dd>
          </div>
          <div>
            <dt>File Type</dt>
            <dd>{document.file_extension}</dd>
          </div>
          <div>
            <dt>MIME Type</dt>
            <dd>{document.mime_type}</dd>
          </div>
          <div>
            <dt>File Size</dt>
            <dd>{formatFileSize(document.file_size)}</dd>
          </div>
          <div>
            <dt>Processing Status</dt>
            <dd>{document.processing_status}</dd>
          </div>
          <div>
            <dt>Uploaded At</dt>
            <dd>{formatTimestamp(document.upload_timestamp)}</dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
