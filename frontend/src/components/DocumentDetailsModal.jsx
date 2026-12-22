import { formatFileSize, formatTimestamp } from '../utils/formatters';

export function DocumentDetailsModal({ document, onClose }) {
  if (!document) return null;

  const intel = document.intelligence || null;
  const chunking = document.chunking || null;
  const contentEntries = intel?.content_type_distribution
    ? Object.entries(intel.content_type_distribution)
    : [];
  const semanticGroupEntries = chunking?.semantic_groups
    ? Object.entries(chunking.semantic_groups)
    : [];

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

        {intel && (
          <div style={{ marginTop: '16px', paddingTop: '14px', borderTop: '1px solid var(--border-color)' }}>
            <div className="panel__header" style={{ marginBottom: '10px' }}>
              <h4 className="panel__title">Document Intelligence</h4>
              <span className="panel__meta">
                {intel.total_blocks} classified blocks
              </span>
            </div>

            <dl className="status-meta" style={{ marginTop: 0 }}>
              <div>
                <dt>Detected Title</dt>
                <dd>{intel.document_title || 'Not detected'}</dd>
              </div>
              <div>
                <dt>Chapters / Sections</dt>
                <dd>
                  {intel.total_chapters} chapters · {intel.total_sections} sections
                </dd>
              </div>
              <div>
                <dt>Quality Warnings / Errors</dt>
                <dd>
                  {intel.quality_warning_count} warnings · {intel.quality_error_count} errors
                </dd>
              </div>
              <div>
                <dt>Pages With Issues</dt>
                <dd>
                  {intel.pages_with_issues?.length > 0
                    ? intel.pages_with_issues.join(', ')
                    : 'None'}
                </dd>
              </div>
            </dl>

            {contentEntries.length > 0 && (
              <div style={{ marginTop: '12px' }}>
                <div className="settings-field__label" style={{ marginBottom: '6px' }}>
                  Content-Type Distribution
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                  {contentEntries.map(([type, count]) => (
                    <span key={type} className="type-pill">
                      {type}: {count}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {intel.quality_issues?.length > 0 && (
              <div style={{ marginTop: '12px' }}>
                <div className="settings-field__label" style={{ marginBottom: '6px' }}>
                  Quality Findings
                </div>
                <ul className="dashboard-list">
                  {intel.quality_issues.map((issue, idx) => (
                    <li key={`${issue.issue_type}-${idx}`} className="dashboard-item">
                      <div className="dashboard-item__main">
                        <span className="dashboard-item__title">{issue.message}</span>
                        {issue.page_numbers?.length > 0 && (
                          <span className="dashboard-item__meta">
                            Pages: {issue.page_numbers.join(', ')}
                          </span>
                        )}
                      </div>
                      <span
                        className={`status-pill ${
                          issue.severity === 'error'
                            ? 'status-pill--failed'
                            : 'status-pill--progress'
                        }`}
                      >
                        {issue.severity}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}

        {chunking && (
          <div style={{ marginTop: '16px', paddingTop: '14px', borderTop: '1px solid var(--border-color)' }}>
            <div className="panel__header" style={{ marginBottom: '10px' }}>
              <h4 className="panel__title">Structure-Aware Chunking</h4>
              <span className="panel__meta">
                {chunking.total_chunks} chunks · {chunking.chunking_strategy}
              </span>
            </div>

            <dl className="status-meta" style={{ marginTop: 0 }}>
              <div>
                <dt>Average Chunk Size</dt>
                <dd>{chunking.avg_token_count} tokens</dd>
              </div>
              <div>
                <dt>Size Distribution</dt>
                <dd>
                  {chunking.min_token_count} – {chunking.max_token_count} tokens
                </dd>
              </div>
              <div>
                <dt>Tiny / Oversized</dt>
                <dd>
                  {chunking.tiny_chunk_count} tiny · {chunking.oversized_chunk_count} oversized
                </dd>
              </div>
            </dl>

            {semanticGroupEntries.length > 0 && (
              <div style={{ marginTop: '12px' }}>
                <div className="settings-field__label" style={{ marginBottom: '6px' }}>
                  Semantic Groups
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                  {semanticGroupEntries.map(([group, count]) => (
                    <span key={group} className="type-pill">
                      {group}: {count}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {chunking.warnings?.length > 0 && (
              <div style={{ marginTop: '12px' }}>
                <div className="settings-field__label" style={{ marginBottom: '6px' }}>
                  Chunking Warnings
                </div>
                <ul className="dashboard-list">
                  {chunking.warnings.map((warning, idx) => (
                    <li key={`chunk-warn-${idx}`} className="dashboard-item">
                      <div className="dashboard-item__main">
                        <span className="dashboard-item__title">{warning}</span>
                      </div>
                      <span className="status-pill status-pill--progress">warning</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
