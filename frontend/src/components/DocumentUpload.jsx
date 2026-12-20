import { useRef, useState } from 'react';

const ACCEPTED_EXTENSIONS = '.pdf,.docx,.pptx,.txt,.csv,.xlsx,.xls';

const STAGE_LABELS = {
  extracting: 'Extracting document text...',
  chunking: 'Cleaning and chunking text...',
  embedding: 'Generating BGE embeddings...',
  indexing: 'Indexing vectors in Qdrant...',
};

export function DocumentUpload({
  uploading,
  uploadProgress,
  processingStage,
  uploadError,
  uploadSuccess,
  uploadCancelledMessage,
  onUpload,
  onCancelUpload,
  onDismissCancelled,
}) {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files) => {
    if (uploading || !files || files.length === 0) return;
    onUpload(files[0]);
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    if (!uploading) setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    handleFiles(event.dataTransfer.files);
  };

  const handleFileChange = (event) => {
    handleFiles(event.target.files);
    event.target.value = '';
  };

  return (
    <section className="panel" aria-label="Upload Document">
      <div className="panel__header">
        <h2 className="panel__title">Upload Document</h2>
        <span className="panel__meta">
          Supported: PDF, DOCX, PPTX, TXT, CSV, XLSX, XLS · Max 10 MB
        </span>
      </div>

      <div
        className={`dropzone ${isDragging ? 'dropzone--active' : ''} ${
          uploading ? 'dropzone--disabled' : ''
        }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          onChange={handleFileChange}
          disabled={uploading}
          className="dropzone__input"
          aria-label="Select document file"
        />

        <p className="dropzone__text">
          {uploading
            ? uploadProgress >= 100
              ? STAGE_LABELS[processingStage] ||
                'Upload complete. Processing document on server...'
              : `Uploading document... ${uploadProgress}%`
            : 'Drag and drop a document here, or select a file from your computer.'}
        </p>

        <button
          type="button"
          className="btn-primary"
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
        >
          {uploading
            ? uploadProgress >= 100
              ? processingStage
                ? `${processingStage}...`
                : 'Processing...'
              : `Uploading (${uploadProgress}%)`
            : 'Select File'}
        </button>

        {uploading && uploadProgress < 100 && (
          <div className="progress-track" role="progressbar" aria-valuenow={uploadProgress} aria-valuemin={0} aria-valuemax={100}>
            <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
          </div>
        )}

        {uploading && onCancelUpload && (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onCancelUpload}
            style={{ marginTop: '0.75rem' }}
          >
            Cancel Upload
          </button>
        )}
      </div>

      {uploadCancelledMessage && (
        <div
          className="feedback feedback--error"
          role="status"
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '0.75rem',
          }}
        >
          <span>{uploadCancelledMessage}</span>
          {onDismissCancelled && (
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={onDismissCancelled}
            >
              Confirm
            </button>
          )}
        </div>
      )}
      {uploadSuccess && (
        <p className="feedback feedback--success" role="status">
          {uploadSuccess}
        </p>
      )}
      {uploadError && (
        <p className="feedback feedback--error" role="alert">
          {uploadError}
        </p>
      )}
    </section>
  );
}
