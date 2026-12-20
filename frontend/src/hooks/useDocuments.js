import { useCallback, useEffect, useState } from 'react';
import {
  deleteDocument,
  getDocumentDetails,
  listDocuments,
  processDocument,
  uploadDocument,
} from '../services/documentService';

const ALLOWED_EXTENSIONS = new Set([
  '.pdf',
  '.docx',
  '.pptx',
  '.txt',
  '.csv',
  '.xlsx',
  '.xls',
]);
const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // Matches backend MAX_UPLOAD_SIZE_BYTES (10485760)
const POLL_INTERVAL_MS = 2000;
const IN_PROGRESS_STATUSES = new Set([
  'extracting',
  'chunking',
  'embedding',
  'indexing',
]);

function validateUploadFile(file) {
  const name = file?.name || '';
  const dotIdx = name.lastIndexOf('.');
  const ext = dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : '';
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    return `Unsupported file type "${ext || 'unknown'}". Allowed: PDF, DOCX, PPTX, TXT, CSV, XLSX, XLS.`;
  }
  if (file.size === 0) {
    return `"${name}" is empty (0 bytes). Please select a non-empty file.`;
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return `"${name}" exceeds the 10 MB upload limit.`;
  }
  return null;
}

export function useDocuments() {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState(null);

  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState(null);
  const [uploadSuccess, setUploadSuccess] = useState(null);

  const [selectedDocument, setSelectedDocument] = useState(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [processingId, setProcessingId] = useState(null);

  const fetchDocuments = useCallback(async (signal) => {
    setLoading(true);
    setListError(null);
    try {
      const data = await listDocuments(signal);
      setDocuments(data?.documents ?? []);
    } catch (err) {
      if (err.name === 'AbortError') return;
      setListError(err.message || 'Failed to load documents.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchDocuments(controller.signal);
    return () => controller.abort();
  }, [fetchDocuments]);

  const hasInProgressDocument = documents.some((doc) =>
    IN_PROGRESS_STATUSES.has(doc.processing_status)
  );
  const shouldPoll =
    (uploading && uploadProgress >= 100) ||
    processingId !== null ||
    hasInProgressDocument;

  useEffect(() => {
    if (!shouldPoll) return undefined;

    let active = true;
    let currentController = null;

    const pollOnce = async () => {
      currentController?.abort();
      currentController = new AbortController();
      try {
        const data = await listDocuments(currentController.signal);
        if (!active || !data?.documents) return;
        setDocuments(data.documents);
      } catch (err) {
        if (err.name === 'AbortError' || !active) return;
        if (err.status === 401) {
          active = false;
        }
      }
    };

    const timer = setInterval(pollOnce, POLL_INTERVAL_MS);
    return () => {
      active = false;
      clearInterval(timer);
      currentController?.abort();
    };
  }, [shouldPoll]);

  const activeUploadStage =
    uploading && uploadProgress >= 100
      ? documents.find((doc) => IN_PROGRESS_STATUSES.has(doc.processing_status))
          ?.processing_status || null
      : null;

  const handleUpload = useCallback(
    async (file) => {
      if (!file) return;
      const validationError = validateUploadFile(file);
      if (validationError) {
        setUploadSuccess(null);
        setUploadError(validationError);
        return;
      }

      setUploading(true);
      setUploadProgress(0);
      setUploadError(null);
      setUploadSuccess(null);

      try {
        const result = await uploadDocument(file, setUploadProgress, true);
        const uploadedDoc = result.document;
        setDocuments((prev) => [
          uploadedDoc,
          ...prev.filter((d) => d.document_id !== uploadedDoc.document_id),
        ]);
        if (result.processing_error) {
          setUploadError(
            `Uploaded "${uploadedDoc.original_filename}" (${uploadedDoc.processing_status}), but indexing failed: ${result.processing_error}`
          );
        } else {
          setUploadSuccess(
            `Uploaded and processed "${uploadedDoc.original_filename}" (${uploadedDoc.processing_status}).`
          );
        }
      } catch (err) {
        setUploadError(err.message || 'Document upload failed.');
        await fetchDocuments();
      } finally {
        setUploading(false);
      }
    },
    [fetchDocuments]
  );

  const handleSelectDocument = useCallback(async (documentId) => {
    setDetailsLoading(true);
    setListError(null);
    try {
      const details = await getDocumentDetails(documentId);
      setSelectedDocument(details);
    } catch (err) {
      setListError(err.message || 'Failed to load document details.');
    } finally {
      setDetailsLoading(false);
    }
  }, []);

  const handleDelete = useCallback(
    async (documentId) => {
      setDeletingId(documentId);
      setListError(null);
      try {
        await deleteDocument(documentId);
        setDocuments((prev) =>
          prev.filter((doc) => doc.document_id !== documentId)
        );
        if (selectedDocument?.document_id === documentId) {
          setSelectedDocument(null);
        }
      } catch (err) {
        setListError(err.message || 'Failed to delete document.');
      } finally {
        setDeletingId(null);
      }
    },
    [selectedDocument]
  );

  const handleProcessDocument = useCallback(
    async (documentId) => {
      setProcessingId(documentId);
      setListError(null);
      setUploadSuccess(null);
      setUploadError(null);
      try {
        const result = await processDocument(documentId);
        const updatedDoc = result.document;
        setDocuments((prev) =>
          prev.map((doc) =>
            doc.document_id === documentId ? updatedDoc : doc
          )
        );
        if (selectedDocument?.document_id === documentId) {
          setSelectedDocument(updatedDoc);
        }
        setUploadSuccess(
          `Processed and indexed "${updatedDoc.original_filename}" (${updatedDoc.processing_status}).`
        );
      } catch (err) {
        setListError(err.message || 'Document processing failed.');
        await fetchDocuments();
      } finally {
        setProcessingId(null);
      }
    },
    [fetchDocuments, selectedDocument]
  );

  return {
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
    processingId,
    activeUploadStage,
    refreshDocuments: () => fetchDocuments(),
    uploadFile: handleUpload,
    processDocumentItem: handleProcessDocument,
    selectDocument: handleSelectDocument,
    clearSelectedDocument: () => setSelectedDocument(null),
    removeDocument: handleDelete,
  };
}
