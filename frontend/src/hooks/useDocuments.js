import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cancelDocumentUpload,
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
  const [uploadCancelledMessage, setUploadCancelledMessage] = useState(null);

  const [selectedDocument, setSelectedDocument] = useState(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [processingId, setProcessingId] = useState(null);
  const uploadAbortRef = useRef(null);
  const activeUploadIdRef = useRef(null);
  const cancelPromiseRef = useRef(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      const uploadId = activeUploadIdRef.current;
      uploadAbortRef.current?.abort();
      uploadAbortRef.current = null;
      activeUploadIdRef.current = null;
      if (uploadId) {
        cancelDocumentUpload(uploadId).catch(() => {});
      }
    };
  }, []);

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
        setSelectedDocument((prev) => {
          if (!prev) return prev;
          const updated = data.documents.find(
            (d) => d.document_id === prev.document_id
          );
          return updated || prev;
        });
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

  const cancelUpload = useCallback(() => {
    const uploadId = activeUploadIdRef.current;
    if (uploadId && !cancelPromiseRef.current) {
      cancelPromiseRef.current = cancelDocumentUpload(uploadId).catch(() => null);
    }
    if (uploadAbortRef.current) {
      uploadAbortRef.current.abort();
      uploadAbortRef.current = null;
    }
  }, []);

  const handleUpload = useCallback(
    async (file) => {
      if (!file || uploading) return;
      const validationError = validateUploadFile(file);
      if (validationError) {
        setUploadSuccess(null);
        setUploadError(validationError);
        return;
      }

      const controller = new AbortController();
      const clientUploadId =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID()
          : `upload-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;

      uploadAbortRef.current = controller;
      activeUploadIdRef.current = clientUploadId;
      cancelPromiseRef.current = null;

      setUploading(true);
      setUploadProgress(0);
      setUploadError(null);
      setUploadSuccess(null);
      setUploadCancelledMessage(null);

      try {
        const result = await uploadDocument(
          file,
          (pct) => {
            if (!controller.signal.aborted && isMountedRef.current) {
              setUploadProgress(pct);
            }
          },
          true,
          { signal: controller.signal, clientUploadId }
        );
        if (!isMountedRef.current) return;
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
        if (!isMountedRef.current) return;
        if (err.name === 'AbortError') {
          const cancelResult = cancelPromiseRef.current
            ? await cancelPromiseRef.current
            : await cancelDocumentUpload(clientUploadId).catch(() => null);
          if (!isMountedRef.current) return;

          if (cancelResult?.status === 'already_indexed') {
            setUploadError(null);
            setUploadCancelledMessage(null);
            setUploadSuccess(
              cancelResult.message ||
                'Document finished indexing before cancellation could take effect.'
            );
          } else {
            setUploadSuccess(null);
            setUploadError(null);
            setUploadCancelledMessage('Document upload was cancelled.');
          }

          listDocuments()
            .then((data) => {
              if (isMountedRef.current && data?.documents) {
                setDocuments(data.documents);
              }
            })
            .catch(() => {});
        } else {
          setUploadError(err.message || 'Document upload failed.');
          if (err.status !== 401) {
            await fetchDocuments();
          }
        }
      } finally {
        if (uploadAbortRef.current === controller) {
          uploadAbortRef.current = null;
        }
        if (activeUploadIdRef.current === clientUploadId) {
          activeUploadIdRef.current = null;
        }
        cancelPromiseRef.current = null;
        if (isMountedRef.current) {
          setUploading(false);
          setUploadProgress(0);
        }
      }
    },
    [fetchDocuments, uploading]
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
    uploadCancelledMessage,
    selectedDocument,
    detailsLoading,
    deletingId,
    processingId,
    activeUploadStage,
    refreshDocuments: () => fetchDocuments(),
    uploadFile: handleUpload,
    cancelUpload,
    dismissUploadCancelledMessage: () => setUploadCancelledMessage(null),
    processDocumentItem: handleProcessDocument,
    selectDocument: handleSelectDocument,
    clearSelectedDocument: () => setSelectedDocument(null),
    removeDocument: handleDelete,
  };
}
