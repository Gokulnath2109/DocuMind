import { useCallback, useEffect, useState } from 'react';
import {
  deleteDocument,
  getDocumentDetails,
  listDocuments,
  uploadDocument,
} from '../services/documentService';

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

  const handleUpload = useCallback(
    async (file) => {
      if (!file) return;
      setUploading(true);
      setUploadProgress(0);
      setUploadError(null);
      setUploadSuccess(null);

      try {
        const result = await uploadDocument(file, setUploadProgress);
        const uploadedDoc = result.document;
        setDocuments((prev) => [uploadedDoc, ...prev]);
        setUploadSuccess(
          `Uploaded "${uploadedDoc.original_filename}" (${uploadedDoc.processing_status}).`
        );
      } catch (err) {
        setUploadError(err.message || 'Document upload failed.');
      } finally {
        setUploading(false);
      }
    },
    []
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
    refreshDocuments: () => fetchDocuments(),
    uploadFile: handleUpload,
    selectDocument: handleSelectDocument,
    clearSelectedDocument: () => setSelectedDocument(null),
    removeDocument: handleDelete,
  };
}
