import { apiClient } from './apiClient';

export function uploadDocument(file, onProgress, autoProcess = true) {
  const formData = new FormData();
  formData.append('file', file);
  const flag = autoProcess ? 'true' : 'false';
  return apiClient.upload(`/documents/upload?auto_process=${flag}`, formData, onProgress);
}

export function processDocument(documentId) {
  return apiClient.post(`/documents/${documentId}/process`, {});
}

export function listDocuments(signal) {
  return apiClient.get('/documents', { signal });
}

export function getDocumentDetails(documentId, signal) {
  return apiClient.get(`/documents/${documentId}`, { signal });
}

export function deleteDocument(documentId) {
  return apiClient.delete(`/documents/${documentId}`);
}

export function getDocumentFileUrl(documentId, pageNumber = null) {
  const baseUrl = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '');
  const base = `${baseUrl}/documents/${encodeURIComponent(documentId)}/file`;
  if (pageNumber != null && Number.isFinite(Number(pageNumber))) {
    return `${base}#page=${Number(pageNumber)}`;
  }
  return base;
}
