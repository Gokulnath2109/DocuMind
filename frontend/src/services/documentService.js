import { apiClient } from './apiClient';

export function uploadDocument(file, onProgress) {
  const formData = new FormData();
  formData.append('file', file);
  return apiClient.upload('/documents/upload', formData, onProgress);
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
