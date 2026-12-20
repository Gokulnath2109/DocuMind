import { apiClient, buildApiUrl } from './apiClient.js';

export function uploadDocument(file, onProgress, autoProcess = true, options = {}) {
  const formData = new FormData();
  formData.append('file', file);
  const flag = autoProcess ? 'true' : 'false';
  const uploadIdParam = options.clientUploadId
    ? `&client_upload_id=${encodeURIComponent(options.clientUploadId)}`
    : '';
  return apiClient.upload(
    `/documents/upload?auto_process=${flag}${uploadIdParam}`,
    formData,
    onProgress,
    options
  );
}

export function cancelDocumentUpload(uploadId) {
  return apiClient.post(
    `/documents/upload/${encodeURIComponent(uploadId)}/cancel`,
    {}
  );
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
  const base = buildApiUrl(`/documents/${encodeURIComponent(documentId)}/file`);
  if (pageNumber != null && Number.isFinite(Number(pageNumber))) {
    return `${base}#page=${Number(pageNumber)}`;
  }
  return base;
}
