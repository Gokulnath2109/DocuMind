const API_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || '/api').replace(
  /\/+$/,
  ''
);

export class ApiError extends Error {
  constructor(message, status, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

function buildUrl(endpoint) {
  const normalizedEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  return `${API_BASE_URL}${normalizedEndpoint}`;
}

function getCookie(name) {
  if (typeof document === 'undefined') return null;
  const match = document.cookie
    .split('; ')
    .find((row) => row.startsWith(`${name}=`));
  return match ? decodeURIComponent(match.split('=')[1]) : null;
}

function attachCsrfHeader(method, headers = {}) {
  const upper = (method || 'GET').toUpperCase();
  if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(upper)) {
    const csrf = getCookie('documind_csrf_token');
    if (csrf) {
      return { ...headers, 'X-CSRF-Token': csrf };
    }
  }
  return headers;
}

async function request(endpoint, options = {}) {
  const method = options.method || 'GET';
  const response = await fetch(buildUrl(endpoint), {
    credentials: 'include',
    ...options,
    headers: attachCsrfHeader(method, {
      'Content-Type': 'application/json',
      ...options.headers,
    }),
  });

  if (response.status === 204 || response.status === 205) {
    return null;
  }

  const rawText = await response.text();
  const contentType = response.headers.get('content-type') || '';
  let data = null;
  if (rawText && rawText.trim() && contentType.includes('json')) {
    try {
      data = JSON.parse(rawText);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    if (response.status === 401 && !endpoint.startsWith('/auth/')) {
      window.dispatchEvent(new CustomEvent('documind:unauthorized'));
    }
    const message =
      data?.error?.message || `Request failed with status ${response.status}`;
    throw new ApiError(message, response.status, data?.error?.details ?? null);
  }

  return data;
}

function upload(endpoint, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', buildUrl(endpoint));
    xhr.withCredentials = true;
    const csrf = getCookie('documind_csrf_token');
    if (csrf) {
      xhr.setRequestHeader('X-CSRF-Token', csrf);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === 'function') {
        const percent = Math.round((event.loaded / event.total) * 100);
        onProgress(percent);
      }
    };

    xhr.onload = () => {
      let data = null;
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
        return;
      }

      const message =
        data?.error?.message || `Upload failed with status ${xhr.status}`;
      reject(new ApiError(message, xhr.status, data?.error?.details ?? null));
    };

    xhr.onerror = () => {
      reject(new ApiError('Network error while uploading document.', 0));
    };

    xhr.send(formData);
  });
}

export const apiClient = {
  get: (endpoint, options) => request(endpoint, { method: 'GET', ...options }),
  post: (endpoint, body, options) =>
    request(endpoint, {
      method: 'POST',
      body: body !== undefined ? JSON.stringify(body) : undefined,
      ...options,
    }),
  patch: (endpoint, body, options) =>
    request(endpoint, {
      method: 'PATCH',
      body: body !== undefined ? JSON.stringify(body) : undefined,
      ...options,
    }),
  delete: (endpoint, options) =>
    request(endpoint, { method: 'DELETE', ...options }),
  upload,
};
