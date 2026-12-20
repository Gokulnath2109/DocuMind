const API_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || '/api').replace(
  /\/+$/,
  ''
);

const STATUS_FALLBACK_MESSAGES = {
  400: 'The request was invalid. Please check your input and try again.',
  401: 'Your session has expired or you are not authenticated. Please sign in again.',
  403: 'You do not have permission to perform this action.',
  404: 'The requested resource was not found.',
  409: 'This operation conflicts with the current state of the resource.',
  413: 'The uploaded file exceeds the maximum allowed size.',
  422: 'The submitted data failed validation.',
  429: 'Too many requests. Please wait a moment and try again.',
  500: 'An unexpected server error occurred. Please try again.',
  502: 'Upstream service is unavailable. Please try again shortly.',
  503: 'The service is temporarily unavailable. Please try again shortly.',
};

export class ApiError extends Error {
  constructor(message, status, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

export function buildApiUrl(endpoint) {
  const normalizedEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  return `${API_BASE_URL}${normalizedEndpoint}`;
}

export function getCsrfToken() {
  if (typeof document === 'undefined') return null;
  const match = document.cookie
    .split('; ')
    .find((row) => row.startsWith('documind_csrf_token='));
  return match ? decodeURIComponent(match.split('=')[1]) : null;
}

export function notifyUnauthorized() {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent('documind:unauthorized'));
  }
}

export function extractErrorMessage(status, data, defaultPrefix = 'Request failed') {
  if (data?.error?.message) {
    return data.error.message;
  }
  if (typeof data?.detail === 'string' && data.detail.trim()) {
    return data.detail;
  }
  if (STATUS_FALLBACK_MESSAGES[status]) {
    return STATUS_FALLBACK_MESSAGES[status];
  }
  return `${defaultPrefix} with status ${status}`;
}

function attachCsrfHeader(method, headers = {}) {
  const upper = (method || 'GET').toUpperCase();
  if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(upper)) {
    const csrf = getCsrfToken();
    if (csrf) {
      return { ...headers, 'X-CSRF-Token': csrf };
    }
  }
  return headers;
}

async function request(endpoint, options = {}) {
  const { timeoutMs, signal: externalSignal, ...fetchOptions } = options;
  const method = fetchOptions.method || 'GET';

  let timeoutId = null;
  let controller = null;
  let didTimeout = false;
  let signal = externalSignal;

  if (timeoutMs && timeoutMs > 0) {
    controller = new AbortController();
    signal = controller.signal;
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort();
      } else {
        externalSignal.addEventListener('abort', () => controller.abort(), {
          once: true,
        });
      }
    }
    timeoutId = setTimeout(() => {
      didTimeout = true;
      controller.abort();
    }, timeoutMs);
  }

  let response;
  try {
    response = await fetch(buildApiUrl(endpoint), {
      credentials: 'include',
      ...fetchOptions,
      signal,
      headers: attachCsrfHeader(method, {
        'Content-Type': 'application/json',
        ...fetchOptions.headers,
      }),
    });
  } catch (err) {
    if (didTimeout) {
      throw new ApiError('The request timed out. Please try again.', 408);
    }
    if (err?.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Unable to reach the server. Please check your connection and try again.',
      0
    );
  } finally {
    if (timeoutId !== null) {
      clearTimeout(timeoutId);
    }
  }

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
      notifyUnauthorized();
    }
    const message = extractErrorMessage(response.status, data, 'Request failed');
    throw new ApiError(message, response.status, data?.error?.details ?? null);
  }

  if (rawText && rawText.trim() && contentType.includes('json') && data === null) {
    throw new ApiError('Received a malformed JSON response from the server.', 502);
  }

  return data;
}

function upload(endpoint, formData, onProgress, options = {}) {
  return new Promise((resolve, reject) => {
    const { signal, timeoutMs } = options;
    if (signal?.aborted) {
      const abortErr = new Error('Upload aborted.');
      abortErr.name = 'AbortError';
      reject(abortErr);
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', buildApiUrl(endpoint));
    xhr.withCredentials = true;
    if (timeoutMs && timeoutMs > 0) {
      xhr.timeout = timeoutMs;
    }

    const csrf = getCsrfToken();
    if (csrf) {
      xhr.setRequestHeader('X-CSRF-Token', csrf);
    }

    const onAbortSignal = () => {
      xhr.abort();
    };
    if (signal) {
      signal.addEventListener('abort', onAbortSignal, { once: true });
    }

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener('abort', onAbortSignal);
      }
    };

    xhr.upload.onprogress = (event) => {
      if (signal?.aborted) return;
      if (event.lengthComputable && typeof onProgress === 'function') {
        const percent = Math.round((event.loaded / event.total) * 100);
        onProgress(percent);
      }
    };

    xhr.onload = () => {
      cleanup();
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

      if (xhr.status === 401) {
        notifyUnauthorized();
      }
      const message = extractErrorMessage(xhr.status, data, 'Upload failed');
      reject(new ApiError(message, xhr.status, data?.error?.details ?? null));
    };

    xhr.onerror = () => {
      cleanup();
      reject(new ApiError('Network error while uploading document.', 0));
    };

    xhr.ontimeout = () => {
      cleanup();
      reject(new ApiError('Document upload timed out. Please try again.', 408));
    };

    xhr.onabort = () => {
      cleanup();
      const abortErr = new Error('Upload aborted.');
      abortErr.name = 'AbortError';
      reject(abortErr);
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
