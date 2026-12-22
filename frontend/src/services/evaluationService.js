import { apiClient } from './apiClient.js';

export const evaluationService = {
  listDatasets: () => apiClient.get('/evaluation/datasets'),

  getDataset: (datasetId) =>
    apiClient.get(
      datasetId
        ? `/evaluation/dataset?dataset_id=${encodeURIComponent(datasetId)}`
        : '/evaluation/dataset'
    ),

  runEvaluation: (options = {}) =>
    apiClient.post('/evaluation/run', {
      k_values: [3, 5, 10],
      search_mode: 'hybrid',
      use_mock_judge: true,
      include_performance: true,
      ...options,
    }),

  listHistory: () => apiClient.get('/evaluation/history'),

  getReport: (evaluationId) =>
    apiClient.get(`/evaluation/reports/${encodeURIComponent(evaluationId)}`),
};
