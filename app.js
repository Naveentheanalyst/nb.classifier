import { normalizeLabel, preprocessDataset } from './preprocessing.js';
import { evaluateModel, predictMessage, trainModel } from './naivebayes.js';

function formatPercent(value) {
  return `${Math.round((value ?? 0) * 100)}%`;
}

const STORAGE_KEYS = {
  model: 'spam-classifier-model-v1',
  history: 'spam-classifier-history-v1'
};
const BASE_DATASET_URL = 'https://raw.githubusercontent.com/codebasics/py/refs/heads/master/ML/14_naive_bayes/spam.csv';

const state = {
  dataset: null,
  model: null,
  trainingMetrics: null,
  predictionHistory: [],
  charts: {}
};

const elements = {};

function init() {
  cacheElements();
  bindEvents();
  restorePersistedState();
  loadBaseDataset();
  updateNavHighlight();
}

function cacheElements() {
  elements.datasetFile = document.getElementById('datasetFile');
  elements.dropzone = document.getElementById('dropzone');
  elements.textColumnSelect = document.getElementById('textColumnSelect');
  elements.labelColumnSelect = document.getElementById('labelColumnSelect');
  elements.datasetMeta = document.getElementById('datasetMeta');
  elements.trainBtn = document.getElementById('trainBtn');
  elements.trainStatus = document.getElementById('trainStatus');
  elements.vocabMetric = document.getElementById('vocabMetric');
  elements.docsMetric = document.getElementById('docsMetric');
  elements.timeMetric = document.getElementById('timeMetric');
  elements.accuracyMetric = document.getElementById('accuracyMetric');
  elements.precisionMetric = document.getElementById('precisionMetric');
  elements.recallMetric = document.getElementById('recallMetric');
  elements.f1Metric = document.getElementById('f1Metric');
  // model status and restore status removed in minimal UI; guard usage elsewhere
  elements.messageInput = document.getElementById('messageInput');
  elements.predictBtn = document.getElementById('predictBtn');
  elements.clearBtn = document.getElementById('clearBtn');
  elements.sampleMessageBtn = document.getElementById('sampleMessageBtn');
  elements.predictionResult = document.getElementById('predictionResult');
  elements.totalMessagesStat = document.getElementById('totalMessagesStat');
  elements.spamStat = document.getElementById('spamStat');
  elements.hamStat = document.getElementById('hamStat');
  elements.vocabStat = document.getElementById('vocabStat');
  elements.accuracyStat = document.getElementById('accuracyStat');
  elements.distributionChart = document.getElementById('distributionChart');
  elements.spamWordsChart = document.getElementById('spamWordsChart');
  elements.hamWordsChart = document.getElementById('hamWordsChart');
  elements.historyList = document.getElementById('historyList');
  elements.clearHistoryBtn = document.getElementById('clearHistoryBtn');
  elements.exportHistoryBtn = document.getElementById('exportHistoryBtn');
  elements.loadSampleBtn = document.getElementById('loadSampleBtn');
}

function bindEvents() {
  if (elements.datasetFile) elements.datasetFile.addEventListener('change', handleFileSelection);
  if (elements.dropzone) {
    elements.dropzone.addEventListener('dragover', (event) => {
      event.preventDefault();
      elements.dropzone.classList.add('drag-over');
    });
    elements.dropzone.addEventListener('dragleave', () => elements.dropzone.classList.remove('drag-over'));
    elements.dropzone.addEventListener('drop', handleDrop);
    elements.dropzone.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        if (elements.datasetFile) elements.datasetFile.click();
      }
    });
  }
  if (elements.textColumnSelect) elements.textColumnSelect.addEventListener('change', handleColumnSelection);
  if (elements.labelColumnSelect) elements.labelColumnSelect.addEventListener('change', handleColumnSelection);
  if (elements.trainBtn) elements.trainBtn.addEventListener('click', trainFromDataset);
  elements.predictBtn.addEventListener('click', predictFromInput);
  elements.clearBtn.addEventListener('click', () => {
    elements.messageInput.value = '';
    elements.predictionResult.innerHTML = `
      <p class="result-title">Waiting for a prediction</p>
      <p class="muted">The result card will appear here with the confidence score and probability bar.</p>
    `;
  });
  if (elements.sampleMessageBtn) elements.sampleMessageBtn.addEventListener('click', () => {
    elements.messageInput.value = 'Congratulations! You have won a free iPhone. Claim now before midnight.';
    predictFromInput();
  });
  if (elements.clearHistoryBtn) elements.clearHistoryBtn.addEventListener('click', clearHistory);
  if (elements.exportHistoryBtn) elements.exportHistoryBtn.addEventListener('click', exportHistory);
  if (elements.loadSampleBtn) elements.loadSampleBtn.addEventListener('click', loadSampleDataset);
  document.querySelectorAll('.nav-links a').forEach((link) => link.addEventListener('click', updateNavHighlight));
  window.addEventListener('scroll', updateNavHighlight);
}

function handleFileSelection(event) {
  const [file] = event.target.files || [];
  if (!file) return;
  parseCsvFile(file);
}

function handleDrop(event) {
  event.preventDefault();
  elements.dropzone.classList.remove('drag-over');
  const [file] = event.dataTransfer.files || [];
  if (file) parseCsvFile(file);
}

function parseCsvFile(file) {
  if (!window.Papa) {
    setTrainStatus('PapaParse is required to parse the CSV file.');
    return;
  }

  setTrainStatus(`Loading ${file.name}...`);
  file.text().then((csvText) => {
    parseCsvText(csvText, file.name);
  }).catch(() => {
    setTrainStatus('The CSV could not be loaded. Please try another file.');
  });
}

function loadBaseDataset() {
  if (!window.Papa) {
    setTrainStatus('PapaParse is required to load the built-in dataset.');
    return;
  }

  setTrainStatus('Loading built-in dataset...');
  fetch(BASE_DATASET_URL)
    .then((response) => {
      if (!response.ok) {
        throw new Error('Unable to fetch the base dataset.');
      }
      return response.text();
    })
    .then((csvText) => {
      parseCsvText(csvText, 'spam.csv');
      if (!state.model) {
        trainFromDataset();
      }
    })
    .catch(() => {
      setTrainStatus('The built-in dataset could not be loaded.');
    });
}

function parseCsvText(csvText, fileName) {
  Papa.parse(csvText, {
    header: true,
    skipEmptyLines: true,
    complete: (results) => {
      const headers = results.meta.fields || [];
      if (!headers.length) {
        setTrainStatus('The CSV file appears to be empty.');
        return;
      }

      const rows = results.data.filter((row) => Object.values(row).some((value) => String(value ?? '').trim()));
      const resolvedColumns = resolveDatasetColumns(headers);
      const textColumn = resolvedColumns.textColumn;
      const labelColumn = resolvedColumns.labelColumn;
      const spamCount = rows.filter((row) => normalizeLabel(row[labelColumn]) === 'spam').length;
      const hamCount = rows.length - spamCount;

      state.dataset = {
        fileName,
        headers,
        rows,
        textColumn,
        labelColumn,
        spamCount,
        hamCount
      };

      populateColumnSelectors(headers, textColumn, labelColumn);
      renderDatasetMeta();
      setTrainStatus(`Loaded ${rows.length} rows from ${fileName}.`);
      updateStats();
    },
    error: () => {
      setTrainStatus('The CSV could not be parsed. Please try another file.');
    }
  });
}

function resolveDatasetColumns(headers) {
  const normalizedHeaders = headers.map((header) => String(header).trim().toLowerCase());
  const textIndex = normalizedHeaders.findIndex((header) => ['text', 'message', 'content', 'body', 'sms'].includes(header));
  const labelIndex = normalizedHeaders.findIndex((header) => ['label', 'class', 'category', 'target', 'spam', 'ham', 'is_spam'].includes(header));

  return {
    textColumn: textIndex >= 0 ? headers[textIndex] : headers.find((header) => String(header).toLowerCase().includes('text')) || headers[0],
    labelColumn: labelIndex >= 0 ? headers[labelIndex] : headers.find((header) => String(header).toLowerCase().includes('label')) || headers[1] || headers[0]
  };
}

function populateColumnSelectors(headers, textColumn, labelColumn) {
  elements.textColumnSelect.innerHTML = '';
  elements.labelColumnSelect.innerHTML = '';
  headers.forEach((header) => {
    const option = document.createElement('option');
    option.value = header;
    option.textContent = header;
    elements.textColumnSelect.appendChild(option.cloneNode(true));
    elements.labelColumnSelect.appendChild(option.cloneNode(true));
  });
  elements.textColumnSelect.value = textColumn;
  elements.labelColumnSelect.value = labelColumn;
}

function handleColumnSelection() {
  if (!state.dataset) return;
  state.dataset.textColumn = elements.textColumnSelect.value;
  state.dataset.labelColumn = elements.labelColumnSelect.value;
  const spamCount = state.dataset.rows.filter((row) => normalizeLabel(row[state.dataset.labelColumn]) === 'spam').length;
  state.dataset.spamCount = spamCount;
  state.dataset.hamCount = state.dataset.rows.length - spamCount;
  renderDatasetMeta();
  updateStats();
}

function renderDatasetMeta() {
  if (!state.dataset) {
    elements.datasetMeta.innerHTML = '';
    return;
  }

  const { fileName, rows, spamCount, hamCount } = state.dataset;
  elements.datasetMeta.innerHTML = `
    <span>File: ${fileName}</span>
    <span>Rows: ${rows.length}</span>
    <span>Spam: ${spamCount}</span>
    <span>Ham: ${hamCount}</span>
  `;
}

async function trainFromDataset() {
  if (!state.dataset) {
    setTrainStatus('Please upload a CSV dataset first.');
    return;
  }

  const startTime = performance.now();
  if (elements.trainBtn) elements.trainBtn.disabled = true;
  setTrainStatus('Training in progress...');

  const preparedRows = preprocessDataset(state.dataset.rows, {
    textColumn: state.dataset.textColumn,
    labelColumn: state.dataset.labelColumn
  });

  const worker = new Worker('./worker.js', { type: 'module' });
  worker.onmessage = (event) => {
    const { type, payload, error } = event.data;
    if (type === 'progress') {
      setTrainStatus(payload.message);
      return;
    }
    if (type === 'done') {
      const endTime = performance.now();
      const trainingTime = Math.round(endTime - startTime);
      state.model = payload.model;
      state.trainingMetrics = { ...payload.metrics, trainingTime };
      state.model.metadata = {
        ...state.model.metadata,
        sourceFile: state.dataset.fileName,
        textColumn: state.dataset.textColumn,
        labelColumn: state.dataset.labelColumn,
        trainingTime,
        accuracy: payload.metrics.accuracy,
        precision: payload.metrics.precision,
        recall: payload.metrics.recall,
        f1: payload.metrics.f1
      };
      saveModel();
      renderTrainingMetrics();
      updateStats();
      renderPrediction();
      setTrainStatus(`Training complete in ${trainingTime} ms.`);
      if (elements.trainBtn) elements.trainBtn.disabled = false;
      worker.terminate();
    }
    if (type === 'error') {
      setTrainStatus(error || 'Training failed.');
      if (elements.trainBtn) elements.trainBtn.disabled = false;
      worker.terminate();
    }
  };

  worker.onerror = () => {
    setTrainStatus('The worker failed unexpectedly.');
    if (elements.trainBtn) elements.trainBtn.disabled = false;
  };

  worker.postMessage({
    rows: preparedRows,
    config: {
      textColumn: state.dataset.textColumn,
      labelColumn: state.dataset.labelColumn,
      alpha: 1
    }
  });
}

function renderTrainingMetrics() {
  if (!state.trainingMetrics) return;
  const { vocabularySize, totalDocuments, trainingTime, accuracy, precision, recall, f1 } = state.trainingMetrics;
  if (elements.vocabMetric) elements.vocabMetric.textContent = vocabularySize;
  if (elements.docsMetric) elements.docsMetric.textContent = totalDocuments;
  if (elements.timeMetric) elements.timeMetric.textContent = `${trainingTime} ms`;
  if (elements.accuracyMetric) elements.accuracyMetric.textContent = `${formatPercent(accuracy)}`;
  if (elements.precisionMetric) elements.precisionMetric.textContent = `${formatPercent(precision)}`;
  if (elements.recallMetric) elements.recallMetric.textContent = `${formatPercent(recall)}`;
  if (elements.f1Metric) elements.f1Metric.textContent = `${formatPercent(f1)}`;

  if (elements.modelStatus) elements.modelStatus.textContent = 'Model trained';
  if (elements.modelSummary) elements.modelSummary.textContent = `${vocabularySize} words learned from ${totalDocuments} messages.`;
}

function setTrainStatus(message) {
  if (elements.trainStatus) elements.trainStatus.textContent = message;
}

function predictFromInput() {
  if (!state.model) {
    elements.predictionResult.innerHTML = '<p class="result-title">Train a model first</p><p class="muted">Upload and train a dataset before making predictions.</p>';
    return;
  }

  const message = elements.messageInput.value.trim();
  if (!message) {
    elements.predictionResult.innerHTML = '<p class="result-title">Enter a message</p><p class="muted">Type a message to classify it.</p>';
    return;
  }

  const result = predictMessage(state.model, message);
  const confidencePercent = Math.round(result.confidence);
  const label = result.prediction.toUpperCase();
  const badgeClass = result.prediction === 'spam' ? 'spam' : 'ham';
  const probabilityValue = Math.round(result.probSpam * 100);

  elements.predictionResult.innerHTML = `
    <div class="result-badge ${badgeClass}">${label}</div>
    <p class="result-title">${label === 'SPAM' ? 'Likely spam' : 'Likely ham'}</p>
    <p class="muted">Confidence ${confidencePercent}%</p>
    <div class="progress-bar" aria-label="Probability bar">
      <div class="progress-fill" style="width:${confidencePercent}%"></div>
    </div>
    <p class="muted">Spam probability: ${Math.round(result.probSpam * 100)}%</p>
    <p class="muted">Ham probability: ${Math.round(result.probHam * 100)}%</p>
  `;

  state.predictionHistory.unshift({
    id: Date.now(),
    message,
    prediction: result.prediction,
    confidence: confidencePercent,
    timestamp: new Date().toLocaleString()
  });
  state.predictionHistory = state.predictionHistory.slice(0, 20);
  saveHistory();
  renderHistory();
}

function renderPrediction() {
  if (!state.model) {
    elements.predictionResult.innerHTML = `
      <p class="result-title">Waiting for a prediction</p>
      <p class="muted">The result card will appear here with the confidence score and probability bar.</p>
    `;
    return;
  }

  elements.predictionResult.innerHTML = `
    <p class="result-title">Model is ready</p>
    <p class="muted">Your browser-trained model is ready to classify messages.</p>
  `;
}

function updateStats() {
  if (!state.dataset && !state.model) {
    if (elements.totalMessagesStat) elements.totalMessagesStat.textContent = '0';
    if (elements.spamStat) elements.spamStat.textContent = '0';
    if (elements.hamStat) elements.hamStat.textContent = '0';
    if (elements.vocabStat) elements.vocabStat.textContent = '0';
    if (elements.accuracyStat) elements.accuracyStat.textContent = '0%';
    if (elements.distributionChart) destroyChart('distributionChart');
    if (elements.spamWordsChart) destroyChart('spamWordsChart');
    if (elements.hamWordsChart) destroyChart('hamWordsChart');
    return;
  }

  const totalMessages = state.dataset ? state.dataset.rows.length : 0;
  const spamCount = state.dataset ? state.dataset.spamCount : 0;
  const hamCount = state.dataset ? state.dataset.hamCount : 0;
  const vocabularySize = state.model ? state.model.vocabulary.length : 0;
  const accuracy = state.trainingMetrics ? state.trainingMetrics.accuracy : 0;

  if (elements.totalMessagesStat) elements.totalMessagesStat.textContent = totalMessages;
  if (elements.spamStat) elements.spamStat.textContent = spamCount;
  if (elements.hamStat) elements.hamStat.textContent = hamCount;
  if (elements.vocabStat) elements.vocabStat.textContent = vocabularySize;
  if (elements.accuracyStat) elements.accuracyStat.textContent = `${formatPercent(accuracy)}`;

  if (elements.distributionChart) {
    const distributionData = {
      labels: ['Spam', 'Ham'],
      datasets: [{
        data: [spamCount, hamCount],
        backgroundColor: ['#ff3b30', '#34c759']
      }]
    };
    createChart('distributionChart', 'doughnut', distributionData);
  }

  if (state.model && elements.spamWordsChart && elements.hamWordsChart) {
    const spamWords = createWordChartData(state.model, 'spam', 5);
    const hamWords = createWordChartData(state.model, 'ham', 5);
    createChart('spamWordsChart', 'bar', spamWords);
    createChart('hamWordsChart', 'bar', hamWords);
  } else {
    if (elements.spamWordsChart) destroyChart('spamWordsChart');
    if (elements.hamWordsChart) destroyChart('hamWordsChart');
  }
}

function renderHistory() {
  if (!elements.historyList) return;
  if (!state.predictionHistory.length) {
    elements.historyList.innerHTML = '<p class="muted">No predictions yet.</p>';
    return;
  }

  elements.historyList.innerHTML = state.predictionHistory
    .map((entry) => `
      <div class="history-item">
        <div>
          <p><strong>${entry.message}</strong></p>
          <p class="muted">${entry.timestamp}</p>
        </div>
        <div class="history-item-actions">
          <span class="badge ${entry.prediction === 'spam' ? 'spam' : 'ham'}">${entry.prediction.toUpperCase()}</span>
          <span class="muted">${entry.confidence}%</span>
          <button class="button ghost" data-id="${entry.id}" aria-label="Delete prediction">✕</button>
        </div>
      </div>
    `)
    .join('');

  elements.historyList.querySelectorAll('button[data-id]').forEach((button) => {
    button.addEventListener('click', () => deleteHistoryEntry(Number(button.dataset.id)));
  });
}

function clearHistory() {
  state.predictionHistory = [];
  saveHistory();
  renderHistory();
}

function deleteHistoryEntry(id) {
  state.predictionHistory = state.predictionHistory.filter((item) => item.id !== id);
  saveHistory();
  renderHistory();
}

function exportHistory() {
  if (!state.predictionHistory.length) {
    return;
  }
  const csv = exportCsv(state.predictionHistory);
  saveJson(csv, 'prediction-history.csv');
}

function saveModel() {
  const payload = {
    model: state.model,
    trainingMetrics: state.trainingMetrics,
    datasetSummary: state.dataset ? { fileName: state.dataset.fileName, rows: state.dataset.rows.length } : null
  };
  localStorage.setItem(STORAGE_KEYS.model, JSON.stringify(payload));
}

function saveHistory() {
  localStorage.setItem(STORAGE_KEYS.history, JSON.stringify(state.predictionHistory));
}

function restorePersistedState() {
  try {
    const modelPayload = localStorage.getItem(STORAGE_KEYS.model);
    if (modelPayload) {
      const parsed = JSON.parse(modelPayload);
      if (parsed?.model) {
        state.model = parsed.model;
        state.trainingMetrics = parsed.trainingMetrics;
        if (elements.restoreStatus) elements.restoreStatus.textContent = 'Restored a previously trained model from this browser.';
        if (elements.modelStatus) elements.modelStatus.textContent = 'Model restored';
        if (elements.modelSummary) elements.modelSummary.textContent = 'Your locally saved model is ready for predictions.';
        renderTrainingMetrics();
        updateStats();
        renderPrediction();
      }
    }

    const historyPayload = localStorage.getItem(STORAGE_KEYS.history);
    if (historyPayload) {
      const parsedHistory = JSON.parse(historyPayload);
      if (Array.isArray(parsedHistory)) {
        state.predictionHistory = parsedHistory;
      }
    }
    renderHistory();
  } catch (error) {
    console.error('Failed to restore state', error);
  }
}

async function loadSampleDataset() {
  loadBaseDataset();
}

function updateNavHighlight() {
  const sections = document.querySelectorAll('main section');
  const scrollPosition = window.scrollY + 140;
  sections.forEach((section) => {
    const id = section.id;
    const link = document.querySelector(`.nav-links a[href="#${id}"]`);
    if (link) {
      const isActive = section.offsetTop <= scrollPosition && section.offsetTop + section.offsetHeight > scrollPosition;
      link.style.color = isActive ? 'var(--text)' : '';
    }
  });
}

init();
