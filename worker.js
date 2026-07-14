import { preprocessText } from './preprocessing.js';
import { evaluateModel, trainModel } from './naivebayes.js';

self.onmessage = (event) => {
  const { rows, config } = event.data;
  try {
    self.postMessage({ type: 'progress', payload: { message: 'Preprocessing messages...' } });
    const samples = rows.map((row) => ({
      text: row.text,
      label: row.label,
      tokens: preprocessText(row.text)
    }));

    self.postMessage({ type: 'progress', payload: { message: 'Training the Naive Bayes model...' } });
    const model = trainModel(samples, { alpha: config.alpha ?? 1 });
    const metrics = evaluateModel(model, samples);

    self.postMessage({
      type: 'done',
      payload: {
        model,
        metrics: {
          vocabularySize: model.vocabulary.length,
          totalDocuments: samples.length,
          accuracy: metrics.accuracy,
          precision: metrics.precision,
          recall: metrics.recall,
          f1: metrics.f1
        }
      }
    });
  } catch (error) {
    self.postMessage({ type: 'error', error: error.message || 'Training failed.' });
  }
};
