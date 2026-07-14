import { preprocessText } from './preprocessing.js';

export function trainModel(samples, options = {}) {
  const alpha = options.alpha ?? 1;
  const classes = ['spam', 'ham'];
  const classCounts = { spam: 0, ham: 0 };
  const tokenCountsByClass = { spam: {}, ham: {} };
  const vocabularySet = new Set();

  samples.forEach((sample) => {
    classCounts[sample.label] += 1;
    sample.tokens.forEach((token) => {
      vocabularySet.add(token);
      tokenCountsByClass[sample.label][token] = (tokenCountsByClass[sample.label][token] ?? 0) + 1;
    });
  });

  const vocabulary = Array.from(vocabularySet).sort();
  const totalDocs = samples.length;
  const totalTokensByClass = {
    spam: Object.values(tokenCountsByClass.spam).reduce((sum, value) => sum + value, 0),
    ham: Object.values(tokenCountsByClass.ham).reduce((sum, value) => sum + value, 0)
  };

  const priors = {
    spam: classCounts.spam / totalDocs,
    ham: classCounts.ham / totalDocs
  };

  const tokenProbabilities = {
    spam: {},
    ham: {}
  };

  vocabulary.forEach((token) => {
    const spamCount = tokenCountsByClass.spam[token] ?? 0;
    const hamCount = tokenCountsByClass.ham[token] ?? 0;
    tokenProbabilities.spam[token] = (spamCount + alpha) / (totalTokensByClass.spam + alpha * vocabulary.length);
    tokenProbabilities.ham[token] = (hamCount + alpha) / (totalTokensByClass.ham + alpha * vocabulary.length);
  });

  return {
    vocabulary,
    priors,
    tokenProbabilities,
    classTotals: totalTokensByClass,
    alpha,
    metadata: {
      totalDocuments: totalDocs,
      spamCount: classCounts.spam,
      hamCount: classCounts.ham,
      vocabSize: vocabulary.length,
      trainedAt: new Date().toISOString()
    }
  };
}

export function predictMessage(model, text) {
  const tokens = preprocessText(text);
  const logPrior = {
    spam: Math.log(model.priors.spam),
    ham: Math.log(model.priors.ham)
  };

  let logSpam = logPrior.spam;
  let logHam = logPrior.ham;
  const vocabSize = model.vocabulary.length;
  const alpha = model.alpha ?? 1;

  tokens.forEach((token) => {
    const spamProb = model.tokenProbabilities.spam[token] ?? (alpha / (model.classTotals.spam + alpha * vocabSize));
    const hamProb = model.tokenProbabilities.ham[token] ?? (alpha / (model.classTotals.ham + alpha * vocabSize));
    logSpam += Math.log(spamProb);
    logHam += Math.log(hamProb);
  });

  const maxLog = Math.max(logSpam, logHam);
  const expSpam = Math.exp(logSpam - maxLog);
  const expHam = Math.exp(logHam - maxLog);
  const total = expSpam + expHam;

  const probSpam = expSpam / total;
  const probHam = expHam / total;
  const prediction = probSpam >= probHam ? 'spam' : 'ham';
  const confidence = Math.max(probSpam, probHam) * 100;

  return {
    prediction,
    probSpam,
    probHam,
    confidence,
    tokens
  };
}

export function evaluateModel(model, samples) {
  const predictions = samples.map((sample) => {
    const result = predictMessage(model, sample.text);
    return result.prediction === sample.label;
  });

  const correct = predictions.filter(Boolean).length;
  const accuracy = predictions.length ? correct / predictions.length : 0;

  const truePositives = samples.filter((sample) => sample.label === 'spam' && predictMessage(model, sample.text).prediction === 'spam').length;
  const falsePositives = samples.filter((sample) => sample.label === 'ham' && predictMessage(model, sample.text).prediction === 'spam').length;
  const falseNegatives = samples.filter((sample) => sample.label === 'spam' && predictMessage(model, sample.text).prediction === 'ham').length;

  const precision = truePositives + falsePositives ? truePositives / (truePositives + falsePositives) : 0;
  const recall = truePositives + falseNegatives ? truePositives / (truePositives + falseNegatives) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;

  return { accuracy, precision, recall, f1 };
}
