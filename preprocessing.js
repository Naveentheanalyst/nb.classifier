const DEFAULT_STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'but', 'by', 'for', 'from', 'had', 'has',
  'have', 'he', 'her', 'here', 'him', 'his', 'how', 'i', 'in', 'into', 'is', 'it', 'its',
  'me', 'my', 'of', 'on', 'or', 'our', 'ours', 'she', 'that', 'the', 'their', 'them',
  'there', 'they', 'this', 'to', 'was', 'were', 'what', 'when', 'where', 'which', 'who',
  'whom', 'why', 'will', 'with', 'you', 'your', 'yours', 'can', 'could', 'would', 'should',
  'do', 'did', 'does', 'not', 'no', 'yes', 'we', 'so', 'if', 'then', 'than', 'too', 'very',
  'just', 'now', 'all', 'any', 'some', 'about', 'after', 'before', 'during', 'again', 'also', 'am',
  'been', 'being', 'get', 'got', 'going', 'come', 'came', 'let', 'lets', 'im', 'ive'
]);

function normalizeText(text) {
  return String(text ?? '')
    .toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/gi, ' ')
    .replace(/\b[\w.-]+@[\w.-]+\.[a-z]{2,}\b/gi, ' ')
    .replace(/[^a-z\s]/g, ' ')
    .replace(/\d+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function simpleStem(word) {
  if (word.length <= 4) return word;
  if (word.endsWith('ing') && word.length > 6) return word.slice(0, -3);
  if (word.endsWith('ed') && word.length > 5) return word.slice(0, -2);
  if (word.endsWith('s') && word.length > 4 && !word.endsWith('ss')) return word.slice(0, -1);
  return word;
}

export function preprocessText(text, options = {}) {
  const removeStopwords = options.removeStopwords ?? true;
  const normalized = normalizeText(text);
  const tokens = normalized
    .split(' ')
    .filter(Boolean)
    .map((token) => simpleStem(token));

  if (!removeStopwords) return tokens;
  return tokens.filter((token) => !DEFAULT_STOPWORDS.has(token));
}

export function normalizeLabel(label) {
  const value = String(label ?? '').trim().toLowerCase();
  if (value === 'spam' || value === '1' || value === 'yes' || value === 'true') return 'spam';
  return 'ham';
}

export function buildDatasetRows(rows, config) {
  const { textColumn, labelColumn } = config;
  return rows
    .map((row) => ({
      text: String(row[textColumn] ?? ''),
      label: normalizeLabel(row[labelColumn])
    }))
    .filter((row) => row.text.trim().length > 0);
}

export function preprocessDataset(rows, config = {}) {
  return buildDatasetRows(rows, config).map((row) => ({
    ...row,
    tokens: preprocessText(row.text)
  }));
}
