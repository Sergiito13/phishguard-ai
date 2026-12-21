import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { stripTypeScriptTypes } from 'node:module';
import { test } from 'node:test';

const source = await readFile(new URL('../src/lib/analysis.ts', import.meta.url), 'utf8');
const URL_FIXTURE = 'https://service.invalid/fixture';
const ENDPOINT = 'http://127.0.0.1:8000/api/v1/analyze';

async function load(mode) {
  const code = stripTypeScriptTypes(source.replaceAll('import.meta.env',
    '(' + JSON.stringify({ VITE_ANALYSIS_MODE: mode }) + ')'));
  return import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
}

globalThis.window = { setTimeout, clearTimeout };
const api = await load('api');
const preview = await load('preview');

function stub(t, reply) {
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    assert.equal(url, ENDPOINT);
    assert.equal(opts.method, 'POST');
    assert.deepEqual(JSON.parse(opts.body), { url: URL_FIXTURE });
    return reply();
  });
}

test('preview returns no verdict and makes zero requests', async t => {
  stub(t, () => { throw new Error('unexpected network request'); });
  const result = await preview.analyzeURL(URL_FIXTURE);
  assert.equal(result.classification, 'not_analyzed');
  assert.equal(result.phishingScore, null);
  assert.equal(globalThis.fetch.mock.callCount(), 0);
});

for (const status of [422, 500, 503]) {
  test('HTTP '+status+' cannot become an alert or an unflagged verdict', async t => {
    stub(t, () => new Response('{}', { status }));
    await assert.rejects(api.analyzeURL(URL_FIXTURE), error =>
      error instanceof api.AnalysisError && error.key === (status === 503 ? 'errors.unavailable' : 'errors.http') &&
      error.options.status === status);
  });
}

for (const [label, score] of [['not_flagged', 0.1], ['potential_phishing', 0.9]]) {
  test('valid API verdict preserved: '+label, async t => {
    stub(t, () => Response.json({ url: URL_FIXTURE, prediction: label, phishing_score: score }));
    const result = await api.analyzeURL(URL_FIXTURE);
    assert.equal(result.classification, label);
    assert.equal(result.phishingScore, score);
    assert.equal(result.origin, 'api');
  });
}

for (const [failure, key] of [
  [new TypeError('synthetic offline failure'), 'errors.connection'],
  [new DOMException('synthetic timeout', 'AbortError'), 'errors.timeout'],
]) {
  test(key+' produces no verdict', async t => {
    stub(t, () => { throw failure; });
    await assert.rejects(api.analyzeURL(URL_FIXTURE), error =>
      error instanceof api.AnalysisError && error.key === key);
  });
}

test('unknown verdict is never mapped to not_flagged', async t => {
  stub(t, () => Response.json({ prediction: 'unavailable', phishing_score: 0 }));
  await assert.rejects(api.analyzeURL(URL_FIXTURE), error =>
    error instanceof api.AnalysisError && error.key === 'errors.unknownClassification');
});
