import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { registerHooks, stripTypeScriptTypes } from 'node:module';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { test } from 'node:test';

const URL_FIXTURE = 'https://contract.invalid/';
const ENDPOINT = 'http://127.0.0.1:8000/api/v1/analyze';
const backend = fileURLToPath(new URL('../../backend/', import.meta.url));
// In-memory TestClient only: no server, network listener, real model or URLs.
const samples = JSON.parse(execFileSync(process.env.PHISHGUARD_PYTHON || 'python',
  ['-B', '-m', 'tests.export_v24_contract_fixtures'],
  { cwd: backend, encoding: 'utf8', timeout: 30000 }));
const frontendSource = await readFile(new URL('../src/lib/analysis.ts', import.meta.url), 'utf8');
const frontendCode = stripTypeScriptTypes(frontendSource.replaceAll('import.meta.env',
  '(' + JSON.stringify({ VITE_ANALYSIS_MODE: 'api' }) + ')'));
const frontend = await import('data:text/javascript;base64,' + Buffer.from(frontendCode).toString('base64'));

globalThis.window = { setTimeout, clearTimeout };

function replay(t, name, status) {
  const sample = samples[name];
  assert.equal(sample.status, status);
  assert.ok(!JSON.stringify(sample.body).includes('SYNTHETIC_DETAIL'));
  t.mock.method(globalThis, 'fetch', async (url, request) => {
    assert.equal(url, ENDPOINT);
    assert.equal(request.method, 'POST');
    assert.deepEqual(JSON.parse(request.body), { url: URL_FIXTURE });
    return Response.json(sample.body, { status: sample.status, headers: sample.retry_after ? { 'Retry-After': sample.retry_after } : undefined });
  });
}

const successes = [
  ['unflagged', 'not_flagged', 0.125],
  ['flagged', 'potential_phishing', 0.875],
];
const failures = [
  ['rejected', 422, 'errors.invalidUrl'],
  ['internal', 500, 'errors.http'],
  ['unavailable', 503, 'errors.modelUnavailable'],
  ['artifact_unavailable', 503, 'errors.modelUnavailable'],
  ['saturated', 503, 'errors.modelUnavailable'],
  ['schema_rejected', 422, 'errors.invalidUrl'],
  ['body_too_large', 413, 'errors.http'],
];

test('React API client consumes FastAPI emitted verdicts and model metadata', async t => {
  for (const [scenario, prediction, score] of successes) {
    await t.test(scenario, async t => {
      replay(t, scenario, 200);
      const result = await frontend.analyzeURL(URL_FIXTURE);
      assert.equal(result.classification, prediction);
      assert.equal(result.phishingScore, score);
      assert.equal(result.threshold, 0.625);
      assert.equal(result.calibrated, false);
      assert.equal(result.modelVersion, 'synthetic-cross-client-fixture');
      assert.equal(result.origin, 'api');
    });
  }
});

test('React API client never turns FastAPI failures into verdicts', async t => {
  for (const [scenario, status] of failures) {
    await t.test(scenario, async t => {
      replay(t, scenario, status);
      await assert.rejects(frontend.analyzeURL(URL_FIXTURE), error =>
        error instanceof frontend.AnalysisError &&
        ((error.key === 'errors.http' && error.options.status === status) ||
          (status === 503 && error.key === 'errors.unavailable')));
    });
  }
});

const extensionPath = process.env.PHISHGUARD_EXTENSION_DIR;

async function extensionClient(directory, modulePath = 'lib/api/analysis.ts') {
  const root = resolve(directory);
  const ownFile = url => {
    if (!url?.startsWith('file:')) return false;
    const rel = relative(root, fileURLToPath(url));
    return Boolean(rel) && !isAbsolute(rel) && rel !== '..' && !rel.startsWith('..' + sep);
  };
  // Resolve the extension's source imports as WXT would, without building or modifying it.
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (ownFile(context.parentURL) && specifier.startsWith('.')) {
        const candidate = new URL(specifier + '.ts', context.parentURL);
        if (ownFile(candidate.href) && existsSync(candidate)) return next(candidate.href, context);
      }
      return next(specifier, context);
    },
    load(url, context, next) {
      if (ownFile(url) && url.endsWith('.ts')) {
        const loaded = next(url, { ...context, format: 'module' });
        return { ...loaded, source: stripTypeScriptTypes(loaded.source.toString(), { mode: 'transform' }) };
      }
      return next(url, context);
    },
  });
  try {
    return await import(pathToFileURL(resolve(root, modulePath)).href);
  } finally {
    hooks.deregister();
  }
}

test('Browser extension API client consumes the same emitted contract',
  { skip: !extensionPath && 'Set PHISHGUARD_EXTENSION_DIR to a local extension checkout' }, async t => {
    const extension = await extensionClient(extensionPath);
    for (const [scenario, prediction, score] of successes) {
      await t.test(scenario, async t => {
        replay(t, scenario, 200);
        const result = await extension.createAnalysisClient()(URL_FIXTURE);
        assert.equal(result.prediction, prediction);
        assert.equal(result.phishing_score, score);
        assert.equal(result.threshold, 0.625);
        assert.equal(result.calibrated, false);
        assert.equal(result.model_version, 'synthetic-cross-client-fixture');
        assert.equal(result.features_analyzed, 20);
      });
    }
    for (const [scenario, status, key] of failures) {
      await t.test(scenario, async t => {
        replay(t, scenario, status);
        await assert.rejects(extension.createAnalysisClient()(URL_FIXTURE), error =>
          error instanceof extension.AnalysisApiError && error.translationKey === key);
      });
    }
  });

const diagnosticsPath = 'lib/diagnostics/protectionDiagnostics.ts';
const hasDiagnostics = extensionPath && existsSync(resolve(extensionPath, diagnosticsPath));

test('Browser extension diagnostics consumes actual ASGI readiness and liveness',
  { skip: !hasDiagnostics && 'Set PHISHGUARD_EXTENSION_DIR to a local checkout with protection diagnostics' }, async t => {
    const extension = await extensionClient(extensionPath, diagnosticsPath);
    for (const [scenario, expected, status] of [
      ['readiness_unknown', 'notReadyUnknown', 503],
      ['readiness_preflight', 'preflight', 200],
      ['readiness_unavailable', 'unavailable', 503],
      ['readiness_loaded', 'loaded', 200],
    ]) {
      await t.test(scenario, async () => {
        const calls = [];
        const io = {
          tab: async () => ({ id: 7, windowId: 2, active: true, incognito: false, url: 'https://contract.invalid/' }),
          privateProcess: () => false,
          read: async () => ({}),
          contains: async () => true,
          request: async (target, init) => {
            calls.push([target, init.method]);
            assert.equal(init.body, undefined);
            assert.equal(init.credentials, 'omit');
            const sample = target.endsWith('/health') ? samples.health : samples[scenario];
            return Response.json(sample.body, { status: sample.status });
          },
        };
        assert.equal(samples[scenario].status, status);
        assert.deepEqual(Object.keys(samples[scenario].body).sort(), ['model', 'status']);
        const result = await extension.runProtectionDiagnostics(
          { tabId: 7, windowId: 2, origin: 'https://contract.invalid' }, io, new AbortController().signal);
        assert.equal(result.liveness, 'healthy');
        assert.equal(result.model, expected);
        assert.deepEqual(calls, [
          ['http://127.0.0.1:8000/api/v1/health', 'GET'],
          ['http://127.0.0.1:8000/api/v1/readiness', 'GET'],
        ]);
      });
    }
  });