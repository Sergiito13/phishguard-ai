import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { createInstance } from 'i18next';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { I18nextProvider } from 'react-i18next';
const vite = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  server: { middlewareMode: true, watch: null, ws: false },
});
after(() => vite.close());
const { default: Report } = await vite.ssrLoadModule('/src/components/Report.tsx');
import es from '../src/i18n/locales/es.json' with { type: 'json' };
import en from '../src/i18n/locales/en.json' with { type: 'json' };

for (const [language, catalog, score] of [['es', es, '0,42 / 1'], ['en', en, '0.42 / 1']]) {
  const i18n = createInstance();
  await i18n.init({ lng: language, resources: { [language]: { translation: catalog } } });

  function render(classification, origin = 'api', calibrated = false) {
    return renderToStaticMarkup(createElement(I18nextProvider, { i18n },
      createElement(Report, { onBack() {}, result: {
        url: 'https://service.invalid/fixture', classification, origin, calibrated,
        phishingScore: origin === 'preview' ? null : 0.42, threshold: 0.5,
        modelVersion: 'synthetic-only', analyzedAt: new Date(0), signals: [], contributions: [],
      } })));
  }

  test(language + ': unflagged is neutral and the raw score is not a percent', () => {
    const html = render('not_flagged');
    assert.ok(html.includes('verdict-card--neutral'));
    assert.ok(html.includes('classification-badge--neutral'));
    assert.ok(!html.includes('classification-badge--success'));
    assert.ok(html.includes(catalog.report.status.notFlaggedText));
    assert.ok(html.includes('>' + score + '</strong>'));
    assert.ok(!html.includes('>42%</strong>'));
    assert.match(render('not_flagged', 'api', true), />42\s*%<\/strong>/);
  });

  test(language + ': flagged shows safe advice and no link to the destination', () => {
    const html = render('potential_phishing');
    assert.ok(html.includes('verdict-card--danger'));
    assert.ok(html.includes(catalog.report.status.phishingText));
    assert.ok(!html.includes('href="https://service.invalid'));
  });

  test(language + ': preview has no score, meter, or verdict', () => {
    const html = render('not_analyzed', 'preview');
    assert.ok(html.includes(catalog.report.status.pendingTitle));
    assert.ok(!html.includes('score-meter'));
    assert.ok(!html.includes('verdict-card--danger'));
  });
}
