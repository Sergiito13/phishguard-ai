import { expect, test } from 'bun:test';
import { createInstance } from 'i18next';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { I18nextProvider } from 'react-i18next';
import Report from '../src/components/Report';
import es from '../src/i18n/locales/es.json';
import en from '../src/i18n/locales/en.json';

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
    expect(html).toContain('verdict-card--neutral');
    expect(html).toContain('classification-badge--neutral');
    expect(html).not.toContain('classification-badge--success');
    expect(html).toContain(catalog.report.status.notFlaggedText);
    expect(html).toContain('>' + score + '</strong>');
    expect(html).not.toContain('>42%</strong>');
    expect(render('not_flagged', 'api', true)).toMatch(/>42\s*%<\/strong>/);
  });

  test(language + ': flagged shows safe advice and no link to the destination', () => {
    const html = render('potential_phishing');
    expect(html).toContain('verdict-card--danger');
    expect(html).toContain(catalog.report.status.phishingText);
    expect(html).not.toContain('href="https://service.invalid');
  });

  test(language + ': preview has no score, meter, or verdict', () => {
    const html = render('not_analyzed', 'preview');
    expect(html).toContain(catalog.report.status.pendingTitle);
    expect(html).not.toContain('score-meter');
    expect(html).not.toContain('verdict-card--danger');
  });
}
