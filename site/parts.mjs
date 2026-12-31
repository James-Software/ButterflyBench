// What every page is made of: the board, number formats, tables, and the frame around a page.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const here = dirname(fileURLToPath(import.meta.url));
export const board = JSON.parse(readFileSync(process.argv[2] ?? join(here, '..', 'leaderboard', 'board.json'), 'utf8'));

export const SPLITS = { mini: 'Short set', dev: 'Development set', test: 'Test set', handwritten: 'LLM-generated set', long: 'Long histories', tiebreak: 'Tiebreaker', all: 'Short histories' };
export const FAMILIES = ['direct', 'ripple', 'invalidated', 'stable', 'reversal'];
export const FAMILY_NAMES = { direct: 'Changed', ripple: 'Follows', invalidated: 'Now unknown', stable: 'Unrelated', reversal: 'Called off' };

export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
export const has = (v) => typeof v === 'number';
// The nudge rounds halves up, as LEADERBOARD.md does.
export const pct = (v) => (has(v) ? (v * 100 + 1e-9).toFixed(1) : '–');
export const count = (n) => Number(n).toLocaleString('en-US');
export const seconds = (v) => (!has(v) ? '–' : v < 0.1 ? 'under 0.1 s' : v < 10 ? `${v.toFixed(1)} s` : v < 120 ? `${Math.round(v)} s` : `${Math.round(v / 60)} min`);
export const dollars = (v) => (!has(v) ? '–' : v === 0 ? '$0' : v < 0.01 ? 'under $0.01' : `$${v.toFixed(2)}`);
export const millions = (v) => (!has(v) ? '–' : v >= 1e5 ? `${(v / 1e6).toFixed(1)} million` : count(v));
export const model = (reader) => esc(String(reader).split(/[/:]/).pop());
export const small = (...lines) => lines.filter(Boolean).map((l) => `<small>${l}</small>`).join('');
export const range = (e) => (e.ci95 ? `${pct(e.ci95[0])} to ${pct(e.ci95[1])}` : '');

// A name with an info mark after it, which stays on the line of the last word. info.js opens the
// box on hover and focus. The box goes outside the table, so it isn't read out as part of the row.
export const withInfo = (name, { id, about }) => {
  const words = esc(name).split(' '), last = words.pop();
  return `${words.join(' ')} <span class="keep">${last}<button type="button" class="info" popovertarget="${id}" aria-label="${about}" aria-describedby="${id}">i</button></span>`;
};
export const infoBox = (id, html) => `<div class="info-box" id="${id}" popover role="tooltip">${html}</div>`;

// Where each memory product lives, and its own logo when it publishes one.
const PRODUCTS = JSON.parse(readFileSync(join(here, 'products.json'), 'utf8'));
function title(e) {
  const p = PRODUCTS[e.system];
  if (!p) return e.info ? withInfo(e.name, e.info) : esc(e.name);
  const logo = p.logo ? `<img src="/logos/${p.logo}" alt="" width="20" height="20">` : '';
  return `${logo}<a href="${p.url}">${esc(e.name)}</a>`;
}
export const label = (e, ...notes) => `<th scope="row"${PRODUCTS[e.system] ? ' class="product"' : ''}>${title(e)}${small(e.variant && (e.variant.includes('pipeline=chunks') ? 'Vector search only' : esc(e.variant)), ...notes)}</th>`;

export const note = (text) => `<p class="note">${text}</p>`;

// groups: [[heading, rows of ready-made cells]], each group under its own heading row.
export function table(heads, groups, name, style) {
  return `<div class="scroll" tabindex="0" role="region" aria-label="${name}">
        <table${style ? ` class="${style}"` : ''}>
          <thead><tr>${heads.map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead>
          ${groups.filter(([, rows]) => rows.length).map(([heading, rows]) => `<tbody>
            ${heading ? `<tr class="group"><th scope="rowgroup" colspan="${heads.length}">${heading}</th></tr>` : ''}
            ${rows.map((cells) => `<tr>${cells}</tr>`).join('\n            ')}
          </tbody>`).join('\n          ')}
        </table>
      </div>`;
}

// Links that swap the panels below them once picker.js runs. panels: [{ id, tab, title, body }]
export const picker = (name, panels) => `<nav class="picker" aria-label="${name}">
        ${panels.map((p) => `<a href="#${p.id}" id="tab-${p.id}">${p.tab}</a>`).join('\n        ')}
      </nav>
      <div class="panels">
      ${panels.map((p) => `<section class="panel" id="${p.id}" aria-labelledby="tab-${p.id}">
      <h3>${p.title}</h3>
      ${p.body}
      </section>`).join('\n      ')}
      </div>`;

export const ORIGIN = 'https://butterflybenchmark.com';

const PAGES = [['/dataset', 'Dataset'], ['/scoring', 'How it’s scored']];
const link = (page) => ([href, text]) => `<a href="${href}"${href === page ? ' aria-current="page"' : ''}>${text}</a>`;

// The parts of a page that are the same everywhere.
export const frame = ({ page, title, description, script, entity }) => ({
  HEAD: `<meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${esc(title)}</title>
  <link rel="canonical" href="${ORIGIN}${page}">
  <link rel="alternate" type="text/plain" href="/llms.txt" title="ButterflyBench guide for AI assistants">
  <meta name="robots" content="max-image-preview:large">
  <meta name="description" content="${esc(description)}">
  <meta name="color-scheme" content="only light">
  <meta name="theme-color" content="#e4f4e2">
  <meta property="og:title" content="${esc(title)}">
  <meta property="og:description" content="${esc(description)}">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="ButterflyBench">
  <meta property="og:url" content="${ORIGIN}${page}">
  <meta property="og:image" content="${ORIGIN}/og.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="ButterflyBench">
  <meta name="twitter:image" content="${ORIGIN}/og.png">
  <meta name="twitter:card" content="summary_large_image">
  <script type="application/ld+json">${JSON.stringify({
    '@context': 'https://schema.org',
    '@type': 'WebPage',
    url: ORIGIN + page,
    name: title,
    description,
    inLanguage: 'en',
    isPartOf: { '@type': 'WebSite', '@id': ORIGIN + '/#website', name: 'ButterflyBench', url: ORIGIN + '/' },
    mainEntity: entity,
  }).replaceAll('<', '\\u003c')}</script>
  <link rel="icon" href="/icon.svg" type="image/svg+xml">
  <link rel="preload" href="/instrument-sans.woff2" as="font" type="font/woff2" crossorigin>
  ${['scene', 'field', 'sprites', 'wings', script === 'main' ? 'info' : 'picker'].map((f) => `<link rel="modulepreload" href="/${f}.js">`).join('\n  ')}
  <link rel="stylesheet" href="/style.css">
  <script type="module" src="/${script}.js"></script>`,
  CORNERS: `<nav class="corners" aria-label="Pages">${PAGES.map(link(page)).join('')}</nav>`,
  FOOTER: `<footer>
      ${[['/', 'Results'], ...PAGES, ['https://github.com/James-Software/ButterflyBench', 'GitHub']].map(link(page)).join('\n      ')}
    </footer>`,
});
