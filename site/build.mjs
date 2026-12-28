// Builds the static site into dist/. The results tables come straight from
// ../leaderboard/runs/*/summary.json, so a new benchmark run updates the page.
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const runsDir = join(here, '..', 'leaderboard', 'runs');
const out = join(here, 'dist');

const NAMES = {
  cognee: 'Cognee', mem0: 'Mem0', zep: 'Zep', letta: 'Letta', graphiti: 'Graphiti',
  bm25: 'Keyword search', recency: 'Last 8 turns',
  'full-context': 'Whole conversation', null: 'No memory',
};
// Used until a run says so itself with "category" and "ceiling" in summary.json.
const PLAIN_SYSTEMS = new Set(['null', 'recency', 'bm25', 'full-context']);
const PLAIN_CATEGORIES = new Set(['plain', 'baseline', 'generic', 'method', 'normal']);
const TRACKS = { mini: 'Short set', dev: 'Development set', test: 'Test set', long: 'Long histories', all: 'All questions' };

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const pct = (v) => (typeof v === 'number' ? (v * 100).toFixed(1) : '–');
const count = (n) => Number(n).toLocaleString('en-US');
const title = (s) => String(s).replace(/(^|[-_ ])(\w)/g, (_, gap, c) => (gap ? ' ' : '') + c.toUpperCase());
const name = (r) => esc(NAMES[r.system] ?? title(r.system));
const model = (r) => esc(String(r.reader ?? '').split(/[/:]/).pop());
const small = (...lines) => lines.filter(Boolean).map((l) => `<small>${l}</small>`).join('');

const isCeiling = (r) => r.ceiling ?? r.system === 'full-context';
const isPlain = (r) => (r.category ? PLAIN_CATEGORIES.has(String(r.category).toLowerCase()) : PLAIN_SYSTEMS.has(String(r.system)));
const isScored = (r) => typeof r.ripple_score === 'number';
const range = (r) => (r.ripple_score_ci95 ? `${pct(r.ripple_score_ci95[0])} to ${pct(r.ripple_score_ci95[1])}` : '');

const runs = readdirSync(runsDir)
  .map((d) => join(runsDir, d, 'summary.json'))
  .filter(existsSync)
  .map((f) => JSON.parse(readFileSync(f, 'utf8')));
if (!runs.length) throw new Error(`No runs found in ${runsDir}`);

const ceiling = (value, note) => `<p class="ceiling"><span>Ceiling: the whole conversation${note ? `<small>${note}</small>` : ''}</span><b>${value}</b></p>`;

// Products first, then plain methods, each under its own heading row.
function table(rows, heads, cells, label, narrow) {
  const groups = [['Memory products', rows.filter((r) => !isPlain(r))], ['Plain methods', rows.filter(isPlain)]];
  return `<div class="scroll" tabindex="0" role="region" aria-label="${label}">
        <table${narrow ? ' class="narrow"' : ''}>
          <thead><tr>${heads.map((h) => `<th scope="col">${h}</th>`).join('')}</tr></thead>
          ${groups.filter(([, g]) => g.length).map(([g, list]) => `<tbody>
            <tr class="group"><th scope="rowgroup" colspan="${heads.length}">${g}</th></tr>
            ${list.map((r) => `<tr>${cells(r)}</tr>`).join('\n            ')}
          </tbody>`).join('\n          ')}
        </table>
      </div>`;
}

// Scores on different question sets can't be compared, so each set gets its own table.
const FAMILIES = ['direct', 'ripple', 'invalidated', 'stable', 'reversal'];
const splits = [...new Set(runs.filter((r) => isScored(r) && !isCeiling(r)).map((r) => r.split))]
  .sort((a, b) => Object.keys(TRACKS).indexOf(a) - Object.keys(TRACKS).indexOf(b));
const results = splits.map((split) => {
  const here = runs.filter((r) => r.split === split);
  const top = here.filter((r) => isCeiling(r) && isScored(r)).sort((a, b) => b.ripple_score - a.ripple_score)[0];
  const blocked = here.some((r) => isCeiling(r) && !isScored(r) && (r.can_run === false || /can.?t|cannot|too.?long|not.?run/i.test(String(r.status ?? ''))));
  const line = top ? ceiling(pct(top.ripple_score), range(top)) : blocked ? ceiling('Can’t run', 'Too long for the model to read at once') : '';
  const rows = here.filter((r) => isScored(r) && !isCeiling(r)).sort((a, b) => b.ripple_score - a.ripple_score);
  const label = esc(TRACKS[split] ?? title(split));
  return `${splits.length > 1 ? `<h3>${label}</h3>\n      ` : ''}${line}
      ${table(rows, ['Memory', 'RippleScore', 'Changed', 'Follows', 'Now unknown', 'Unrelated', 'Called off'], (r) =>
        `<th scope="row">${name(r)}${small(model(r), `${count(r.n_probes)} questions`)}</th><td class="score"><span>${pct(r.ripple_score)}</span>${small(range(r))}</td>${FAMILIES.map((k) => `<td>${pct(r.family_scores?.[k])}</td>`).join('')}`,
      `Results, ${label}`)}`;
}).join('\n      ');

const found = runs.filter((r) => r.split === 'all' && !isScored(r) && r.system !== 'null' && typeof r.overall?.evidence_recall === 'number');
const foundTop = found.find(isCeiling);
const foundRows = found.filter((r) => !isCeiling(r)).sort((a, b) => b.overall.evidence_recall - a.overall.evidence_recall);
const retrieval = `${foundTop ? ceiling(pct(foundTop.overall.evidence_recall), `Also brings back an old fact ${pct(foundTop.overall.stale_contamination)}% of the time`) : ''}
      ${table(foundRows, ['Memory', 'Finds the current fact', 'Brings back an old one'], (r) =>
        `<th scope="row">${name(r)}${small(r.adapter_options?.pipeline === 'chunks' && 'Vector search only')}</th><td>${pct(r.overall.evidence_recall)}</td><td>${pct(r.overall.stale_contamination)}</td>`,
      'What gets retrieved', true)}`;

// Share images need a full URL. Vercel provides the production host at build time.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;

const values = {
  ORIGIN: host ? `https://${host}` : '',
  RESULTS: results,
  RETRIEVAL: retrieval,
  QUESTIONS: count(Math.max(...runs.map((r) => r.n_probes))),
  SCENARIOS: count(Math.max(...runs.map((r) => r.n_scenarios))),
};
const html = readFileSync(join(here, 'index.html'), 'utf8').replace(/\{\{(\w+)\}\}/g, (_, k) => {
  if (!(k in values)) throw new Error(`Unknown placeholder ${k}`);
  return values[k];
});

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync(join(here, 'public'), out, { recursive: true });
for (const f of ['style.css', 'field.js', 'main.js']) cpSync(join(here, f), join(out, f));
writeFileSync(join(out, 'index.html'), html);
console.log(`Built ${splits.length} results table(s) and ${foundRows.length} retrieval rows from ${runs.length} runs.`);
