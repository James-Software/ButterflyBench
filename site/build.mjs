// Builds the static site into dist/. The results tables come straight from
// ../leaderboard/runs/*/summary.json, so a new benchmark run updates the page.
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const runsDir = join(here, '..', 'leaderboard', 'runs');
const out = join(here, 'dist');

const NAMES = {
  cognee: 'Cognee', mem0: 'Mem0', zep: 'Zep', letta: 'Letta',
  bm25: 'Keyword search', recency: 'Last 8 turns',
  'full-context': 'Whole conversation', null: 'No memory',
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const pct = (v) => (typeof v === 'number' ? (v * 100).toFixed(1) : '–');
const count = (n) => Number(n).toLocaleString('en-US');
const name = (r) => esc(NAMES[r.system] ?? r.system);
const model = (r) => esc(String(r.reader ?? '').split(/[/:]/).pop());

const runs = readdirSync(runsDir)
  .map((d) => join(runsDir, d, 'summary.json'))
  .filter(existsSync)
  .map((f) => JSON.parse(readFileSync(f, 'utf8')));
if (!runs.length) throw new Error(`No runs found in ${runsDir}`);

const scored = runs
  .filter((r) => typeof r.ripple_score === 'number')
  .sort((a, b) => b.ripple_score - a.ripple_score);

const FAMILIES = ['direct', 'ripple', 'invalidated', 'stable', 'reversal'];
const scoreRows = scored.map((r) => {
  const ci = r.ripple_score_ci95;
  const range = ci ? `<small>${pct(ci[0])} to ${pct(ci[1])}</small>` : '';
  return `<tr>
            <th scope="row">${name(r)}${model(r) ? `<small>${model(r)}</small>` : ''}<small>${count(r.n_probes)} questions</small></th>
            <td class="score"><span>${pct(r.ripple_score)}</span>${range}</td>
            ${FAMILIES.map((k) => `<td>${pct(r.family_scores?.[k])}</td>`).join('')}
          </tr>`;
}).join('\n          ');

const retrieval = runs
  .filter((r) => r.split === 'all' && typeof r.ripple_score !== 'number' && r.system !== 'null')
  .sort((a, b) => b.overall.evidence_recall - a.overall.evidence_recall);
const retrievalRows = retrieval.map((r) => `<tr>
            <th scope="row">${name(r)}</th>
            <td>${pct(r.overall.evidence_recall)}</td>
            <td>${pct(r.overall.stale_contamination)}</td>
          </tr>`).join('\n          ');

// Share images need a full URL. Vercel provides the production host at build time.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;

const values = {
  ORIGIN: host ? `https://${host}` : '',
  SCORE_ROWS: scoreRows,
  RETRIEVAL_ROWS: retrievalRows,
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
console.log(`Built ${scored.length} scored and ${retrieval.length} retrieval rows from ${runs.length} runs.`);
