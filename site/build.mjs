// Builds the static site into dist/. Every number comes from
// ../leaderboard/board.json, which `ripplebench leaderboard` writes together
// with LEADERBOARD.md. To preview another board: node build.mjs path/to/board.json
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const board = JSON.parse(readFileSync(process.argv[2] ?? join(here, '..', 'leaderboard', 'board.json'), 'utf8'));
const out = join(here, 'dist');

const SPLITS = { mini: 'Short set', dev: 'Development set', test: 'Test set', handwritten: 'Hand-written set', long: 'Long histories', all: 'Short histories' };
const FAMILIES = ['direct', 'ripple', 'invalidated', 'stable', 'reversal'];

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const has = (v) => typeof v === 'number';
// The nudge rounds halves up, as LEADERBOARD.md does.
const pct = (v) => (has(v) ? (v * 100 + 1e-9).toFixed(1) : '–');
const count = (n) => Number(n).toLocaleString('en-US');
const seconds = (v) => (!has(v) ? '–' : v < 0.1 ? 'under 0.1 s' : v < 10 ? `${v.toFixed(1)} s` : `${Math.round(v)} s`);
const dollars = (v) => (!has(v) ? '–' : v > 0 && v < 0.01 ? 'under $0.01' : `$${v.toFixed(2)}`);
const model = (reader) => esc(String(reader).split(/[/:]/).pop());
const small = (...lines) => lines.filter(Boolean).map((l) => `<small>${l}</small>`).join('');
const range = (e) => (e.ci95 ? `${pct(e.ci95[0])} to ${pct(e.ci95[1])}` : '');
const splitName = (s) => esc(SPLITS[s] ?? s);
const label = (e, ...notes) => `<th scope="row">${esc(e.name)}${small(e.variant && (e.variant.includes('pipeline=chunks') ? 'Vector search only' : esc(e.variant)), ...notes)}</th>`;

const line = (text, value, note) => `<p class="ceiling"><span>${text}${small(note)}</span><b>${value}</b></p>`;
const note = (text) => `<p class="note">${text}</p>`;

// groups: [[heading, rows of ready-made cells]], each group under its own heading row.
function table(heads, groups, name, style) {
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

function ceiling(e, field, extra) {
  if (!e) return '';
  if (e.cannot_run) return line('Ceiling: the whole conversation', 'Can’t run', 'Longer than the memory budget');
  return line('Ceiling: the whole conversation', pct(e[field]), extra(e));
}

const score = (e) => `<td class="score${e.rank === 1 ? ' top' : ''}"><span>${pct(e.score)}</span>${small(range(e))}</td>${FAMILIES.map((k) => `<td>${pct(e.families?.[k])}</td>`).join('')}`;
const reference = (text, value) => `<th scope="row">${text}</th><td class="score"><span>${pct(value)}</span></td>${FAMILIES.map(() => '<td>–</td>').join('')}`;

// One track: every product that answered the same questions with the same reader.
function scores(t) {
  const heads = ['Memory', 'RippleScore', 'Changed', 'Follows', 'Now unknown', 'Unrelated', 'Called off'];
  const plain = [
    ...t.methods.map((e) => label(e) + score(e)),
    reference('Recalls all, infers nothing', t.references['root-only']),
    reference('Always says “unknown”', t.references['always-unknown']),
  ];
  const clear = t.comparisons.filter((c) => c.separable).length;
  const reading = t.ranked
    ? `Products share a rank when the data can’t tell them apart${t.comparisons.length ? `: ${clear} of ${t.comparisons.length} pairs have a clear winner` : ''}.`
    : 'Not a ranking: these conversations fit in the memory budget whole, so a memory can hand back everything.';
  return `<p class="note">${count(t.n_probes)} questions across ${count(t.n_scenarios)} stories, answered by ${model(t.reader)}.</p>
      ${ceiling(t.ceiling, 'score', range)}
      ${table(t.ranked ? ['Rank', ...heads] : heads, [
        ['Memory products', t.products.map((e) => `${t.ranked ? `<td>${e.rank}</td>` : ''}${label(e)}${score(e)}`)],
        ['For comparison', plain.map((cells) => (t.ranked ? `<td></td>${cells}` : cells))],
      ], 'Scores', t.ranked ? 'scores ranked' : 'scores')}
      ${note(`Out of 100, with the 95% range below. ${reading}`)}
      <h4>Cost and speed</h4>
      ${table(['Memory', 'Shown to the model', 'Search', 'Storing a story', 'AI cost per story'], [['', t.products.map((e) => `${label(e)}<td>${has(e.effort.context_tokens_median) ? `${count(e.effort.context_tokens_median)} tokens` : '–'}</td><td>${seconds(e.effort.search_s_median)}</td><td>${seconds(e.effort.ingest_s_median)}</td><td>${dollars(e.cost_usd_per_scenario)}</td>`)]], 'Cost and speed')}
      ${note('Typical (median) values. Cost is what the memory product spends on its own AI calls; a dash means it wasn’t reported.')}`;
}

function earlierRuns(runs) {
  return `${table(['Memory', 'RippleScore', 'Questions', 'Blank answers'], [['', runs.map((e) => `${label(e, e.dataset_version !== board.dataset_version && `Dataset v${esc(e.dataset_version)}`)}<td class="score"><span>${pct(e.score)}</span>${small(range(e))}</td><td>${count(e.n_probes)}</td><td>${count(e.blank_answers ?? 0)}</td>`)]], 'Earlier runs')}
      ${note('These can’t be compared with a ranking. They use short conversations that fit in the memory budget whole, and a blank answer counts as a miss even though the reading model failed, not the memory.')}`;
}

function retrieved(t) {
  const { n_probes, n_scenarios, tokens_median, ranked } = board.splits[t.split];
  const length = `about ${count(Math.round(tokens_median / 100) * 100)}`;
  const fits = ranked ? `A history here is ${length}, so it can’t come back whole.` : `A history here is ${length}, so all of it can come back.`;
  return `${ceiling(t.ceiling, 'evidence_recall', (e) => `Also brings back an old fact ${pct(e.stale_contamination)}% of the time`)}
      ${table(['Memory', 'Finds the current fact', 'Brings back an old one'], [['', t.entries.filter((e) => e.system !== 'null').map((e) => `${label(e)}<td>${pct(e.evidence_recall)}</td><td>${pct(e.stale_contamination)}</td>`)]], `What gets retrieved, ${splitName(t.split)}`, 'narrow')}
      ${note(`Percent of the questions each one applies to, with no AI model answering. For old facts, lower is better. ${count(n_probes)} questions across ${count(n_scenarios)} stories. Each memory may return up to ${count(board.memory_budget)} tokens. ${fits}`)}`;
}

// Every results table is one panel, and the picker shows one at a time.
const tracks = board.tracks.filter((t) => t.products.length);
const earlier = board.not_compared.filter((e) => has(e.score) && e.type !== 'method');
const panels = [
  ...(tracks.some((t) => t.ranked) ? [] : [{
    id: 'ranking', tab: 'Ranking', title: 'Ranking on long histories',
    body: '<p class="pending">No product is ranked yet. A ranking needs a complete run on the long histories, where the conversation is too big to hand back whole.</p>',
  }]),
  ...tracks.map((t) => {
    const shared = tracks.filter((o) => o.split === t.split).length > 1; // the same questions with another reader
    const name = t.ranked ? 'Ranking' : splitName(t.split);
    return {
      id: [t.ranked ? 'ranking' : t.split, shared && model(t.reader).replace(/[^\w-]+/g, '-')].filter(Boolean).join('-'),
      tab: shared ? `${name}, ${model(t.reader)}` : name,
      title: t.ranked ? `Ranking on ${splitName(t.split).toLowerCase()}` : `${name}, not ranked`,
      body: scores(t),
    };
  }),
  ...(earlier.length ? [{ id: 'earlier-runs', tab: 'Earlier runs', title: 'Earlier runs, not ranked', body: earlierRuns(earlier) }] : []),
  ...board.retrieval.map((t) => {
    const name = { long: 'long', all: 'short' }[t.split] ?? t.split;
    return { id: `retrieval-${name}`, tab: `Retrieval, ${name}`, title: `What gets retrieved from ${splitName(t.split).toLowerCase()}`, body: retrieved(t) };
  }),
];

// Share images need a full URL. Vercel provides the production host at build time.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL;

const values = {
  ORIGIN: host ? `https://${host}` : '',
  QUESTIONS: count(board.splits.long.n_probes),
  SCENARIOS: count(board.splits.long.n_scenarios),
  PICKER: panels.map((p) => `<a href="#${p.id}" id="tab-${p.id}">${p.tab}</a>`).join('\n        '),
  PANELS: panels.map((p) => `<section class="panel" id="${p.id}" aria-labelledby="tab-${p.id}">
      <h3>${p.title}</h3>
      ${p.body}
      </section>`).join('\n      '),
};
const html = readFileSync(join(here, 'index.html'), 'utf8').replace(/\{\{(\w+)\}\}/g, (_, k) => {
  if (!(k in values)) throw new Error(`Unknown placeholder ${k}`);
  return values[k];
});

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync(join(here, 'public'), out, { recursive: true });
for (const f of ['style.css', 'sprites.js', 'field.js', 'main.js']) cpSync(join(here, f), join(out, f));
writeFileSync(join(out, 'index.html'), html);
console.log(`Built the site: ${panels.map((p) => p.tab).join(' · ')}`);
