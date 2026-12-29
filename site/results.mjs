// The results on the front page. Every number comes from leaderboard/board.json.
import { board, ceiling, count, dollars, esc, FAMILIES, FAMILY_NAMES, has, label, model, note, pct, picker, range, seconds, small, splitName, table } from './parts.mjs';

const RULES = { 'cautious-guesser': 'Calls anything affected unknown', 'root-only': 'Recalls all, infers nothing', 'always-unknown': 'Always says “unknown”' };

const score = (e) => `<td class="score${e.rank === 1 ? ' top' : ''}"><span>${pct(e.score)}</span>${small(range(e))}</td>${FAMILIES.map((k) => `<td>${pct(e.families?.[k])}</td>`).join('')}`;
const reference = (text, value) => `<th scope="row">${text}</th><td class="score"><span>${pct(value)}</span></td>${FAMILIES.map(() => '<td>–</td>').join('')}`;

// Which version was tested, and how often.
const ran = (e) => {
  const version = Object.values(e.versions ?? {})[0]?.replace(/git\.(\w{7})\w*/, '$1');
  return [version && `Version ${esc(version)}`, e.runs?.length > 1 && `${e.runs.length} runs`].filter(Boolean).join(', ');
};

// One track: every product that answered the same questions with the same reader.
function scores(t) {
  const heads = ['Memory', 'RippleScore', ...Object.values(FAMILY_NAMES)];
  const plain = [
    ...t.methods.map((e) => label(e) + score(e)),
    ...Object.entries(RULES).map(([key, text]) => reference(text, t.references[key])),
  ];
  const clear = t.comparisons.filter((c) => c.separable).length;
  const reading = t.ranked && t.products.length === 1
    ? 'Only one product has a complete run, so there’s nothing to rank it against yet.'
    : t.ranked
    ? `Products share a rank when the data can’t tell them apart${t.comparisons.length ? `: ${clear} of ${t.comparisons.length} pairs have a clear winner` : ''}.`
    : 'Not a ranking: these conversations fit in the memory budget whole, so a memory can hand back everything.';
  return `<p class="note">${count(t.n_probes)} questions across ${count(t.n_scenarios)} stories, answered by ${model(t.reader)}.</p>
      ${ceiling(t.ceiling, 'score', range)}
      ${table(t.ranked ? ['Rank', ...heads] : heads, [
        ['Memory products', t.products.map((e) => `${t.ranked ? `<td>${e.rank ?? '–'}</td>` : ''}${label(e, ran(e))}${score(e)}`)],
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

export const values = {
  QUESTIONS: count(board.splits.long.n_probes),
  SCENARIOS: count(board.splits.long.n_scenarios),
  RESULTS: picker('Results tables', panels),
};
