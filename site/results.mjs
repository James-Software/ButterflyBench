// The results on the front page. Every number comes from leaderboard/board.json.
import { board, ceiling, count, dollars, esc, FAMILIES, FAMILY_NAMES, has, infoBox, label, millions, model, note, pct, picker, range, seconds, small, splitName, table } from './parts.mjs';

const RULES = { 'cautious-guesser': 'Calls anything affected unknown', 'root-only': 'Recalls all, infers nothing', 'always-unknown': 'Always says “unknown”' };

// What the product's own AI calls cost.
const cost = (e) => `<td>${dollars(e.ai_use?.cost_usd)}${small(has(e.ai_use?.cost_usd) && e.type === 'hosted' && 'Its own price')}</td>`;
const score = (e) => `<td class="score${e.rank === 1 ? ' top' : ''}"><span>${pct(e.score)}</span>${small(range(e))}</td>${cost(e)}${FAMILIES.map((k) => `<td>${pct(e.families?.[k])}</td>`).join('')}`;
const reference = (text, value) => `<th scope="row">${text}</th><td class="score"><span>${pct(value)}</span></td><td>–</td>${FAMILIES.map(() => '<td>–</td>').join('')}`;

// Which version was tested, and how often.
const ran = (e) => {
  const version = Object.values(e.versions ?? {})[0]?.replace(/git\.(\w{7})\w*/, '$1');
  return [version && `Version ${esc(version)}`, e.runs?.length > 1 && `${e.runs.length} runs`].filter(Boolean).join(', ');
};

const names = new Intl.ListFormat('en');

// How the products do against searching the conversation itself.
function againstSearch(t) {
  if (!t.against_search?.length) return '';
  const pick = (test) => t.against_search.filter(test).map((c) => esc(c.a));
  const above = pick((c) => c.separable && c.difference > 0);
  const level = pick((c) => !c.separable);
  const below = pick((c) => c.separable && c.difference < 0);
  return note([
    `“${esc(t.against_search[0].b)}” isn’t a memory product. It finds the original chats closest to the question, and makes no AI calls of its own.`,
    above.length ? `Clearly better than it: ${names.format(above)}.` : 'No memory here is clearly better than it.',
    level.length && `Too close to call: ${names.format(level)}.`,
    below.length && `Clearly worse: ${names.format(below)}.`,
    `These conversations are short, about ${count(Math.round(t.tokens_median / 100) * 100)} tokens, so this may not hold for longer ones.`,
  ].filter(Boolean).join(' '));
}

// Why plain search does well on the ranked questions, for the info mark beside its name.
const search = (t) => t.ranked && t.methods.find((e) => e.system === 'vector' && has(e.effort?.context_share_median) && has(e.evidence_recall));
const searchId = (t) => `why-search-${t.split}-${model(t.reader).replace(/[^\w-]+/g, '-')}`;
const whole = (share) => `${Math.round(share * 100)}%`;
const whySearch = (t, e) => infoBox(searchId(t), 'Why does plain search do so well?', [
  `The conversations are short. It can show about ${whole(e.effort.context_share_median)} of one for each question, and what it shows has the current fact ${whole(e.evidence_recall)} of the time.`,
  'It keeps the original words and dates, so nothing is lost by rewriting chats as notes.',
  'The AI that answers can work out what a change means from the original chats.',
], 'Longer conversations should be harder for it. This benchmark doesn’t test those.');

// What the tiebreaker says about the products that share first place in the ranking.
function tiebreaker(t) {
  const after = board.tracks.find((o) => o.split === 'tiebreak' && o.reader === t.reader);
  const tied = t.products.filter((e) => e.rank === 1);
  if (t.split !== 'long' || !after || tied.length < 2 || !tied.every((e) => after.products.some((o) => o.system === e.system))) return '';
  const at = (test) => names.format(after.products.filter(test).map((e) => esc(e.name)));
  const first = after.products.filter((e) => e.rank === 1);
  return note(`${names.format(tied.map((e) => esc(e.name)))} share first place here. On ${count(after.n_scenarios)} new stories, ${first.length === 1 ? `${at((e) => e.rank === 1)} came out clearly ahead of ${at((e) => e.rank !== 1)}` : `${at((e) => e.rank === 1)} were still too close to call`}. See the Tiebreaker tab.`);
}

// One track: every product that answered the same questions with the same reader.
function scores(t) {
  const heads = ['Memory', 'ButterflyScore', 'AI cost', ...Object.values(FAMILY_NAMES)];
  const explained = search(t);
  const plain = [
    ...t.methods.map((e) => label(e === explained ? { ...e, info: { id: searchId(t), about: 'Why plain search scores so well' } } : e) + score(e)),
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
      ${explained ? whySearch(t, explained) : ''}
      ${note(`Scores are out of 100, with the 95% range below. ${reading}`)}
      ${tiebreaker(t)}
      ${againstSearch(t)}
      ${note(`AI cost is what a memory spends on its own AI calls per ${count(board.per_sessions)} chats of about ${t.words_per_session} words. It isn’t part of the score. Self-hosted memories all use the same AI, ${model(board.memory_llm)}, at the same price and its default thinking level, ${esc(board.memory_thinking)}.${t.reader === board.memory_llm ? ' It answers the questions too, at the same level.' : ''}${t.products.some((e) => e.type === 'hosted') ? ' A hosted one picks its own AI and price.' : ''}`)}
      <h4>Speed and tokens</h4>
      ${table(['Memory', 'Shown to the model', 'Search', 'Storing a story', 'Tokens read', 'Tokens written'], [['', t.products.map((e) => `${label(e, e.machine && `Ran on ${esc(e.machine)}`)}<td>${has(e.effort.context_tokens_median) ? `${count(e.effort.context_tokens_median)} tokens` : '–'}</td><td>${seconds(e.effort.search_s_median)}</td><td>${seconds(e.effort.ingest_s_median)}</td><td>${millions(e.ai_use?.tokens_read)}${small(e.ai_use?.n_scenarios < t.n_scenarios && `From ${count(e.ai_use.n_scenarios)} stories`)}</td><td>${millions(e.ai_use?.tokens_written)}</td>`)]], 'Speed and tokens')}
      ${note(`Times are typical (median) values${t.products.some((e) => e.machine) ? ', and also depend on the machine: memories ran on GitHub’s unless it says otherwise' : ''}. Tokens are what a memory’s own AI reads and writes per ${count(board.per_sessions)} chats, thinking included, so you can estimate the cost with another AI. Part of what’s read is repeated text, which many AI hosts sell for less.${t.products.some((e) => e.ai_use?.n_scenarios < t.n_scenarios) ? ' Cost and tokens leave out stories whose run was interrupted.' : ''} A dash means it wasn’t reported.`)}`;
}

function earlierRuns(runs) {
  return `${table(['Memory', 'ButterflyScore', 'Questions', 'Blank answers'], [['', runs.map((e) => `${label(e, e.dataset_version !== board.dataset_version && `Dataset v${esc(e.dataset_version)}`)}<td class="score"><span>${pct(e.score)}</span>${small(range(e))}</td><td>${count(e.n_probes)}</td><td>${count(e.blank_answers ?? 0)}</td>`)]], 'Earlier runs')}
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
    const main = t.ranked && t.split === 'long';
    const name = main ? 'Ranking' : splitName(t.split);
    return {
      id: [main ? 'ranking' : t.split, shared && model(t.reader).replace(/[^\w-]+/g, '-')].filter(Boolean).join('-'),
      tab: shared ? `${name}, ${model(t.reader)}` : name,
      title: main ? `Ranking on ${splitName(t.split).toLowerCase()}` : t.ranked ? name : `${name}, not ranked`,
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
