// The ranking on the front page. Every number comes from leaderboard/board.json.
import { board, count, dollars, esc, FAMILIES, FAMILY_NAMES, has, infoBox, label, millions, model, note, pct, range, seconds, small, table } from './parts.mjs';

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

// How the products do against searching the conversation itself, each on the stories its score comes from.
function againstSearch(ranked) {
  const found = ranked.map((e) => e.track.against_search.find((c) => c.a === e.name)).filter(Boolean);
  if (!found.length) return '';
  const pick = (test) => found.filter(test).map((c) => esc(c.a));
  const above = pick((c) => c.separable && c.difference > 0);
  const level = pick((c) => !c.separable);
  const below = pick((c) => c.separable && c.difference < 0);
  return note([
    `“${esc(found[0].b)}” isn’t a memory product. It finds the original chats closest to the question, and makes no AI calls of its own.`,
    above.length ? `Clearly better than it: ${names.format(above)}.` : 'No memory here is clearly better than it.',
    level.length && `Too close to call: ${names.format(level)}.`,
    below.length && `Clearly worse: ${names.format(below)}.`,
    `These conversations are short, about ${count(Math.round(ranked[0].track.tokens_median / 100) * 100)} tokens, so this may not hold for longer ones.`,
  ].filter(Boolean).join(' '));
}

// Why plain search does well on the ranked questions, for the info mark beside its name.
const SEARCH_BOX = 'why-search';
const whole = (share) => `${Math.round(share * 100)}%`;
const whySearch = (e) => infoBox(SEARCH_BOX, 'Why does plain search do so well?', [
  `The conversations are short. It can show about ${whole(e.effort.context_share_median)} of one for each question, and what it shows has the current fact ${whole(e.evidence_recall)} of the time.`,
  'It keeps the original words and dates, so nothing is lost by rewriting chats as notes.',
  'The AI that answers can work out what a change means from the original chats.',
], 'Longer conversations should be harder for it. This benchmark doesn’t test those.');

const heads = ['Memory', 'ButterflyScore', 'AI cost', ...Object.values(FAMILY_NAMES)];
const stories = (t) => `${count(t.n_scenarios)} stories`;

// Products that were too close to call on the first stories were asked again on new ones, and
// show that result. board.ranking says which stories each product's score comes from.
function ranking() {
  const track = (split) => board.tracks.find((t) => t.split === split && t.reader === board.memory_llm);
  const main = track('long'), again = track('tiebreak');
  const ranked = board.ranking.map((r) => {
    const t = track(r.split);
    return { ...t.products.find((e) => e.run_id === r.run_id), rank: r.rank, track: t };
  });
  const on = (t) => ranked.filter((e) => e.track === t);
  const retested = again ? on(again) : [];
  const row = (e) => `<td>${e.rank}</td>${label(e, ran(e))}${score(e)}`;

  // Plain methods, each on the most stories it was tried on.
  const methods = [again, main].filter(Boolean).flatMap((t) => t.methods.map((e) => ({ ...e, track: t })))
    .filter((e, i, all) => all.findIndex((o) => o.system === e.system) === i);
  const search = methods.find((e) => e.system === 'vector' && has(e.effort?.context_share_median) && has(e.evidence_recall));
  const plain = [
    ...methods.map((e) => label(e === search ? { ...e, info: { id: SEARCH_BOX, about: 'Why plain search scores so well' } } : e, stories(e.track)) + score(e)),
    ...Object.entries(RULES).map(([key, text]) => reference(text, main.references[key])),
  ];
  const used = [main, ...(retested.length ? [again] : [])];
  const total = (key) => used.reduce((sum, t) => sum + t[key], 0);
  const partly = ranked.some((e) => e.ai_use?.n_scenarios < e.track.n_scenarios);
  const elsewhere = ranked.some((e) => e.machine);

  return {
    questions: total('n_probes'),
    stories: total('n_scenarios'),
    html: `<p class="note">${count(total('n_probes'))} questions across ${count(total('n_scenarios'))} stories, answered by ${model(main.reader)}.</p>
      ${table(['Rank', ...heads], [
        [`Tested again on ${count(again?.n_scenarios ?? 0)} new stories`, retested.map(row)],
        [retested.length ? `Tested on ${stories(main)}` : 'Memory products', on(main).map(row)],
        ['For comparison', plain.map((cells) => `<td></td>${cells}`)],
      ], 'Ranking', 'scores ranked')}
      ${search ? whySearch(search) : ''}
      ${note('Scores are out of 100, with the 95% range below. A rank is one more than the number of products clearly ahead, so products can share one.')}
      ${retested.length ? note(`Every product was tested on the same ${stories(main)}. ${names.format(retested.map((e) => esc(e.name)))} were too close to call, so they were tested again on ${count(again.n_scenarios)} new ones, which decide their order. Compare scores only between products tested on the same stories.`) : ''}
      ${againstSearch(ranked)}
      ${note(`AI cost is what a memory spends on its own AI calls per ${count(board.per_sessions)} chats of about ${main.words_per_session} words. It isn’t part of the score. Self-hosted memories all use the same AI, ${model(board.memory_llm)}, at its default thinking level, ${esc(board.memory_thinking)}. It answers the questions too, at the same level.${ranked.some((e) => e.type === 'hosted') ? ' A hosted one picks its own AI and price.' : ''}`)}
      <h3>Speed and tokens</h3>
      ${table(['Memory', 'Shown to the model', 'Search', 'Storing a story', 'Tokens read', 'Tokens written'], [['', ranked.map((e) => `${label(e, e.machine && `Ran on ${esc(e.machine)}`)}<td>${has(e.effort.context_tokens_median) ? `${count(e.effort.context_tokens_median)} tokens` : '–'}</td><td>${seconds(e.effort.search_s_median)}</td><td>${seconds(e.effort.ingest_s_median)}</td><td>${millions(e.ai_use?.tokens_read)}${small(e.ai_use?.n_scenarios < e.track.n_scenarios && `From ${count(e.ai_use.n_scenarios)} stories`)}</td><td>${millions(e.ai_use?.tokens_written)}</td>`)]], 'Speed and tokens')}
      ${note(`Times are typical (median) values${elsewhere ? ', and also depend on the machine: memories ran on GitHub’s unless it says otherwise' : ''}. Tokens are what a memory’s own AI reads and writes per ${count(board.per_sessions)} chats, thinking included, so you can estimate the cost with another AI. Part of what’s read is repeated text, which many AI hosts sell for less.${partly ? ' Cost and tokens leave out stories whose run was interrupted.' : ''} A dash means it wasn’t reported.`)}`,
  };
}

const { questions, stories: asked, html } = ranking();
export const values = { QUESTIONS: count(questions), SCENARIOS: count(asked), RESULTS: html };
