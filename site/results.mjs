// The ranking on the front page. Every number comes from leaderboard/board.json.
import { board, count, dollars, esc, FAMILIES, FAMILY_NAMES, has, infoBox, label, millions, model, note, pct, range, seconds, small, table, withInfo } from './parts.mjs';

// What the product's own AI calls cost.
const cost = (e) => `<td>${dollars(e.ai_use?.cost_usd)}${small(has(e.ai_use?.cost_usd) && e.type === 'hosted' && 'Its own price')}</td>`;
const score = (e) => `<td class="score${e.rank === 1 ? ' top' : ''}"><span>${pct(e.score)}</span>${small(range(e))}</td>${cost(e)}${FAMILIES.map((k) => `<td>${pct(e.families?.[k])}</td>`).join('')}`;

// Which version was tested, and how often.
const ran = (e) => {
  const version = Object.values(e.versions ?? {})[0]?.replace(/git\.(\w{7})\w*/, '$1');
  return [version && `Version ${esc(version)}`, e.runs?.length > 1 && `${e.runs.length} runs`].filter(Boolean).join(', ');
};

const names = new Intl.ListFormat('en');

const list = (es) => names.format(es.map((e) => esc(e.name)));
const place = (n) => `${n}${{ one: 'st', two: 'nd', few: 'rd', other: 'th' }[new Intl.PluralRules('en', { type: 'ordinal' }).select(n)]}`;
const stories = (t) => `${count(t.n_scenarios)} stories`;

// Plain methods under names a visitor can follow.
const METHODS = { vector: ['Plain search', 'By meaning'], bm25: ['Keyword search', 'By matching words'] };

// How the products do against searching the conversation itself, each on the stories its score comes from.
function againstSearch(ranked) {
  const found = ranked.map((e) => ({ ...e.track.against_search.find((c) => c.a === e.name), name: e.name })).filter((c) => has(c.difference));
  if (!found.length) return '';
  const above = found.filter((c) => c.separable && c.difference > 0), level = found.filter((c) => !c.separable), below = found.filter((c) => c.separable && c.difference < 0);
  return note([
    'Plain search isn’t a memory product. It only finds the old chats closest to the question.',
    above.length ? `Clearly better than it: ${list(above)}.` : 'No memory here is clearly better than it.',
    level.length && `Too close to call: ${list(level)}.`,
    below.length && `Clearly worse: ${list(below)}.`,
  ].filter(Boolean).join(' '));
}

// Why a place can be skipped: a product is only behind the ones that are clearly ahead of it.
function skipped(ranked) {
  const e = ranked.find((x) => ranked.filter((o) => o.rank < x.rank).length > x.rank - 1);
  if (!e) return '';
  const before = ranked.filter((o) => o.rank < e.rank);
  const beats = (o) => e.track.comparisons.some((c) => c.separable && (c.difference > 0 ? c.a === o.name && c.b === e.name : c.b === o.name && c.a === e.name));
  return ` ${esc(e.name)} is ${place(e.rank)}, not ${place(before.length + 1)}, because only ${list(before.filter(beats))} ${before.filter(beats).length > 1 ? 'are' : 'is'} clearly ahead of it.`;
}

// The boxes that the info marks open.
const marked = (name, id, about) => withInfo(name, { id, about });

const aboutScore = () => infoBox('about-score', `<p>The average of five parts. You tell an AI that you moved to Seattle. Does it know:</p>
        <dl>${Object.entries({
    direct: 'your new city',
    ripple: 'your new time zone',
    invalidated: 'your old commute is gone',
    stable: 'your sister’s name',
    reversal: 'you stayed, if you cancel',
  }).map(([k, text]) => `<dt>${FAMILY_NAMES[k]}</dt><dd>${text}</dd>`).join('')}</dl>`);
const aboutCost = () => infoBox('about-cost', `<p>What a memory’s own AI costs for ${count(board.per_sessions)} short chats. It isn’t part of the score.</p>`);
const aboutRetest = (main, again, retested) => infoBox('why-again', `<p>The top ${retested.length} were too close to call on the first ${stories(main)}, so ${count(again.n_scenarios)} new ones decide their order. Don’t compare these scores with the ones below.</p>`);
const whySearch = (e) => infoBox('why-search', `<p>These conversations are short, so it finds the current fact ${Math.round(e.evidence_recall * 100)}% of the time. Longer ones should be harder, but this doesn’t test them.</p>`);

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
  const search = methods.find((e) => e.system === 'vector' && has(e.evidence_recall));
  const plain = methods.map((e) => {
    const [name, how] = METHODS[e.system] ?? [e.name];
    return label({ ...e, name, info: e === search && { id: 'why-search', about: 'Why plain search scores so well' } }, how, stories(e.track)) + score(e);
  });
  const used = [main, ...(retested.length ? [again] : [])];
  const total = (key) => used.reduce((sum, t) => sum + t[key], 0);
  const partly = ranked.some((e) => e.ai_use?.n_scenarios < e.track.n_scenarios);
  const elsewhere = ranked.some((e) => e.machine);

  return {
    questions: total('n_probes'),
    stories: total('n_scenarios'),
    html: `<p class="note">${count(total('n_probes'))} questions across ${count(total('n_scenarios'))} stories. Scores are out of 100, with the likely range below each.</p>
      ${table(['Rank', 'Memory', marked('ButterflyScore', 'about-score', 'What the score means'), marked('AI cost', 'about-cost', 'What AI cost covers'), ...Object.values(FAMILY_NAMES)], [
        [marked(`Tested again on ${count(again?.n_scenarios ?? 0)} new stories`, 'why-again', 'Why these were tested again'), retested.map(row)],
        [retested.length ? `Tested on ${stories(main)}` : 'Memory products', on(main).map(row)],
        ['For comparison', plain.map((cells) => `<td></td>${cells}`)],
      ], 'Ranking', 'scores ranked')}
      ${aboutScore()}
      ${aboutCost()}
      ${retested.length ? aboutRetest(main, again, retested) : ''}
      ${search ? whySearch(search) : ''}
      ${note(`Products share a place when the data can’t tell them apart.${skipped(ranked)}`)}
      ${againstSearch(ranked)}
      ${note(`One AI model, ${model(main.reader)}, answers every question.${main.reader === board.memory_llm ? ' Self-hosted memories use it for their own work too.' : ''}`)}
      <h3>Speed and tokens</h3>
      ${table(['Memory', 'Shown to the model', 'Search', 'Storing a story', 'Tokens read', 'Tokens written'], [['', ranked.map((e) => `${label(e, e.machine && `Ran on ${esc(e.machine)}`)}<td>${has(e.effort.context_tokens_median) ? `${count(e.effort.context_tokens_median)} tokens` : '–'}</td><td>${seconds(e.effort.search_s_median)}</td><td>${seconds(e.effort.ingest_s_median)}</td><td>${millions(e.ai_use?.tokens_read)}${small(e.ai_use?.n_scenarios < e.track.n_scenarios && `From ${count(e.ai_use.n_scenarios)} stories`)}</td><td>${millions(e.ai_use?.tokens_written)}</td>`)]], 'Speed and tokens')}
      ${note(`Search is how long it takes to find what it knows. Storing a story covers about ${count(Math.round(main.tokens_median / 100) * 100)} tokens of chat, and a token is about three quarters of a word. Times are medians${elsewhere ? ' and depend on the machine: memories ran on GitHub’s unless it says otherwise' : ''}. Tokens read and written are the memory’s own AI use per ${count(board.per_sessions)} chats of about ${main.words_per_session} words.${partly ? ' Those and AI cost leave out stories whose run was interrupted.' : ''}`)}`,
  };
}

const { questions, stories: asked, html } = ranking();
export const values = { QUESTIONS: count(questions), SCENARIOS: count(asked), RESULTS: html };
