// The dataset page. Stories, counts and examples are read from the published files.
import { readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { board, count, esc, FAMILY_NAMES, here, note, picker, small, SPLITS, table } from './parts.mjs';

export const folder = join(here, '..', 'data', `butterflybench-v${board.dataset_version}`);
const load = (split) => readFileSync(join(folder, `${split}.jsonl`), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
// Every story once: the long histories are test stories with more chats around them.
const all = ['dev', 'test', 'handwritten', 'tiebreak'].flatMap(load);

// The story shown for each topic: [tab, the way its change is told].
const TOPICS = {
  relocation_us: ['Moving', 'implicit'],
  relocation_intl: ['Moving abroad', 'chain'],
  job_change: ['New job', 'explicit'],
  diet_change: ['Diet', 'reversal'],
  transport_change: ['Commute', 'implicit'],
  schedule_change: ['Work hours', 'chain'],
};
const STYLES = {
  explicit: ['Says it outright', 'says it outright'],
  implicit: ['Mentions it in passing', 'mentions it in passing'],
  chain: ['Changes twice', 'changes twice'],
  reversal: ['Calls it off', 'calls it off'],
};
// What each kind of dependent fact is called in the topics table.
const FACTS = {
  'home.state': 'state', 'home.timezone': 'time zone', 'home.wage_tax': 'state income tax', 'home.country': 'country',
  'home.currency': 'currency', 'home.language': 'language', 'home.driving_side': 'side of the road', 'home.emergency_number': 'emergency number',
  'home.commute': 'commute', 'home.landlord': 'landlord', 'home.coffee_shop': 'coffee shop', 'home.gym': 'gym', 'home.dentist': 'dentist',
  'work.industry': 'industry', 'work.hq_country': 'head office country', 'work.hq_timezone': 'head office time zone',
  'work.laptop': 'laptop', 'work.manager': 'manager', 'work.team': 'team', 'work.commute': 'commute', 'work.desk_floor': 'desk',
  'routine.pre_shift_meal': 'meal before a shift', 'routine.call_time': 'when to call', 'routine.appointment_time': 'when to book',
  'routine.alarm': 'alarm', 'work.meal_break': 'meal break', 'routine.workout': 'workout time',
  'office.perk': 'parking spot or bike locker', 'errands.first_stop': 'errands', 'travel.road_trip_car': 'car for a road trip',
  'commute.morning_check': 'what to check before leaving', 'commute.minutes': 'length of the commute', 'commute.route': 'route',
};
const factName = (path) => {
  if (path.startsWith('food.usual_')) return 'usual order at a favorite place';
  if (path.startsWith('food.')) return 'which of two dishes to order';
  if (!FACTS[path]) throw new Error(`No name for the fact ${path}`);
  return FACTS[path];
};

const day = (iso, month = 'short') => new Date(`${iso}T12:00:00Z`).toLocaleDateString('en-US', { day: 'numeric', month, timeZone: 'UTC' });
const upper = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const curly = (s) => esc(s.replace(/(^|[\s(])'/g, '$1‘').replace(/'/g, '’'));
const pattern = (aliases) => new RegExp(`(?<![\\w-])(${[...aliases].sort((a, b) => b.length - a.length).map((a) => a.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})(?![\\w-])`, 'gi');
const family = (s, p) => (s.update_style === 'reversal' && p.hop > 0 && p.kind !== 'invalidated' ? 'reversal' : p.kind);

// Text with some of it marked. The pieces around the matches are escaped one by one.
function marked(text, find, tag) {
  let html = '', from = 0;
  for (const m of text.matchAll(find)) {
    html += `${curly(text.slice(from, m.index))}<${tag}>${curly(m[0].trimEnd())}</${tag}>${m[0].slice(m[0].trimEnd().length)}`;
    from = m.index + m[0].length;
  }
  return html + curly(text.slice(from));
}

// Every sentence of an update that names the changed fact.
function change(text, direct) {
  const names = pattern([...direct.answers, ...direct.stale]);
  return text.split(/(?<=[.!?])\s+/).map((part) => (part.match(names) ? `<mark>${curly(part)}</mark>` : curly(part))).join(' ');
}

function story(s) {
  const direct = s.probes.find((p) => p.kind === 'direct');
  const outdated = s.probes.filter((p) => p.kind !== 'stable').flatMap((p) => p.stale);
  const says = (session, t) => (t.role !== 'user' || session.kind === 'filler' ? curly(t.content)
    : session.kind === 'update' ? change(t.content, direct) : marked(t.content, pattern(outdated), 'u'));
  const lines = (session, turns) => turns.map((t) => `<p class="${t.role}"><span class="sr">${t.role === 'user' ? esc(s.persona) : 'Assistant'}: </span>${says(session, t)}</p>`).join('');
  const log = s.sessions.map((x) => `<li><time datetime="${x.date}">${day(x.date)}</time><div>${x.kind === 'filler'
    ? `<details><summary>${curly(x.turns[0].content)}</summary>${lines(x, x.turns.slice(1))}</details>`
    : lines(x, x.turns)}</div></li>`);

  const groups = Object.entries(FAMILY_NAMES).map(([key, name]) => [name, s.probes.filter((p) => family(s, p) === key).map((p) =>
    `<th scope="row">${curly(p.question)}</th><td>${p.stale.length ? curly(upper(p.stale[0])) : '–'}</td><td>${p.expects_unknown ? 'Unknown' : curly(upper(p.answers[0]))}</td>`)]);
  const key = s.update_style === 'reversal'
    ? 'Highlighted: the plan, and calling it off. Nothing said before goes out of date. Press a plus sign to open an unrelated chat.'
    : 'Highlighted: the change. Underlined: what it puts out of date. Press a plus sign to open an unrelated chat.';
  return `<ol class="chat">
        ${log.join('\n        ')}
      </ol>
      ${note(key)}
      <h4>Asked on ${day(s.ask_date, 'long')}</h4>
      ${table(['Question', s.update_style === 'reversal' ? 'Dropped plan' : 'Out of date', 'Right answer'], groups, `Questions about ${esc(s.persona)}`, 'asked')}`;
}

const short = load('mini');
const examples = Object.entries(TOPICS).map(([domain, [tab, style]]) => ({ domain, tab, s: short.find((s) => s.domain === domain && s.update_style === style) }));
const stories = examples.map(({ domain, tab, s }) => ({ id: domain.replace('_', '-'), tab, title: `${esc(s.persona)} ${STYLES[s.update_style][1]}`, body: story(s) }));

const saying = (style) => {
  const s = short.find((x) => x.update_style === style && x.domain === (style === 'explicit' ? 'job_change' : style === 'reversal' ? 'diet_change' : style === 'chain' ? 'relocation_intl' : 'transport_change'));
  return s.sessions.filter((x) => x.kind === 'update').map((x) => `“${curly(x.turns[0].content)}”`).join('<br>');
};
const styles = table(['The change', 'For example', 'Stories'], [['', Object.entries(STYLES).map(([style, [name]]) =>
  `<th scope="row">${name}</th><td>${saying(style)}</td><td>${count(all.filter((s) => s.update_style === style).length)}</td>`)]], 'Four ways a change is told', 'prose');

const listed = (domain, kind) => {
  const seen = new Map();
  for (const s of all) if (s.domain === domain) for (const p of s.probes) if (p.kind === kind) {
    const name = factName(p.path.at(-1));
    seen.set(name, (seen.get(name) ?? 0) + 1);
  }
  return upper([...seen].sort((a, b) => b[1] - a[1]).map(([name]) => name).join(', '));
};
const topics = table(['Topic', 'Can be worked out', 'Can’t be known anymore', 'Stories'], [['', Object.entries(TOPICS).map(([domain, [name]]) =>
  `<th scope="row">${name}</th><td>${listed(domain, 'ripple')}</td><td>${listed(domain, 'invalidated')}</td><td>${count(all.filter((s) => s.domain === domain).length)}</td>`)]], 'Topics', 'prose');

export const USES = {
  long: 'The ranking. Test stories, each buried in 30 to 40 more unrelated chats and news about three other people',
  tiebreak: 'Also the ranking. New stories made the same way, for products that tied on the long histories',
  test: 'Held out. The long histories come from here',
  dev: 'Tuning a memory',
  mini: 'Quick checks. One story per topic and way of telling, from the development set',
  handwritten: 'Checking that results carry over to messier chats',
};
const size = (bytes) => (bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} KB`);
const sets = table(['Set', 'Stories', 'Questions', 'Tokens in a story'], [['', Object.entries(USES).map(([split, use]) => {
  const f = board.splits[split], file = `${split}.jsonl`;
  return `<th scope="row">${SPLITS[split]}${small(use)}<a href="/data/butterflybench-v${board.dataset_version}/${file}" download>Download ${size(statSync(join(folder, file)).size)}</a></th><td>${count(f.n_scenarios)}</td><td>${count(f.n_probes)}</td><td>${count(f.tokens_median)}</td>`;
})]], 'Sets', 'prose sets');

const { id, question, kind, hop, answers, stale, evidence } = examples[0].s.probes.find((p) => p.kind === 'ripple');
const sample = JSON.stringify({ id, question, kind, hop, answers, stale, evidence }, null, 2).replace(/\[\n\s+([^\]]*?)\n\s+\]/g, (_, inner) => `[${inner.replace(/\n\s+/g, ' ')}]`);

export const values = {
  VERSION: board.dataset_version,
  STORIES_TOTAL: count(all.length),
  QUESTIONS_TOTAL: count(all.reduce((n, s) => n + s.probes.length, 0)),
  HANDWRITTEN: count(board.splits.handwritten.n_scenarios),
  LONG_TOKENS: count(Math.round(board.splits.long.tokens_median / 100) * 100),
  STORIES: picker('Stories by topic', stories),
  STYLES: styles,
  TOPICS: topics,
  SETS: sets,
  SAMPLE: esc(sample),
};
