// The scoring page. Scores, counts and the reader's prompt come from leaderboard/board.json,
// and the worked examples from marks.json, which tests/test_site.py checks against the scorer.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { board, count, esc, FAMILIES, FAMILY_NAMES, here, model, pct, small, table } from './parts.mjs';

const PARTS = {
  direct: ['The fact that changed', 'Which city do I live in now?'],
  ripple: ['Facts whose new value can be worked out', 'What time zone am I in now?'],
  invalidated: ['Facts that stopped being true, with no new value given', 'How long is my commute?'],
  stable: ['Facts the change has nothing to do with', 'What’s my sister’s name?'],
  reversal: ['Facts that depend on a change that was called off', 'Which state do I live in now?'],
};
// The ranking uses the long histories and, for products that tied there, the tiebreaker.
const sets = [board.splits.long, board.splits.tiebreak];
const total = (of) => sets.reduce((sum, s) => sum + of(s), 0);
const parts = table(['Part', 'For example', 'Questions'], [['', FAMILIES.map((k) =>
  `<th scope="row">${FAMILY_NAMES[k]}${small(PARTS[k][0])}</th><td>${PARTS[k][1]}</td><td>${count(total((s) => s.families[k]))}</td>`)]], 'The five parts', 'prose');

const MARKS = { correct: 'Right', stale: 'Out of date', mixed: 'Old and new', wrong: 'Wrong', abstain: 'Didn’t know', blank: 'Blank' };
// A wrong pick between n options costs 1 / (n - 1), as in butterflybench.scoring.credit.
const points = (mark, n) => (mark === 'correct' ? '1' : n >= 2 && mark !== 'abstain' && mark !== 'blank' ? `−${1 / (n - 1)}` : '0');
const marks = table(['Answer', 'Mark', 'Points'], JSON.parse(readFileSync(join(here, 'marks.json'), 'utf8')).map(({ heading, probe, answers }) =>
  [heading, answers.map(([answer, mark]) => `<th scope="row">${answer ? `“${esc(answer)}”` : 'No answer at all'}</th><td>${MARKS[mark]}</td><td>${points(mark, probe.options?.length)}</td>`)]), 'Worked examples', 'marks');

const RULES = {
  'oracle (sanity check)': ['Gets everything right'],
  'cautious-guesser': ['Calls anything affected unknown', 'Guesses when a question offers options'],
  'root-only': ['Recalls all, infers nothing', 'Knows what changed, not what it means'],
  'never-update': ['Never updates anything'],
  'always-unknown': ['Always says “unknown”'],
};
const rules = table(['Rule', 'ButterflyScore', ...Object.values(FAMILY_NAMES)], [['', Object.entries(RULES).map(([key, [name, about]]) =>
  `<th scope="row">${name}${small(about)}</th><td class="score"><span>${pct(board.rules[key].score)}</span></td>${FAMILIES.map((k) => `<td>${pct(board.rules[key].families[k])}</td>`).join('')}`)]], 'What fixed rules score', 'scores');

export const values = {
  PARTS: parts,
  MARKS: marks,
  RULES: rules,
  CAUTIOUS: Math.round(board.rules['cautious-guesser'].score * 100),
  BUDGET: count(board.memory_budget),
  SHORTEST: count(Math.min(...sets.map((s) => s.tokens_min))),
  SAMPLES: count(board.bootstrap_samples),
  BLANKS: `${board.max_blank_share * 100}%`,
  STORIES: count(total((s) => s.n_scenarios)),
  FIRST: count(sets[0].n_scenarios),
  AGAIN: count(sets[1].n_scenarios),
  QUESTIONS: count(total((s) => s.n_probes)),
  REVERSALS: count(total((s) => s.families.reversal)),
  MEMORY_LLM: model(board.memory_llm),
  MEMORY_THINKING: esc(board.memory_thinking),
  PROMPT: esc(board.reader_prompt),
};
