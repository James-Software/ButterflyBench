// Builds the static site into dist/. Scores come from ../leaderboard/board.json, which
// `butterflybench leaderboard` writes together with LEADERBOARD.md, and stories from ../data.
// To preview another board: node build.mjs path/to/board.json
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import * as dataset from './dataset.mjs';
import { board, frame, here } from './parts.mjs';
import * as results from './results.mjs';
import * as scoring from './scoring.mjs';

const out = join(here, 'dist');

const pages = [
  ['index.html', results.values, { page: '/', script: 'main', title: 'ButterflyBench: does AI memory keep up with change?', description: 'An open benchmark for AI memory tools. When one fact about you changes, does the memory update the facts that depend on it and leave the rest alone?' }],
  ['dataset.html', dataset.values, { page: '/dataset', script: 'page', title: 'The ButterflyBench dataset', description: 'Life stories told in dated chats, with one fact that changes and questions about what follows from it and what stays the same. Read one, or download them all.' }],
  ['scoring.html', scoring.values, { page: '/scoring', script: 'page', title: 'How ButterflyBench is scored', description: 'Five parts that count the same, answers checked without an AI judge, and a ranking that only separates what the data can.' }],
];

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, 'data'), { recursive: true });
cpSync(join(here, 'public'), out, { recursive: true });
for (const f of ['style.css', 'sprites.js', 'wings.js', 'field.js', 'scene.js', 'picker.js', 'info.js', 'main.js', 'page.js']) cpSync(join(here, f), join(out, f));
cpSync(dataset.folder, join(out, 'data', `butterflybench-v${board.dataset_version}`), { recursive: true });

for (const [file, own, about] of pages) {
  const values = { ...frame(about), ...own };
  const html = readFileSync(join(here, file), 'utf8').replace(/\{\{(\w+)\}\}/g, (_, k) => {
    if (!(k in values)) throw new Error(`Unknown placeholder ${k} in ${file}`);
    return values[k];
  });
  // /dataset is served from dataset/index.html.
  const target = about.page === '/' ? out : join(out, about.page);
  mkdirSync(target, { recursive: true });
  writeFileSync(join(target, 'index.html'), html);
}
console.log(`Built ${pages.map(([, , { page }]) => page).join(', ')}`);
