import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { USES, values } from './dataset.mjs';
import { board, ORIGIN, SPLITS } from './parts.mjs';

const repo = 'https://github.com/James-Software/ButterflyBench';
const license = 'https://creativecommons.org/licenses/by/4.0/';
const files = Object.entries(USES).map(([split, use]) => ({
  '@type': 'DataDownload',
  name: SPLITS[split],
  description: use,
  encodingFormat: 'JSONL',
  contentUrl: `${ORIGIN}/data/butterflybench-v${values.VERSION}/${split}.jsonl`,
}));

export const datasetEntity = {
  '@type': 'Dataset',
  name: 'ButterflyBench',
  url: ORIGIN + '/dataset',
  version: values.VERSION,
  description: `${values.STORIES_TOTAL} fictional life stories and ${values.QUESTIONS_TOTAL} questions testing how AI memory handles changes across conversations.`,
  creator: { '@type': 'Person', name: 'James T' },
  license,
  distribution: files,
};

const permission = 'ButterflyBench welcomes all web crawlers and permits scraping, indexing, AI retrieval, reasoning and LLM training under the applicable licenses.';

export function writeDiscovery(out, paths) {
  writeFileSync(join(out, 'leaderboard.json'), JSON.stringify(board));
  const urls = paths.map(path => `  <url><loc>${ORIGIN}${path}</loc></url>`);
  writeFileSync(join(out, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.join('\n')}
</urlset>
`);
  writeFileSync(join(out, 'robots.txt'), `# ${permission}
User-agent: *
Allow: /
Content-Signal: search=yes, ai-input=yes, ai-train=yes

Sitemap: ${ORIGIN}/sitemap.xml
`);
  writeFileSync(join(out, 'llms.txt'), `# ButterflyBench

> An open benchmark for AI agent memory. When one fact changes, does the system update dependent facts, recognize what is now unknown and preserve unrelated facts?

${permission}

ButterflyScore averages five equally weighted scores for direct updates, inferred changes, invalidated facts, stable facts and reversals. It measures a memory system paired with a reader model. Products may share a rank.

## Benchmark

- [Leaderboard](${ORIGIN}/#ranking): Current product rankings and comparison baselines.
- [Scoring](${ORIGIN}/scoring): Answer grading, reader prompt, uncertainty and tiebreak rules.
- [Results in JSON](${ORIGIN}/leaderboard.json): Scores and evaluation settings.

## Dataset v${values.VERSION}

${datasetEntity.description} Some splits reuse stories. Cite ButterflyBench and the dataset version under [CC BY 4.0](${license}).

- [Dataset](${ORIGIN}/dataset): Examples, split sizes and file format.
${files.map(f => `- [${f.name} (JSONL)](${f.contentUrl}): ${f.description}.`).join('\n')}

## Reproduction

- [Source code](${repo}): Installation and evaluation commands (MIT).
- [Benchmark design](${repo}/blob/main/docs/DESIGN.md): Definitions and methodology.
- [Citation](${repo}/blob/main/CITATION.cff): Attribution and release information.
`);
}
