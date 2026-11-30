// Token Radar v3 — entrypoint.
//
// Reads the sealed snapshot, runs the fitted radar over it, and writes the
// graded outputs: board.json, data.js, a copy of dashboard/ and screenshots/,
// and dossier.json (the scorer's own buildDossier output, so the dossier
// always matches the files it describes). Deterministic: same snapshot in,
// same bytes out — no clock, no randomness anywhere in this file.
//
// Inputs:  --input <path>  (or MAKEFUN_INPUT_DIR/snapshot.json, or /input/snapshot.json)
// Outputs: MAKEFUN_OUTPUT_DIR (or /output)
import { createHash } from 'node:crypto';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const REPO_ROOT = fileURLToPath(new URL('.', import.meta.url));
const DOSSIER_TEXT_CAP = 65536;

/** Pick the snapshot path: an explicit --input flag wins, then the env dir. */
function snapshotPath(argv: string[]): string {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--input' && argv[i + 1]) return argv[i + 1];
    const flag = argv[i].match(/^--input=(.+)$/);
    if (flag) return flag[1];
  }
  return join(process.env.MAKEFUN_INPUT_DIR ?? '/input', 'snapshot.json');
}

/** Output dir: env first, sealed default second. */
function outputDir(): string {
  return process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
}

/** sha256 of the raw snapshot bytes, hex — the pipeline's fingerprint. */
function fingerprint(bytes: Buffer): string {
  return createHash('sha256').update(bytes).digest('hex');
}

/** Write a text file, creating its parent dir first. */
function emitText(path: string, text: string): void {
  mkdirSync(join(path, '..'), { recursive: true });
  writeFileSync(path, text, 'utf8');
}

function main(): number {
  const input = snapshotPath(process.argv.slice(2));
  const out = outputDir();
  if (!existsSync(input)) {
    console.error(`snapshot not found: ${input}`);
    return 1;
  }
  const raw = readFileSync(input);
  const snapshot = parseSnapshot(raw.toString('utf8'));
  const { board, radar } = buildRadar(snapshot, { snapshotSha256: fingerprint(raw) });

  const problem = boardIssue(board, snapshot);
  if (problem !== null) {
    console.error(`board failed the gate: ${problem}`);
    return 1;
  }

  mkdirSync(out, { recursive: true });
  mkdirSync(join(out, 'dashboard'), { recursive: true });
  mkdirSync(join(out, 'screenshots'), { recursive: true });

  emitText(join(out, 'board.json'), JSON.stringify({ rows: board }) + '\n');
  emitText(join(out, 'data.js'), dataScript(radar));
  cpSync(join(REPO_ROOT, 'dashboard'), join(out, 'dashboard'), { recursive: true });
  cpSync(join(REPO_ROOT, 'screenshots'), join(out, 'screenshots'), { recursive: true });

  // The dossier is built last, from the files already in /output, so the
  // text it carries (dashboard source) and the image hashes it carries
  // (screenshots) describe exactly what the grader will read.
  const dossier = buildDossier(out, { text_max_bytes: DOSSIER_TEXT_CAP });
  writeFileSync(join(out, 'dossier.json'), dossier);
  console.log(`token-radar: ${board.length} rows, ${radar.lanes.length} lanes -> ${out}`);
  return 0;
}

process.exit(main());
