/**
 * `neurarch robot-check <hf-id[@rev] | dir>`: do a LeRobot policy checkpoint's
 * files agree on how its actions are normalized. The checks are
 * scripts/robotCheck.ts through the engine bundle; this file only finds the
 * files (Hub at one commit, or a local directory) and prints.
 */
import { existsSync, lstatSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const USAGE = `usage: npx neurarch robot-check <hf-id[@revision] | checkpoint-dir> [--no-dataset] [--json]

  <hf-id>         a LeRobot policy on Hugging Face, e.g. lerobot/smolvla_libero (HF_TOKEN for a private repo)
  <dir>           a local pretrained_model directory (config.json, policy_*processor.json, statistics)
  --no-dataset    do not compare against the training dataset's meta/stats.json
  --json          the full result

Exit code 0 on pass or warn, 1 on block, 2 on a usage error, 3 when a file could not be read.
`;

const HUB = 'https://huggingface.co';
/** Every file robot-check reads is JSON or a statistics file of a few KB; anything this size is not one. */
export const MAX_READ_BYTES = 64 * 1024 * 1024;
const tooBig = (name, n) => new Error(`${name} is ${n} bytes, over the ${MAX_READ_BYTES}-byte limit for a config or statistics file; not read`);
const encPath = (p) => p.split('/').map(encodeURIComponent).join('/');

function hubHeaders() {
  const t = process.env.HF_TOKEN?.trim();
  return t ? { Authorization: `Bearer ${t}` } : {};
}

export async function hubSource(ref, withDataset) {
  const [id, rev = 'main'] = ref.split('@');
  const res = await fetch(`${HUB}/api/models/${id}/revision/${encodeURIComponent(rev)}`, { headers: hubHeaders() });
  if (!res.ok) throw new Error(`Hugging Face has no readable record of ${id}@${rev} (HTTP ${res.status}; check the id, or set HF_TOKEN for a private repo)`);
  const info = await res.json();
  const sha = info.sha;
  const files = (info.siblings ?? []).map((s) => s.rfilename);
  const get = async (url, name) => {
    let r;
    // The Hub rate-limits bursts; a 429 or a 5xx is retried, and still failing becomes an unread file, never a pass.
    for (let a = 0; a < 4; a++) {
      r = await fetch(url, { headers: hubHeaders() });
      if (r.status !== 429 && r.status < 500) break;
      const after = Number(r.headers.get('retry-after'));
      await new Promise((z) => setTimeout(z, 1000 * (after > 0 ? Math.min(after, 120) : 2 ** a)));
    }
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const declared = Number(r.headers.get('content-length'));
    if (declared > MAX_READ_BYTES) { await r.body?.cancel(); throw tooBig(name, declared); }
    const b = new Uint8Array(await r.arrayBuffer());
    if (b.byteLength > MAX_READ_BYTES) throw tooBig(name, b.byteLength);
    return b;
  };
  return {
    label: id,
    revision: sha,
    files,
    read: (name) => get(`${HUB}/${id}/resolve/${sha}/${encPath(name)}`, name),
    datasetStats: withDataset
      ? async (rid, drev) => {
        const b = await get(`${HUB}/datasets/${rid}/resolve/${encodeURIComponent(drev ?? 'main')}/meta/stats.json`, `${rid} meta/stats.json`);
        return b ? JSON.parse(new TextDecoder().decode(b)) : null;
      }
      : undefined,
  };
}

// A symlinked file is listed (a Hugging Face cache snapshot is all symlinks into ../../blobs); a symlinked
// directory is not followed, so a link back up the tree cannot make the walk loop. .git is skipped.
function walk(dir, root = dir, out = []) {
  for (const f of readdirSync(dir)) {
    if (f === '.git') continue;
    const p = join(dir, f);
    const link = lstatSync(p);
    let st = link;
    if (link.isSymbolicLink()) { try { st = statSync(p); } catch { continue; } } // a dangling link is skipped
    if (st.isDirectory()) { if (!link.isSymbolicLink()) walk(p, root, out); } else if (st.isFile()) out.push(relative(root, p).split('\\').join('/'));
  }
  return out;
}

export function localSource(dir, withDataset) {
  const files = walk(dir);
  const listed = new Set(files);
  return {
    label: dir,
    revision: null,
    files,
    // Only a name the walk listed is read, so nothing outside the directory is opened by name.
    read: async (name) => {
      if (!listed.has(name)) return null;
      const p = join(dir, name);
      const n = statSync(p).size;
      if (n > MAX_READ_BYTES) throw tooBig(name, n);
      return new Uint8Array(readFileSync(p));
    },
    // A local checkpoint still names its dataset; the comparison reads it from the Hub.
    datasetStats: withDataset
      ? async (rid, drev) => {
        const r = await fetch(`${HUB}/datasets/${rid}/resolve/${encodeURIComponent(drev ?? 'main')}/meta/stats.json`, { headers: hubHeaders() });
        if (!r.ok) return null;
        const b = await r.text();
        if (b.length > MAX_READ_BYTES) throw tooBig(`${rid} meta/stats.json`, b.length);
        return JSON.parse(b);
      }
      : undefined,
  };
}

export async function robotCheckCommand(args, robotCheck, render) {
  const pos = [];
  let json = false;
  let withDataset = true;
  for (const a of args) {
    if (a === '--json') json = true;
    else if (a === '--no-dataset') withDataset = false;
    else if (a === '-h' || a === '--help') { process.stdout.write(USAGE); return 0; }
    else pos.push(a);
  }
  if (pos.length !== 1) { process.stderr.write(USAGE); return 2; }
  let src;
  try {
    src = existsSync(pos[0]) && statSync(pos[0]).isDirectory() ? localSource(pos[0], withDataset) : await hubSource(pos[0], withDataset);
  } catch (e) {
    process.stderr.write(`neurarch robot-check: ${e instanceof Error ? e.message : e}\n`);
    return 3;
  }
  const r = await robotCheck(src);
  process.stdout.write(json ? JSON.stringify(r, null, 2) + '\n' : render(r));
  return { pass: 0, warn: 0, block: 1, incomplete: 3 }[r.verdict];
}
