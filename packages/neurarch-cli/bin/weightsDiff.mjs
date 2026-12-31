/**
 * `neurarch weights-diff <a> <b>`: which tensors differ between two local
 * safetensors checkpoints, and the shape of each edit. The reading is
 * scripts/weightsDiff.ts through the engine bundle; this file only parses
 * arguments and prints. Nothing leaves the machine.
 */
const USAGE = `usage: npx neurarch weights-diff <a> <b> [--json] [--max-tensors N]

  <a>, <b>         a .safetensors file, or a directory of them
  --max-tensors N  read the shape of at most N changed tensors (default 32); the rest are counted
  --json           the full result

Exit code 0 when the weights match, 1 when they differ, 2 on a usage or read error.
`;

export function weightsDiffCommand(args, weightsDiff, render) {
  const pos = [];
  const opts = {};
  let json = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--json') json = true;
    else if (a === '--max-tensors') opts.maxTensors = Number(args[++i]);
    else if (a === '-h' || a === '--help') { process.stdout.write(USAGE); return 0; }
    else pos.push(a);
  }
  if (pos.length !== 2 || (opts.maxTensors != null && !(opts.maxTensors >= 0))) { process.stderr.write(USAGE); return 2; }
  let r;
  try { r = weightsDiff(pos[0], pos[1], opts); } catch (e) {
    process.stderr.write(`neurarch weights-diff: ${e instanceof Error ? e.message : e}\n`);
    return 2;
  }
  process.stdout.write(json ? `${JSON.stringify(r, null, 2)}\n` : render(r));
  return r.a.digest === r.b.digest ? 0 : 1;
}
