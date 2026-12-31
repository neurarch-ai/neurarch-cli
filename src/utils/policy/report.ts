/**
 * The terminal block the CLI prints under a checker's own output when a policy
 * file, a baseline, or a waiver changed what counts. The checker's lines above
 * it are untouched (they say what was computed); this says what the repo
 * decided about it, and why the exit code is what it is.
 */
import type { Evaluation } from './evaluate';
import type { Judged } from './types';

const word = (j: Judged) => (j.effective === 'block' ? 'block' : j.effective === 'warn' ? 'warn ' : j.effective === 'info' ? 'info ' : 'off  ');

export function renderPolicyText(ev: Evaluation, opts: { policyFile?: string; presets?: string[]; baselineFile?: string; showAll?: boolean }): string {
  const lines: string[] = [];
  const head = [
    opts.policyFile ? `policy ${opts.policyFile}${opts.presets?.length ? ` (extends ${opts.presets.join(', ')})` : ''}` : 'no policy file',
    opts.baselineFile ? `baseline ${opts.baselineFile}` : null,
  ].filter(Boolean).join(', ');
  lines.push(`  policy  ${head}`);
  const shown = ev.judged.filter((j) => opts.showAll || (j.baseline !== 'existing' && j.effective !== 'off'));
  for (const j of shown) {
    const tags = [
      j.severity !== j.effective && j.effective !== 'off' ? `was ${j.severity}` : null,
      j.effective === 'off' ? 'off in policy' : null,
      j.baseline === 'existing' ? 'in baseline' : null,
      j.waiver ? `waived by ${j.waiver.owner} until ${j.waiver.expires}` : null,
    ].filter(Boolean);
    lines.push(`    ${word(j)} ${j.rule}: ${j.title}${tags.length ? `  [${tags.join('; ')}]` : ''}`);
    if (j.waiver) lines.push(`           reason: ${j.waiver.reason}`);
  }
  const c = ev.counts;
  const hidden = ev.judged.length - shown.length;
  lines.push(`    ${c.gating ? `${c.gating} blocking` : 'nothing blocks'}${c.waived ? `, ${c.waived} waived` : ''}${c.existing ? `, ${c.existing} in baseline` : ''}${c.off ? `, ${c.off} off` : ''}${hidden ? ` (${hidden} not shown; --all to show)` : ''}: exit ${ev.exitCode}`);
  return lines.join('\n') + '\n';
}
