/*! @license Schedule tables and simulation ported from AMD-AGI/Primus, MIT, Copyright (c) 2025 Advanced Micro Devices, Inc. Full notice: NOTICE. */
/**
 * pipelineSchedule: a pipeline step's time by running its schedule, not by a
 * closed form.
 *
 * Ported from AMD-AGI/Primus (MIT, Copyright (c) 2025 Advanced Micro Devices,
 * Inc.; full notice in NOTICE): the schedule tables are
 * primus/core/pipeline_parallel/scheduler/algorithms/basic_1f1b.py and
 * interleaved_1f1b.py, the simulation is `simulate_scheduler_table` in
 * primus/core/projection/performance_projection/simulator.py, at commit
 * cf1a75a5bb5b. Each rank runs its own ordered list of forward (F) and
 * backward (B, input and weight gradient together, Primus's BW) chunks; an op
 * starts when its rank is free and the op it depends on has finished (the
 * previous virtual stage's F, the next virtual stage's B), plus a point-to-point
 * hop when that op ran on another rank. Sends do not block. The step is the
 * last rank to finish. What it drops from Primus: memory accounting (the
 * layout check has its own) and the zero-bubble schedules (the check does not
 * offer them).
 *
 * Why not the closed form: m x slowest + (sum - slowest) / v assumes the fill
 * and drain cost every other stage once. Under 1F1B that is exact when the
 * LAST stage is the slowest, but not when an earlier stage is: then the first
 * backward reaches the slow stage after the later stages' forward and
 * backward, not after their whole fill, and the closed form overcharges it.
 * A split that leaves the first stage heaviest is credited too little.
 */

export interface PipelineOp { kind: 'F' | 'B'; mb: number; chunk: number }

/**
 * Per-rank op order. 1F1B with v = 1 (basic_1f1b.py), Megatron's interleaved
 * schedule with v > 1 (interleaved_1f1b.py, which needs m divisible by pp).
 * Rank r's chunk c is virtual stage c x pp + r.
 */
export function scheduleTable(pp: number, v: number, m: number): PipelineOp[][] {
  const table: PipelineOp[][] = Array.from({ length: pp }, () => []);
  if (v <= 1) {
    for (let r = 0; r < pp; r++) {
      const warm = Math.min(pp - r - 1, m);
      for (let i = 0; i < warm; i++) table[r].push({ kind: 'F', mb: i, chunk: 0 });
      for (let i = warm; i < m; i++) {
        table[r].push({ kind: 'F', mb: i, chunk: 0 });
        table[r].push({ kind: 'B', mb: i - warm, chunk: 0 });
      }
      for (let i = m - warm; i < m; i++) table[r].push({ kind: 'B', mb: i, chunk: 0 });
    }
    return table;
  }
  if (m % pp !== 0) throw new Error(`interleaved schedule needs microbatches (${m}) divisible by pp (${pp})`);
  const span = pp * v;
  const total = m * v;
  const fwdAt = (i: number) => ({ mb: (i % pp) + Math.floor(i / span) * pp, chunk: Math.floor((i % span) / pp) });
  const bwdAt = (i: number) => ({ mb: (i % pp) + Math.floor(i / span) * pp, chunk: v - 1 - Math.floor((i % span) / pp) });
  for (let r = 0; r < pp; r++) {
    const warm = Math.min((pp - 1 - r) * 2 + (v - 1) * pp, total);
    for (let i = 0; i < warm; i++) table[r].push({ kind: 'F', ...fwdAt(i) });
    for (let i = warm; i < total; i++) {
      table[r].push({ kind: 'F', ...fwdAt(i) });
      table[r].push({ kind: 'B', ...bwdAt(i - warm) });
    }
    for (let i = total - warm; i < total; i++) table[r].push({ kind: 'B', ...bwdAt(i) });
  }
  return table;
}

export interface PipelineSim {
  /** The step: when the last rank finishes, ms. */
  stepMs: number;
  /** When each rank finishes, ms. */
  rankEndMs: number[];
}

/**
 * Simulate one step. `fwdMs[r][c]` and `bwdMs[r][c]` are one microbatch's
 * forward and backward time for rank r's chunk c; `p2pMs` is added to every
 * dependency that crosses ranks. Throws on a schedule that cannot finish.
 */
export function simulatePipeline(fwdMs: number[][], bwdMs: number[][], m: number, v = 1, p2pMs = 0): PipelineSim {
  const pp = fwdMs.length;
  const table = scheduleTable(pp, v, m);
  const nv = pp * v;
  // End time of F and B per (virtual stage, microbatch); -1 = not run yet.
  const doneF = new Float64Array(nv * m).fill(-1);
  const doneB = new Float64Array(nv * m).fill(-1);
  const clock = new Array(pp).fill(0);
  const idx = new Array(pp).fill(0);
  let progress = true;
  while (progress) {
    progress = false;
    for (let r = 0; r < pp; r++) {
      const ops = table[r];
      while (idx[r] < ops.length) {
        const op = ops[idx[r]];
        const vs = op.chunk * pp + r;
        let ready = 0;
        if (op.kind === 'F') {
          if (vs > 0) {
            const t = doneF[(vs - 1) * m + op.mb];
            if (t < 0) break;
            ready = t + ((vs - 1) % pp !== r ? p2pMs : 0);
          }
        } else if (vs < nv - 1) {
          const t = doneB[(vs + 1) * m + op.mb];
          if (t < 0) break;
          ready = t + ((vs + 1) % pp !== r ? p2pMs : 0);
        } else {
          const t = doneF[vs * m + op.mb];
          if (t < 0) break;
          ready = t;
        }
        const start = clock[r] > ready ? clock[r] : ready;
        const end = start + (op.kind === 'F' ? fwdMs[r][op.chunk] : bwdMs[r][op.chunk]);
        (op.kind === 'F' ? doneF : doneB)[vs * m + op.mb] = end;
        clock[r] = end;
        idx[r]++;
        progress = true;
      }
    }
  }
  if (idx.some((i, r) => i < table[r].length)) throw new Error('pipeline schedule deadlocked');
  return { stepMs: Math.max(...clock), rankEndMs: clock };
}

/**
 * The layout check's use: per-stage forward + backward ms for one microbatch,
 * a forward share of `fwdShare` (a third: the backward runs two GEMMs per
 * forward one), each rank's work cut into v equal chunks.
 */
export function simulatedStepTime(stageMs: number[], m: number, v = 1, fwdShare = 1 / 3, p2pMs = 0): number {
  const f = stageMs.map(t => new Array(v).fill((t * fwdShare) / v));
  const b = stageMs.map(t => new Array(v).fill((t * (1 - fwdShare)) / v));
  return simulatePipeline(f, b, Math.max(1, m), v, p2pMs).stepMs;
}
