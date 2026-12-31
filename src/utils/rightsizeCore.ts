/**
 * The part of `npx neurarch rightsize` that is pure: cards, list prices, and the
 * requested-versus-needed verdict for one job. Lifted out of
 * `scripts/rightsize.ts` so the homepage card runs the same function the CLI
 * does; the CLI re-exports all of it, so there is one classifier, not two.
 */
import { GPU_CATALOG } from './trainCost';

// ── Cards and prices ─────────────────────────────────────────────────────────

export interface Card {
  /** Canonical id used in the CSV, the price table and the report. */
  id: string;
  gb: number;
  /** On-demand list price per GPU-hour, USD. */
  hourly: number;
}

/**
 * Default prices: on-demand list price per GPU-hour, read from the same table
 * the app's training estimate uses (`src/utils/trainCost.ts::GPU_CATALOG`):
 * Modal's published per-second rates x 3600, the rates effective
 * 2026-12-01 (https://modal.com/pricing). One table, so the report and the
 * Train tab cannot quote the same card at two prices. A team on reserved or
 * negotiated pricing passes `--prices`; list price is the number everybody
 * can check, not the number anybody pays.
 */
export const PRICE_SOURCE =
  'on-demand list price per GPU-hour from Modal (modal.com/pricing, rates effective 2026-12-01), the same table the Neurarch app prices training with';

export const DEFAULT_CARDS: Card[] = [
  { id: 'T4', gb: 16, hourly: GPU_CATALOG['T4'].hourlyUsd },
  { id: 'L4', gb: 24, hourly: GPU_CATALOG['L4'].hourlyUsd },
  { id: 'A10G', gb: 24, hourly: GPU_CATALOG['A10G'].hourlyUsd },
  { id: 'A100-40', gb: 40, hourly: GPU_CATALOG['A100-40GB'].hourlyUsd },
  { id: 'L40S', gb: 48, hourly: GPU_CATALOG['L40S'].hourlyUsd },
  { id: 'A100-80', gb: 80, hourly: GPU_CATALOG['A100-80GB'].hourlyUsd },
  { id: 'H100', gb: 80, hourly: GPU_CATALOG['H100'].hourlyUsd },
  { id: 'H200', gb: 141, hourly: GPU_CATALOG['H200'].hourlyUsd },
];

/** Same headroom every card check in `modelPlan.ts` uses. */
export const HEADROOM = 1.15;

export type Verdict = 'right-sized' | 'over' | 'under' | 'unknown';

export interface Config { card: string; count: number; gb: number; hourly: number }

export const labelOf = (c: Config) => (c.count === 1 ? c.card : `${c.count}x${c.card}`);

/**
 * Every request the right-sized answer may be: each card at 1, 2, 4, 8, ...
 * cards, never more than the job asked for. Fewer cards is a recommendation;
 * more cards is a different job.
 */
export function candidates(cards: Card[], maxCount: number): Config[] {
  const out: Config[] = [];
  for (const c of cards) {
    for (let n = 1; n <= Math.max(1, maxCount); n *= 2) out.push({ card: c.id, count: n, gb: c.gb * n, hourly: c.hourly * n });
  }
  return out;
}

/**
 * The verdict, from memory alone.
 *
 *  - under: needGb exceeds the requested capacity.
 *  - right-sized: the requested capacity is the smallest capacity among the
 *    candidates that holds needGb, or the next one up. "One size up" is the
 *    tolerance a platform lead would grant anyway, and it keeps a 7% median
 *    error (14% on runs measured after the fit) from flipping a verdict on its own.
 *  - over: anything larger.
 */
export function classify(needGb: number, req: Config, cards: Card[]): { verdict: Verdict; rightSized: Config | null; smallestCard: string | null } {
  const pool = candidates(cards, req.count);
  const fits = pool.filter(c => c.gb >= needGb);
  const smallestSingle = [...cards].filter(c => c.gb >= needGb).sort((a, b) => a.gb - b.gb || a.hourly - b.hourly)[0];
  // Pooling memory across cards is only true for a sharded job (FSDP, ZeRO-3).
  // Under plain data parallelism every card holds the whole job, so while one
  // card can hold it, the answer is one card; several cards are offered only
  // when no single card can, which is when sharding is required anyway.
  const single = fits.filter(c => c.count === 1);
  const cheapest = [...(single.length ? single : fits)].sort((a, b) => a.hourly - b.hourly || a.count - b.count || a.gb - b.gb)[0] ?? null;
  if (needGb > req.gb) return { verdict: 'under', rightSized: cheapest, smallestCard: smallestSingle?.id ?? null };
  // Several cards asked for while one card holds the job is over, whatever the
  // ladder below says. The ladder pools memory, so without this a 2 x 80 GB
  // request read as "one size up" from a 141 GB card and passed as right-sized
  // for a 112 GB job, while 4 x 80 GB for the same job was over: under data
  // parallelism each 80 GB card would have to hold all 112 GB, and under
  // sharding the one 141 GB card already does.
  if (req.count > 1 && single.length) return { verdict: 'over', rightSized: cheapest, smallestCard: smallestSingle?.id ?? null };
  const sizes = [...new Set(pool.map(c => c.gb))].sort((a, b) => a - b);
  const minFit = sizes.find(g => g >= needGb)!;
  const oneUp = sizes[sizes.indexOf(minFit) + 1] ?? minFit;
  const verdict: Verdict = req.gb <= oneUp ? 'right-sized' : 'over';
  // A right-sized row is left alone: the recommendation is what was asked for.
  return { verdict, rightSized: verdict === 'over' ? cheapest : req, smallestCard: smallestSingle?.id ?? null };
}

