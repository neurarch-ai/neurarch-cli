/**
 * gemmEfficiency: how much of the card's matmul throughput one GEMM gets, by
 * its size, on the cards where there is outside measured data to say so.
 *
 * The layout check used to price every matmul at one constant, 40% of the
 * card's dense bf16 peak (`COMPUTE_BOUND_MFU`). One constant cannot see that a
 * small GEMM (a GQA K or V projection at seq 4096: about 50 microseconds on an
 * H100) loses a larger share of its time to fixed costs than the LM head (about
 * 8 ms). That is the asymmetry the H100 calibration rows showed: the head was
 * overpriced against the blocks.
 *
 * The curve per card comes from NeuSight's measured linear-kernel latencies
 * (scai-tech/NeuSight, MIT), fitted offline by
 * scripts/gemm-efficiency/fit_gemm_efficiency.py into `gemmEfficiency.table.ts`.
 * It is a SHAPE: measured throughput over the same card's throughput on long
 * GEMMs, as a function of how long the GEMM runs at that plateau. The level
 * stays the 40% anchor. NeuSight's rows for these cards are FP32 kernels; the
 * assumption that carries them over to bf16 is that the fixed costs are costs
 * in time, so a GEMM that runs 50 us at its plateau loses the same share in
 * either dtype. That is an assumption, written down here and in the fit
 * script, and scripts/layout-calibration/README.md reports what it does to
 * every measured row, including the ones it makes worse.
 *
 * Cards with no NeuSight rows (H200, B200, L40S, A10G, consumer parts, TPUs)
 * keep the flat anchor: no curve is better than a borrowed one.
 */
import { GEMM_EFFICIENCY_TABLE } from './gemmEfficiency.table';

type Card = { curve: ReadonlyArray<readonly [number, number]>; plateauFp32TFLOPS: number };
const CARDS = GEMM_EFFICIENCY_TABLE.cards as unknown as Record<string, Card | undefined>;

/** Hardware ids that have a measured curve. */
export const GEMM_CURVE_CARDS: readonly string[] = Object.keys(CARDS);

/**
 * Share of the card's large-GEMM throughput a GEMM gets when it would run
 * `plateauUs` microseconds at that throughput. 1 on a card with no curve.
 * Piecewise linear in log2(us) between bucket centres, clamped at both ends.
 */
export function gemmShapeFactor(gpuId: string, plateauUs: number): number {
  const c = CARDS[gpuId];
  if (!c || !(plateauUs > 0)) return 1;
  const pts = c.curve;
  const x = Math.log2(plateauUs);
  if (x <= pts[0][0]) return pts[0][1];
  const last = pts[pts.length - 1];
  if (x >= last[0]) return last[1];
  for (let i = 1; i < pts.length; i++) {
    if (x <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
  }
  return last[1];
}

/**
 * How a bf16 GEMM is placed on the FP32-measured curve. 'time' (shipped): by
 * how long it runs at the bf16 plateau, so fixed costs in time carry over.
 * 'flops': as if it were the FP32 GEMM of the same FLOPs, which runs about 8x
 * longer on H100 and so sits much further up the curve. Kept so the
 * calibration scripts can print what the choice of axis does.
 */
export type GemmAxis = 'time' | 'flops';

/**
 * Milliseconds for one GEMM of `flops` FLOPs on a card with `peakFlopsPerSec`
 * dense throughput, at `anchor` of peak on long GEMMs and the card's shape
 * factor below that. With no curve this is flops / (peak x anchor), the old
 * constant.
 */
export function gemmMs(gpuId: string, flops: number, peakFlopsPerSec: number, anchor: number, axis: GemmAxis = 'time'): number {
  if (!(flops > 0) || !(peakFlopsPerSec > 0)) return 0;
  const plateau = peakFlopsPerSec * anchor;
  const fp32 = CARDS[gpuId]?.plateauFp32TFLOPS;
  const us = axis === 'flops' && fp32 ? (flops / (fp32 * 1e12)) * 1e6 : (flops / plateau) * 1e6;
  const s = gemmShapeFactor(gpuId, us);
  return (flops / (plateau * s)) * 1e3;
}

// ── GEMM shape model (opt-in: `gemmModel: 'shape'`) ──────────────────────────
//
// A GEMM's time from its shape rather than from its FLOPs alone:
//
//   ceiling  measured sustained matmul throughput on the card, as a share of
//            the datasheet dense peak. Numbers cited from Stas Bekman's
//            ml-engineering MAMF table (compute/accelerator/README.md, the
//            "MSMF" column, CC-BY-SA-4.0: numbers only, nothing copied).
//   x wave   tiles / (waves x SMs): the last wave of output tiles leaves SMs
//            idle (wave quantization, NVIDIA "Matrix Multiplication
//            Background" performance guide).
//   x pad    useful outputs / outputs computed when M or N is not a multiple of
//            the tile (tile quantization, same guide).
//   x tile   smaller tiles reuse less data per load; the guide names 256x128
//            and 128x256 as the most efficient cuBLAS tiles.
//   x ramp   K / (K + K0): each tile pays a prologue and epilogue that a
//            short reduction does not amortise.
//   then max with the bytes the GEMM must move at the card's bandwidth.
//
// The guide gives the mechanisms, not the numbers for the tile factors or K0;
// those are written down below as assumptions and were set before any
// calibration row was compared (scripts/layout-calibration/README.md reports
// what they do to every row). Attention is not a GEMM here: the fused kernel
// is priced at the published utilisation of FlashAttention-2 on the card when
// one exists. L4 has no published row; its ceiling is our own mamf-finder run
// (scripts/layout-calibration/mamf_l4.py). Cards with no sustained matmul
// number, published or measured, are not in this table and keep the curve or
// the flat anchor.

export interface ShapeCard {
  /** Streaming multiprocessors (NVIDIA architecture whitepapers / datasheets). */
  sms: number;
  /** Sustained bf16 matmul throughput over the dense datasheet peak. */
  sustainedOfPeak: number;
  /** Fused attention (FlashAttention-2, what torch sdpa runs in bf16) utilisation of the dense peak, when published. */
  attnOfPeak: number | null;
  source: string;
}

export const GEMM_SHAPE_CARDS: Record<string, ShapeCard> = {
  // attnOfPeak on h100-sxm and l4 is our own measurement, not a published one:
  // scripts/layout-calibration/eager_profile.py timed torch 2.8 sdpa (the
  // FlashAttention-2 kernels) inside one eager transformers block, forward and
  // backward, and this is the model's attention FLOPs (3 x a causal forward)
  // over the measured kernel time, pooled over Qwen3-0.6B and the
  // Llama-3.2-1B geometry. FA2's backward recomputes, so the kernels' own
  // utilisation is higher (H100: forward 28% to 32%, backward 24% to 27%);
  // the number here is what makes this model's FLOP count come out at the
  // measured time. In-sample for those two one-GPU rows.
  'h100-sxm': { sms: 132, sustainedOfPeak: 786 / 989, attnOfPeak: 0.229, source: 'MSMF 786 of 989 TFLOPS (ml-engineering); attention 22.9% measured (torch 2.8 sdpa FA2, eager block fwd+bwd at 4096 x 4, data/eager_profile.json; the FlashAttention-3 paper puts FA2 near 35% on H100 forward)' },
  l4: { sms: 58, sustainedOfPeak: 76.6 / 121, attnOfPeak: 0.33, source: 'MSMF 76.6 of 121 TFLOPS, our mamf-finder run on a Modal L4 (data/mamf_l4_2026-10-18.txt; MAMF 84, power-capped at 72 W); attention 33% measured (torch 2.8 sdpa FA2, eager block fwd+bwd at 2048 x 1, data/eager_profile.json)' },
  h200: { sms: 132, sustainedOfPeak: 755 / 989, attnOfPeak: 0.35, source: 'MSMF 755 of 989 TFLOPS, H200 SXM (ml-engineering); FA2 utilisation taken from H100 (same SM)' },
  b200: { sms: 148, sustainedOfPeak: 1439 / 2250, attnOfPeak: null, source: 'MSMF 1439 of 2250 TFLOPS, B200 SXM (ml-engineering)' },
  'a100-80g': { sms: 108, sustainedOfPeak: 258 / 312, attnOfPeak: 0.5, source: 'MSMF 258 of 312 TFLOPS, A100 PCIe (ml-engineering; no SXM sustained row); FA2 50% to 73% on A100 (FlashAttention-2 paper, arXiv 2307.08691), low end' },
  'a100-40g': { sms: 108, sustainedOfPeak: 258 / 312, attnOfPeak: 0.5, source: 'as a100-80g' },
};

/** Hardware ids the shape model covers. */
export const GEMM_SHAPE_MODEL_CARDS: readonly string[] = Object.keys(GEMM_SHAPE_CARDS);

/** Output tile sizes cuBLAS picks from, with an assumed relative efficiency (1 for the guide's most efficient tiles). */
export const SHAPE_TILES: ReadonlyArray<readonly [number, number, number]> = [
  [256, 128, 1.0], [128, 256, 1.0], [128, 128, 0.9], [128, 64, 0.75], [64, 128, 0.75], [64, 64, 0.6],
];
/** Prologue plus epilogue, in reduction elements: about two 64-deep mainloop iterations. Assumed. */
export const SHAPE_K0 = 128;
/** Fraction of DRAM bandwidth a bandwidth-bound GEMM reaches. Same as the layout check's memory-bound term. */
export const SHAPE_BW_EFFICIENCY = 0.8;

/** Share of the card's dense peak a [batch x] M x N x K GEMM gets, by its shape. Null on a card the model does not cover. */
export function gemmShapeEfficiency(gpuId: string, M: number, N: number, K: number, batch = 1): number | null {
  const c = GEMM_SHAPE_CARDS[gpuId];
  if (!c || !(M > 0 && N > 0 && K > 0)) return null;
  let best = 0;
  for (const [tm, tn, te] of SHAPE_TILES) {
    const gm = Math.ceil(M / tm), gn = Math.ceil(N / tn);
    const tiles = gm * gn * Math.max(1, batch);
    const wave = tiles / (Math.ceil(tiles / c.sms) * c.sms);
    const pad = (M * N) / (gm * tm * gn * tn);
    best = Math.max(best, te * wave * pad);
  }
  return c.sustainedOfPeak * best * (K / (K + SHAPE_K0));
}

/**
 * Milliseconds for one [batch x] M x N x K GEMM (2MNK FLOPs per batch), the
 * larger of compute at its shape efficiency and its bytes at bandwidth.
 * `bytesPerElem` 2 for bf16 / fp16. Null when the card is not covered.
 */
export function gemmShapeMs(gpuId: string, M: number, N: number, K: number, batch: number, peakFlopsPerSec: number, bwBytesPerSec: number, bytesPerElem = 2): number | null {
  const e = gemmShapeEfficiency(gpuId, M, N, K, batch);
  if (e == null || !(peakFlopsPerSec > 0)) return null;
  const flops = 2 * M * N * K * Math.max(1, batch);
  const compute = flops / (peakFlopsPerSec * e);
  const bytes = bytesPerElem * (M * K + K * N + M * N) * Math.max(1, batch);
  const memory = bwBytesPerSec > 0 ? bytes / (bwBytesPerSec * SHAPE_BW_EFFICIENCY) : 0;
  return Math.max(compute, memory) * 1e3;
}

/** Milliseconds for `flops` of fused attention on the card at its published utilisation; null when there is none. */
export function attentionMs(gpuId: string, flops: number, peakFlopsPerSec: number): number | null {
  const a = GEMM_SHAPE_CARDS[gpuId]?.attnOfPeak;
  if (!a || !(flops > 0) || !(peakFlopsPerSec > 0)) return null;
  return (flops / (peakFlopsPerSec * a)) * 1e3;
}
