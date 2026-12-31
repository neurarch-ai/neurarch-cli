/**
 * nonGemmCost: the time a training step spends outside its matmuls and its
 * attention kernel, op by op, from first principles. Opt-in (`nonGemm: true`
 * in `LayoutModelOptions`), priced alongside the GEMM shape model.
 *
 * Every op here moves bytes without doing much arithmetic on them, so its
 * time is
 *
 *     bytes moved / achievable DRAM bandwidth  +  kernels x per-kernel gap
 *
 * and the two inputs that decide the bytes and the kernel count are the op
 * itself and the software stack that runs it:
 *
 *   eager  stock PyTorch + transformers (what our Modal calibration rows ran):
 *          RMSNorm upcasts to fp32 and runs as six or seven kernels each way,
 *          RoPE is rotate_half (neg, cat, two muls, add), SwiGLU is silu then
 *          mul, autograd accumulates each microbatch's weight gradient with a
 *          separate add, and the optimizer recipe casts gradients to fp32 and
 *          copies master weights back to bf16.
 *   fused  Megatron-LM / Transformer Engine fused kernels, torch.compile, or
 *          FlashAttention-era stacks (llm-foundry, torchtitan with compile):
 *          one kernel per norm each way reading and writing bf16, fused RoPE,
 *          fused SwiGLU / bias-GELU, residual adds folded into a neighbour,
 *          weight-gradient accumulation fused into the wgrad GEMM.
 *
 * Byte counts are counted kernel by kernel (one read of every input and one
 * write of every output, bf16 activations, fp32 where the code upcasts); they
 * were not fitted to any measured row. The two hardware constants are cited:
 *
 *   NONGEMM_BW_EFFICIENCY  0.90 of the datasheet DRAM bandwidth: measured
 *          global-memory throughput reached 90% on A100 PCIe (1407 of 1555
 *          GB/s), 91% on H800 PCIe (1862 of 2039) and 92% on RTX 4090 (930 of
 *          1008) in Luo et al., "Dissecting the NVIDIA Hopper Architecture
 *          through Microbenchmarking and Multiple Level Analysis", arXiv
 *          2501.12084, Table 5 (numbers cited, nothing copied).
 *   KERNEL_GAP_US  0.9 microseconds per kernel: NVIDIA's CUDA Graphs blog
 *          (developer.nvidia.com/blog/cuda-graphs) measured a 2.9 us kernel at
 *          3.8 us per kernel when launched back to back on one stream without
 *          a sync, so 0.9 us of each kernel is launch gap the GPU sits idle
 *          for. It is a V100 number; nothing newer is published in that form.
 *          It is a floor: it assumes the CPU keeps ahead of the GPU, which
 *          holds on the rows priced here (the launch-bound H100 2048 x 1
 *          rows are excluded from calibration for that reason).
 */
import type { MLComponent } from '../types';

export type KernelStack = 'eager' | 'fused';

/** Achievable fraction of datasheet DRAM bandwidth for a streaming kernel (arXiv 2501.12084, Table 5). */
export const NONGEMM_BW_EFFICIENCY = 0.9;
/** Idle GPU time per kernel launched back to back without CUDA graphs, microseconds (NVIDIA CUDA Graphs blog, V100). */
export const KERNEL_GAP_US = 0.9;

/** Bytes per element moved forward + backward, and kernels forward + backward, per op and stack. */
export interface OpRate { bytes: number; kernels: number }

export const NONGEMM_RATES: Record<KernelStack, Record<string, OpRate>> = {
  eager: {
    /** transformers' RMSNorm: fwd to(fp32), pow, mean, add+rsqrt, mul, to(bf16), mul weight = 36 B, 7 kernels; bwd 64 B, 10 kernels. */
    rmsNorm: { bytes: 100, kernels: 17 },
    /** torch.nn.LayerNorm: one fused kernel forward, two backward (input grad, weight grad). */
    layerNorm: { bytes: 16, kernels: 3 },
    /** Residual add forward; the gradient summed where the stream forks backward. */
    add: { bytes: 12, kernels: 2 },
    /** Per intermediate element: fwd silu, mul; bwd mul (two grads), silu backward. */
    swiglu: { bytes: 28, kernels: 5 },
    /** Per intermediate element: one GELU kernel each way. */
    gelu: { bytes: 10, kernels: 2 },
    /** Per q / k element: rotate_half (neg, cat), two muls and an add, for q and for k, each way. */
    rope: { bytes: 52, kernels: 22 },
    /** Qwen3 / OLMo-2 style RMSNorm on every q and k head, per q / k element: the RMSNorm count, twice the kernels (q and k). */
    qkNorm: { bytes: 100, kernels: 34 },
    /**
     * Backward only: the q, k, v gradients come out of attention in [B, H, T, hd]
     * and the projections' GEMMs need [B, T, H x hd], so each is copied (read 2 +
     * write 2) per q / k / v element.
     */
    attnLayout: { bytes: 4, kernels: 3 },
    /** Dropout with p > 0: fwd read, write, mask; bwd read grad and mask, write. */
    dropout: { bytes: 10, kernels: 2 },
  },
  fused: {
    /** One kernel forward (read x, write y, bf16), two backward (dx, partial dweight). */
    rmsNorm: { bytes: 10, kernels: 3 },
    layerNorm: { bytes: 12, kernels: 3 },
    /** Same bytes (the residual stream is still written and read); the kernel is folded into the neighbouring norm or bias-dropout-add. */
    add: { bytes: 12, kernels: 0 },
    /** Fused SwiGLU: fwd read gate, up, write 6 B; bwd read grad, gate, up, write two grads 10 B. */
    swiglu: { bytes: 16, kernels: 2 },
    /** Fused bias-GELU: fwd 4 B, bwd 6 B. */
    gelu: { bytes: 10, kernels: 2 },
    /** Fused RoPE: read and write each element once each way. */
    rope: { bytes: 8, kernels: 4 },
    qkNorm: { bytes: 10, kernels: 6 },
    attnLayout: { bytes: 0, kernels: 0 },
    /** Folded into the bias-dropout-add kernel: the mask still moves. */
    dropout: { bytes: 4, kernels: 0 },
  },
};

/**
 * FlashAttention-2's backward with fewer KV heads than query heads writes dK
 * and dV expanded to every query head, then sums them down (read + write of
 * the expanded bf16 tensors, per query element, for k and for v). Same in
 * both stacks: it is in the kernel library, not in the framework.
 */
export const GQA_BWD_BYTES_PER_Q_ELEM = 8;

/**
 * Optimizer step bytes per parameter, once per step.
 *   eager  our calibration scripts' recipe (and the usual mixed-precision
 *          one): bf16 grad cast to fp32 (read 2, write 4), fused AdamW over
 *          fp32 master + two moments (read p, g, m, v 16, write p, m, v 12),
 *          master copied back to bf16 (read 4, write 2) = 40.
 *   fused  Megatron-style main grads already in fp32: AdamW 28 + bf16 copy 6 = 34.
 */
export const OPTIMIZER_BYTES_PER_PARAM: Record<KernelStack, number> = { eager: 40, fused: 34 };

/**
 * Weight-gradient accumulation across microbatches, bytes per parameter per
 * microbatch after the first. Eager autograd adds each microbatch's bf16
 * gradient into `.grad` (read 2 + read 2 + write 2); Megatron's
 * gradient-accumulation fusion and FSDP stacks write it from the wgrad GEMM.
 */
export const GRAD_ACCUM_BYTES_PER_PARAM: Record<KernelStack, number> = { eager: 6, fused: 0 };

/** Kernels per GEMM (forward, input gradient, weight gradient) and per fused attention call (forward; backward preprocess, main, dq convert). */
export const GEMM_KERNELS = 3;
export const ATTN_KERNELS = 4;

export interface NonGemm { bytes: number; kernels: number }

const ATTN = /attention/i;

/**
 * Non-GEMM bytes and kernels for one layer, one sequence, forward + backward.
 * `out` is the layer's output shape (tokens x width), `qkNorm` whether the
 * attention normalises q and k per head (the HF converter does not emit a
 * node for it, so the caller says).
 */
export function nonGemmOf(c: MLComponent, out: number[], stack: KernelStack, qkNorm: boolean): NonGemm {
  if (!out.length) return { bytes: 0, kernels: 0 };
  const R = NONGEMM_RATES[stack];
  const elems = out.reduce((a, b) => a * b, 1);
  const width = out[out.length - 1] || 1;
  const tokens = elems / width;
  const p = (c.params ?? {}) as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === 'number' && v > 0 ? v : null);
  const op = (r: OpRate, n: number) => ({ bytes: r.bytes * n, kernels: r.kernels });
  switch (c.type) {
    case 'rmsNorm': return op(R.rmsNorm, elems);
    case 'layerNorm': return op(R.layerNorm, elems);
    case 'add': return op(R.add, elems);
    case 'dropout': {
      const pr = num(p.p) ?? num(p.rate) ?? 0;
      return pr > 0 ? op(R.dropout, elems) : { bytes: 0, kernels: 0 };
    }
    case 'swiglu': case 'geglu': {
      const I = num(p.intermediateSize) ?? num(p.ffDim) ?? num(p.hiddenFeatures);
      const g = I ? op(R.swiglu, tokens * I) : { bytes: 0, kernels: 0 };
      return { bytes: g.bytes, kernels: g.kernels + 3 * GEMM_KERNELS };
    }
    case 'feedForward': {
      const I = num(p.intermediateSize) ?? num(p.ffDim) ?? num(p.hiddenFeatures);
      const g = I ? op(R.gelu, tokens * I) : { bytes: 0, kernels: 0 };
      return { bytes: g.bytes, kernels: g.kernels + 2 * GEMM_KERNELS };
    }
    case 'linear': return { bytes: 0, kernels: GEMM_KERNELS };
    case 'embedding': {
      // Gather forward; backward zero-fills a dense vocab x dim gradient and
      // accumulates the rows into it. Same in both stacks.
      const V = num(p.vocabSize), D = num(p.embeddingDim) ?? width;
      return { bytes: (V ? V * D * 2 : 0) + tokens * D * 10, kernels: 3 };
    }
    default: {
      if (!ATTN.test(c.type)) return { bytes: 0, kernels: 0 };
      const E = num(p.embedDim) ?? num(p.hiddenDim) ?? width;
      const H = num(p.numHeads);
      if (!H) return { bytes: 0, kernels: 4 * GEMM_KERNELS + ATTN_KERNELS };
      const hd = num(p.headDim) ?? E / H;
      const kv = num(p.numKVHeads) ?? H;
      const qk = tokens * (H + kv) * hd;
      let bytes = R.attnLayout.bytes * tokens * (H + 2 * kv) * hd;
      let kernels = 4 * GEMM_KERNELS + ATTN_KERNELS + R.attnLayout.kernels;
      if (qkNorm) { bytes += R.qkNorm.bytes * qk; kernels += R.qkNorm.kernels; }
      if (kv < H) bytes += GQA_BWD_BYTES_PER_Q_ELEM * tokens * H * hd;
      return { bytes, kernels };
    }
  }
}

/** RoPE for one attention layer (priced only when the model has a rope node). */
export function ropeOf(c: MLComponent, out: number[], stack: KernelStack): NonGemm {
  if (!out.length || !ATTN.test(c.type)) return { bytes: 0, kernels: 0 };
  const p = (c.params ?? {}) as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === 'number' && v > 0 ? v : null);
  const width = out[out.length - 1] || 1;
  const tokens = out.reduce((a, b) => a * b, 1) / width;
  const H = num(p.numHeads);
  if (!H) return { bytes: 0, kernels: 0 };
  const hd = num(p.headDim) ?? (num(p.embedDim) ?? width) / H;
  const kv = num(p.numKVHeads) ?? H;
  const r = NONGEMM_RATES[stack].rope;
  return { bytes: r.bytes * tokens * (H + kv) * hd, kernels: r.kernels };
}

/** Milliseconds for `bytes` and `kernels` on a card with `bwGBs` datasheet bandwidth. */
export function nonGemmMs(bytes: number, kernels: number, bwGBs: number): number {
  if (!(bwGBs > 0)) return 0;
  return (bytes / (bwGBs * 1e9 * NONGEMM_BW_EFFICIENCY)) * 1e3 + (kernels * KERNEL_GAP_US) / 1e3;
}
