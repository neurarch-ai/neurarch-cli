import { describe, it, expect } from 'vitest';
import { readStartupPlan, readStartupLog, readReceiptInput, buildReceipt, renderReceiptText, predictionFromReport, STARTUP_PLAN_REDUNDANCY_BYTES, type ReceiptPrediction } from './vllmReceipt';

// Fixtures are synthetic, built from the format strings in vLLM's own source:
// maybe_save_startup_plan's payload (vllm/v1/worker/startup_plan.py) and the
// logger lines in gpu_worker.py / gpu_model_runner.py / kv_cache_utils.py.
const GiB = 1024 ** 3;
const FP = '0123456789abcdef';
const plan = (o: Record<string, unknown> = {}) => JSON.stringify({ schema: 1, fingerprint: FP, kv_cache_memory_bytes: Math.round(58.0 * GiB), free_memory_baseline: Math.round(78.5 * GiB), ...o });
const pred: ReceiptPrediction = { kvGib: 58.2, tokens: 476_000, maxConcurrency: 58.1, servedLen: 8192, weightsGib: 14.99, cudaGraphGib: 0.45, cardTotalGib: 79.19, engineVersion: '0.26.0', engineVersionAssumed: false };

const LOG = [
  '(EngineCore pid=1) INFO 07-20 10:00:00 [api_server.py:1] vLLM API server version 0.26.0',
  '(EngineCore pid=1) INFO 07-20 10:00:10 [gpu_model_runner.py:1] Model loading took 14.99 GiB memory and 5.1 seconds',
  '(EngineCore pid=1) INFO 07-20 10:00:20 [gpu_model_runner.py:2] Profiling CUDA graph memory: PIECEWISE=51 (largest=512), FULL=35 (largest=256)',
  '(EngineCore pid=1) INFO 07-20 10:00:30 [gpu_model_runner.py:3] Estimated CUDA graph memory: 0.52 GiB total',
  '(EngineCore pid=1) INFO 07-20 10:00:31 [gpu_worker.py:4] Available KV cache memory: 57.90 GiB',
  '(EngineCore pid=1) INFO 07-20 10:00:31 [kv_cache_utils.py:5] GPU KV cache size: 474,112 tokens',
  '(EngineCore pid=1) INFO 07-20 10:00:31 [kv_cache_utils.py:6] Maximum concurrency for 8,192 tokens per request: 57.88x',
  '(EngineCore pid=1) INFO 07-20 10:00:40 [gpu_worker.py:7] CUDA graph pool memory: 0.49 GiB (actual), 0.52 GiB (estimated), difference: 0.03 GiB (6.1%).',
  '(EngineCore pid=1) INFO 07-20 10:00:41 [gpu_worker.py:8] Free memory on device (79.0/79.19 GiB) on startup. ... Replace gpu_memory_utilization config with `--kv-cache-memory=62173188096` (57.90 GiB) to fit into requested memory, or `--kv-cache-memory=63999999999` (59.60 GiB) to fully utilize gpu memory.',
].join('\n');

describe('readStartupPlan honours vLLM stale-plan rules', () => {
  it('reads a well-formed plan', () => {
    const r = readStartupPlan(plan(), `/root/.cache/vllm/startup_plan/startup_plan_${FP}.json`);
    expect(r.usable).toBe(true);
    expect(r.kvCacheMemoryBytes).toBe(Math.round(58.0 * GiB));
    expect(r.refused).toEqual([]);
  });
  it('refuses another schema, a fingerprint that does not match its name, and non-positive or non-integer sizes', () => {
    expect(readStartupPlan(plan({ schema: 2 })).usable).toBe(false);
    expect(readStartupPlan(plan(), '/x/startup_plan_ffffffffffffffff.json').refused.join(' ')).toMatch(/fingerprint/);
    expect(readStartupPlan(plan({ kv_cache_memory_bytes: 0 })).usable).toBe(false);
    expect(readStartupPlan(plan({ kv_cache_memory_bytes: 1.5 })).usable).toBe(false);
    expect(readStartupPlan(plan({ free_memory_baseline: '78' })).usable).toBe(false);
    expect(readStartupPlan('{not json').usable).toBe(false);
  });
});

describe('readStartupLog', () => {
  it('reads every sizing line', () => {
    const L = readStartupLog(LOG);
    expect(L.vllmVersion).toBe('0.26.0');
    expect(L.availableKvGib).toBe(57.9);
    expect(L.kvCacheTokens).toBe(474_112);
    expect(L.maxConcurrency).toEqual({ tokensPerRequest: 8192, x: 57.88 });
    expect(L.modelLoadingGib).toBe(14.99);
    expect(L.cudaGraphEstimateGib).toBe(0.52);
    expect(L.cudaGraphActualGib).toBe(0.49);
    expect(L.graphCapture).toEqual({ piecewise: { n: 51, largest: 512 }, full: { n: 35, largest: 256 } });
    expect(L.suggestedKvCacheMemoryBytes).toBe(62173188096);
    expect(L.appliedPlan).toBeNull();
  });
  it('knows a boot that applied a plan measured nothing itself', () => {
    const t = `INFO [startup_plan.py:1] Applying persisted startup plan (fingerprint ${FP}): kv_cache_memory_bytes=62277025792 (58.00 GiB), recorded free-memory baseline 78.50 GiB, current 78.60 GiB. Memory profiling will be skipped.`;
    const L = readStartupLog(t);
    expect(L.appliedPlan).toEqual({ fingerprint: FP, kvCacheMemoryBytes: 62277025792 });
    const r = buildReceipt([L], pred);
    expect(r.notes.join(' ')).toMatch(/skipped profiling/);
  });
  it('a plan refused for free memory is said, and the fresh profile is still compared', () => {
    const t = 'INFO Startup plan not applied: current free memory (70.00 GiB) is below the recorded baseline (78.50 GiB); falling back to full memory profiling.\n' + LOG;
    const r = buildReceipt([readStartupLog(t)], pred);
    expect(r.notes.join(' ')).toMatch(/refused it for less free memory/);
    expect(r.rows.find(x => x.what.startsWith('Available KV'))).toBeTruthy();
  });
});

describe('buildReceipt', () => {
  it('puts plan and log figures next to the prediction, with the 150 MiB buffer on the plan side', () => {
    const r = buildReceipt([readReceiptInput(plan(), `startup_plan_${FP}.json`), readReceiptInput(LOG, 'vllm.log')], pred);
    const p = r.rows.find(x => /startup plan/.test(x.what))!;
    expect(p.predicted).toBeCloseTo(58.2 - STARTUP_PLAN_REDUNDANCY_BYTES / GiB, 6);
    expect(p.measured).toBeCloseTo(58.0, 6);
    const kv = r.rows.find(x => x.what.startsWith('Available KV'))!;
    expect(kv.errPct).toBeCloseTo(((58.2 - 57.9) / 57.9) * 100, 6);
    expect(r.rows.find(x => /CUDA graph/.test(x.what))!.measured).toBe(0.52);
    expect(r.compared).toBe(true);
    expect(renderReceiptText(r)).toMatch(/Receipt/);
  });
  it('takes the smallest rank, and refuses a plan recorded on a bigger card', () => {
    const a = readStartupPlan(plan({ kv_cache_memory_bytes: Math.round(30 * GiB) }), `startup_plan_${FP}.json`);
    const b = readStartupPlan(plan({ fingerprint: 'aaaaaaaaaaaaaaaa', kv_cache_memory_bytes: Math.round(29 * GiB) }), 'startup_plan_aaaaaaaaaaaaaaaa.json');
    const r = buildReceipt([a, b], pred);
    expect(r.rows[0].measured).toBeCloseTo(29, 6);
    const big = buildReceipt([readStartupPlan(plan({ free_memory_baseline: Math.round(140 * GiB) }))], pred);
    expect(big.compared).toBe(false);
    expect(big.notes.join(' ')).toMatch(/different card/);
  });
  it('never quotes a refused plan', () => {
    const r = buildReceipt([readStartupPlan(plan({ schema: 0 }))], pred);
    expect(r.rows).toEqual([]);
    expect(r.compared).toBe(false);
  });
  it('says when the log is another release than the prediction', () => {
    const r = buildReceipt([readStartupLog(LOG.replace('0.26.0', '0.32.0'))], pred);
    expect(r.notes.join(' ')).toMatch(/--vllm-version 0\.32\.0/);
  });
  it('does not compare a concurrency line for another length', () => {
    const r = buildReceipt([readStartupLog(LOG)], { ...pred, servedLen: 4096 });
    expect(r.rows.some(x => /concurrency/.test(x.what))).toBe(false);
  });
  it('a --kv-cache-memory boot is not a measurement', () => {
    const t = 'INFO Initial free memory 78.00 GiB, reserved 40.00 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling.\nINFO GPU KV cache size: 300,000 tokens';
    const r = buildReceipt([readStartupLog(t)], pred);
    expect(r.rows).toEqual([]);
    expect(r.notes.join(' ')).toMatch(/not a measurement/);
  });
});

describe('predictionFromReport', () => {
  it('needs vLLM and the engine arithmetic', () => {
    const base = { engine: 'vllm', resolved: { servedLen: 8192, engineVersion: '0.26.0', engineVersionAssumed: false },
      memory: { method: 'engine', kvCapacityGbPerGpu: 62.5, tokenCapacity: 1, maxConcurrentFullLength: 1, weightsGbPerGpu: 16, cardTotalGib: 79.19, reserve: [{ what: 'CUDA graphs', gib: 0.4 }] } };
    expect(predictionFromReport(base)!.cudaGraphGib).toBe(0.4);
    expect(predictionFromReport({ ...base, engine: 'sglang' })).toBeNull();
    expect(predictionFromReport({ ...base, memory: { ...base.memory, method: 'upper-bound' } })).toBeNull();
  });
});
