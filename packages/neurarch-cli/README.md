# neurarch

The release gate for the open-weight models you run yourself. Before a new
base, launch config or chat template goes live, it checks that what you will
serve is what you tested: the exact weights and code (`scan`), a prompt that
renders the same (`template-check`), a model that fits the GPU (`serve-check`,
`layout`, and the sizing check). It reads published files and your flags and
runs nothing. No account, no weights downloaded, no GPU.

Before a change goes live:

```
npx neurarch scan .                       # every model your code pulls, pinned or not, and what changed since your pin
npx neurarch template-check zai-org/GLM-5.1 --engine vllm   # does vLLM send the prompt the reference sends; --from <sha> for an upstream change
npx neurarch serve-check Qwen/Qwen3-8B --gpu l4 --gpus 4 -- vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 32768   # will this serving launch start
npx neurarch pin-check .                  # Hugging Face downloads not pinned to a commit (Bandit B615), --sarif for code scanning
```

`scan` exits 1 on a high finding, `template-check` when a prompt differs and
`serve-check` when a check blocks, so a CI step stops on them.

**One decision: `neurarch gate`.** The three commands above as one verdict, one
exit code and one record:

```
npx neurarch gate . --gpu l4 --gpus 4 --record gate.json
```

It runs `scan` on the paths, `serve-check` on every launch line those files
contain (on the card you name, or the card a SkyPilot task asks for) and
`template-check` on every model a launch serves. `refuse` (exit 1) is a high
scan finding or a launch that will not start; `review` (exit 0, or 1 with
`--strict`) is something to read; `admit` is nothing above low. `--record`
writes what was checked as JSON
([schema](https://www.neurarch.com/schema/gate-record-v1.json)): each model
with the commit it is pinned to or resolved to, each launch with its card and
the engine release its defaults came from, each prompt comparison, every
finding, and what was not checked and why. A manifest that hands the model to a
runtime as arguments has no launch line: it is scanned, and the record says its
launch was not checked.

Engines beyond vLLM and SGLang: the model a TensorRT-LLM launch
(`trtllm-serve <model>`, pinned with `--hf_revision` or `--revision`), an NVIDIA
NIM container (`NIM_MODEL_PATH` or `NIM_MODEL_NAME` set to `hf://<org>/<repo>`)
or Ollama (`ollama run|pull hf.co/<org>/<repo>[:<quant>]`, a Modelfile
`FROM hf.co/...`) serves is scanned and counted by `pin-check`. Their fit,
layout and prompt rendering are not modelled, so the gate lists each such
launch (and every `llama-server` and TGI launch) under Not checked, and each one
holds the verdict at review. Ollama's `hf.co` reference and NIM's `hf://`
source take no commit; the fix is to download one revision and serve the local
copy.

`--ledger gate-ledger.jsonl` appends one line per run (the verdict, each model's
commit, each launch's engine release and card, each prompt's template hash, the
commit and CI run it ran on); `--ledger https://your-verifier` posts the same
line to a self-hosted verifier (`POST /v1/gate`), where `GET /v1/ledger` reads
it next to the cluster's admission decisions
([line format](https://www.neurarch.com/schema/admission-ledger-v1.json)).

After the verdict it prints **where you stand**: every model the files
reference (file:line), whether it is pinned to a commit, and what the public
daily change record at [neurarch.com/changes](https://www.neurarch.com/changes/)
holds for it (chat template, weights, config, tokenizer, licence or gating, a
removed repository), with dates and a link to the model's page in the record:
since the pin, or over the last 30 days when it is not pinned. A model the
record does not hold, or a record that could not be read, is "not checked"
with the reason, never "no changes", and every "no recorded change" line says
the daily record starts on 2026-10-18. It never changes the verdict or the exit
code. `--json` and `--record` carry it under `standing`; `--no-summary` leaves
it out; `npx neurarch status [paths]` prints it alone.

```
  Where you stand  3 models, 1 pinned to a commit  record: neurarch.com/changes/ (daily since 2026-10-18)
    Alibaba-NLP/gte-base-en-v1.5 not pinned  b.py:2
      1 recorded change in the last 30 days, which an unpinned load picks up: 2026-11-21 remote code
      https://www.neurarch.com/changes-feeds/models/Alibaba-NLP/gte-base-en-v1.5.html
    unsloth/gpt-oss-20b-BF16 @ cc89b3e7fd42 (main has moved)  b.py:3
      1 recorded change since the pin (2025-08-05): 2026-10-05 chat template + tokenizer
      https://www.neurarch.com/changes-feeds/models/unsloth/gpt-oss-20b-BF16.html
    Qwen/Qwen2.5-7B-Instruct not pinned  b.py:4
      no recorded change in the last 30 days (latest 2024-09-19); the daily record starts 2026-10-18
```

`--eval "<command>"` (repeatable) runs the test you already have for the model
(a pytest suite, lm-eval, promptfoo, a script against a staging endpoint)
after the three checks. Exit 0 passes and anything else refuses; a command that
times out (`--eval-timeout`, default 3600 s) or cannot start is not checked,
so the verdict is review at best. The record keeps the command, its exit code,
how long it took and the sha256 of its output; the ledger line keeps only the
digests. The output itself is never stored. When the checks already refuse,
the evals are not run, since they may hold a GPU.

`--override "<reason>"` lets a refuse or review through: the command exits 0,
and the record and the ledger line keep the gate's verdict, exit and reasons
unchanged, with `override: { by, reason, at }` next to them. The text output
says `OVERRIDDEN by <who>: <reason>`. The reason is required (1 to 300
characters, else exit 2). `by` is `GITHUB_ACTOR`, else `GITLAB_USER_LOGIN`,
else `git config user.email`, else `$USER`, recorded as given.
`NEURARCH_OVERRIDE="<reason>"` does the same from a CI variable. In GitHub
Actions and GitLab CI the record names the repository, commit, ref, actor and
run URL from the CI variables; `--repo`, `--commit`, `--ref`, `--by` and
`--run-url` set them by hand.

**The admission record as files: `neurarch ledger export`.**

```
NEURARCH_API_KEY=nrk_... npx neurarch ledger export --since 2026-11-01 --until 2026-11-30 --out november.csv
npx neurarch ledger export --from gate-ledger.jsonl --format json
NEURARCH_API_KEY=nrk_... npx neurarch ledger export --audit-pack audit-2026-11/
```

Reads the hosted record (`GET https://www.neurarch.com/api/v1/ledger`), a
self-hosted verifier's (`--url`), or a local ledger file (`--from`, nothing
sent). `--since` and `--until` are UTC days, both inclusive. The CSV columns are
`received_at, kind, verdict, override_by, override_reason, repo, commit, ref,
by, run_url, models, launches, because`. `--audit-pack DIR` writes
`records.json`, `records.csv` and a `README.md` with the range, counts by kind
and by verdict, and every override with who, when and why.

**What is live: `neurarch ledger live`.**

```
NEURARCH_API_KEY=nrk_... npx neurarch ledger live
npx neurarch ledger live --from gate-ledger.jsonl --json
```

One line per repository and model id: the newest gate run that let the model
through (an admit, or a refuse or review let through with `--override`), with
the commit it was pinned or resolved to, the engine and card a launch named,
who ran it, when and the CI run. A refusal nobody overrode never replaces the
line before it and is printed under it. Same sources as `ledger export`; hosted
it is `GET /api/v1/ledger?view=live`.

Sizing and diagnosis, from a Hugging Face `config.json` (or a traced graph):
what a training job needs (the peak memory at its batch, the smallest card that
holds it, what one run costs), whether a parallel layout is legal and balanced,
and whether the data fits what the config accepts.

```
npx neurarch rightsize jobs.csv          # each past job's request next to what it needed
npx neurarch Qwen/Qwen3-8B --batch 8     # the training peak for one model
npx neurarch oom error.txt --model Qwen/Qwen3-8B --batch 8   # why it ran out of memory, and the least invasive fix
npx neurarch layout Qwen/Qwen3-8B --tp 4 --pp 4 --dp 8 --global-batch 512 --seq-len 4096   # is this parallel split legal and balanced
npx neurarch Qwen/Qwen3-8B --inference --batch 4 --seq-len 4096 --gen 512   # weights + KV cache for a generation job
npx neurarch policy show                  # the repo's .neurarch.yml: severities, budget lines, waivers with owner and expiry
npx neurarch weights-diff ./base ./edited  # which tensors differ, and the shape of each edit
npx neurarch robot-check lerobot/smolvla_libero  # do a robot policy's files agree on how its actions are normalized
npx neurarch bert-base-uncased --seq-len 1024 --tokenizer-size 30524         # does the data fit what the config accepts
```

The memory number is calibrated against measured runs, and every run is public
next to `accelerate estimate-memory`: <https://neurarch.com/memory-calibration.html>.

It also reads any Hugging Face model as an architecture:

```
npx neurarch microsoft/Phi-3-mini-4k-instruct
```

```
microsoft/Phi-3-mini-4k-instruct  phi3 · text-generation

  published (safetensors.total)  3.82B  3,821,079,552
  derived (config.json alone)    3.82B  3,821,111,616
  difference                     +0.00%  within 2%: the reconstruction matches the checkpoint

  layers (198, showing 12; --layers for all)
      1  Input                 Input                 1 × 4096
      2  Embedding             Embedding             1 × 4096 × 3072
      ...

  checks  clean
```

## The number this exists to print

The second one. `derived` is computed from `config.json` alone: the layer graph
is reconstructed from the config, shapes are propagated through it, and the
parameters are counted. `published` is `safetensors.total` from the Hub API,
the scalars actually stored in the weight files.

They come from different places, so the gap between them is the only honest
statement about whether the reconstruction is worth anything. Everything else
the tool prints, the layer table and the checks, is downstream of that.

The tolerance is 2%, chosen before the numbers were looked at because it is
smaller than one layer in every model in the reference set. Agreement across
the published set lives at <https://neurarch.com/m/>.

## What one training run would cost

```
npx neurarch bert-base-uncased --data 3M --gpu h100-80gb
```

```
  one training run over 3,000,000 samples
    quoted          $31  on H100 (80GB), 8.0 h
    fits            T4  A100_40  H100_80  (training peak ~4.2 GB at batch 32, 512 tokens, 1.15x headroom)
    tokens          512 assumed (default 2048, or the context if shorter); --seq-len to change
    attention       SDPA, scores not stored; eager would add 8.4 GB
    derived, not measured: nothing here was trained
```

`--data` is the size of YOUR training set (`3M`, `500k`, `2B`). It is required
for a price, and that is deliberate: with no workload the estimate defaults to
50,000 rows, which is nobody's training set and would make the largest number
on the screen the one nobody stated. Same model, same card, three sizes:

| `--data` | quoted | wall clock |
|---|---|---|
| 50k | $0.59 | 0.1 h |
| 3M | $31 | 8.0 h |
| 40M | $418 | 4.4 days |

`--gpu` is one of `t4`, `l4`, `a10g`, `l40s`, `a100-40g`, `a100-80g`, `h100`,
the same ids `serve-check`, `layout` and `gate` take. The longer spellings
(`a100-40gb`) also work here, and `a100` is refused with both options rather
than resolved by array order.

`--batch 8` sizes the training peak at that batch (default 32). `--attention` is
`sdpa` (the default, and Hugging Face's own), `flash` or `eager`. Only eager
keeps the attention score matrices for backward, so only eager adds them to the
peak; under the other two the line says how many GB eager would add. On a token
model at 2048 tokens that term is most of the activation memory, so it is worth
setting when your training script sets `attn_implementation="eager"`. The
same option is the `attention` field on `POST /api/v1/plan` and the `attention`
column of `rightsize`, so all three size one model the same way.

`--seq-len 8192` sizes a text model at that many tokens per sample. The default
is 2048, or the model's context when that is shorter (BERT: 512). It is not
`max_position_embeddings`: that is the longest input the model accepts, and
Qwen3-0.6B declares 40,960, which put a ~191 GB peak at batch 8 on a model
people fine-tune on one card. At 2048 tokens the same line reads ~21 GB. The
default is the one `rightsize` uses for a blank `seq_len` and the `seq_len`
field on `POST /api/v1/plan` (which the MCP `plan` tool calls), and the line
always says the length it used. `--batch`, `--seq-len` or `--attention` without
`--data` print the training peak with no price.

`--inference` sizes a generation job instead: weights at `--precision` (bf16 by
default; fp16, fp32, int8, int4) plus the KV cache at the last generated token,
`--seq-len` prompt tokens plus `--gen` generated ones (default 256) at `--batch`
(default 1), with the same 1.15x headroom. The KV cache is the same per-token
formula the change record's serving line uses. It has no activation term, and it
prints what that leaves out (the prefill working set and prompt logits, the CUDA
context and any framework reserve). `npx neurarch oom --inference` compares an
error against this peak instead of the training one.

A repo with no safetensors index (InternLM-7B, xlnet-large-cased) has no
published count, so the plain read refuses it. With any sizing flag it is still
sized from `config.json`, under a line saying there was nothing to compare.

Everything in that block is arithmetic over the reconstructed graph at list GPU
prices. Nothing was trained and nothing was measured, which is why the verb is
"quoted": what it is good for is deciding whether to start the run, not
predicting what comes out of it.

## Does the data fit what the config accepts

Some jobs never reach their peak: they are admitted, wait for the card, load the
weights and then index past a table on the first batch. Each of these is
readable from the config before anything is reserved.

```
$ npx neurarch bert-base-uncased --seq-len 1024 --tokenizer-size 30524

  data fit checked: sequence length, tokenizer size
    block Sequences of 1024 tokens are longer than the 512-row position table
          fix: Truncate or chunk to 512 tokens, or pick a model whose context covers 1024.
    block The tokenizer has 30524 ids and the embedding has 30522 rows
          fix: Call model.resize_token_embeddings(len(tokenizer)) before training, and budget for the new rows.
```

| flag | checked against | when it blocks |
|---|---|---|
| `--seq-len N` | the position scheme | past a learned position table (a rotary context only warns: it runs) |
| `--tokenizer-size N` | rows in the token embedding | more tokenizer ids than rows |
| `--classes N` | a `*ForSequenceClassification`-style head in the config, or a graph's final Linear | more labels than the head emits (fewer only warns) |
| `--image-size N` | the patch position table | any other size |
| `--channels N` | the first layer's input channels | any other count |

A field you do not state is not checked, and the output lists what could not be
compared and why, so a clean result never stands in for one nobody ran. A block
sets the exit code to 1. The same check is `data` on `POST /api/v1/check`.

## Which modules a LoRA can sit on

```
npx neurarch Qwen/Qwen3-0.6B --lora-targets
```

```
  LoRA targets   base 596.0M params, 196 linear modules
    attention    r=8 +2.3M (0.38%)  r=16 +4.6M (0.77%)  over 112 modules
                 target_modules=["q_proj","k_proj","v_proj","o_proj"]
    all-linear   r=8 +5.0M (0.85%)  r=16 +10.1M (1.69%)  over 196 modules
                 target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    by role      q_proj 28 · k_proj 28 · v_proj 28 · o_proj 28 · gate 28 · up 28 · down 28
```

Every Linear in the reconstructed graph, with attention opened into its q, k,
v and o projections (GQA's narrower k and v included) and SwiGLU into gate, up
and down. A rank-r adapter adds r x (in + out) per module; the output head is
left out of all-linear, as PEFT does. `--json --lora-targets` returns the
per-module list. It says what each preset costs, not which one trains better.

## Requested vs needed, over your past jobs

```
npx neurarch rightsize jobs.csv --out report.md
```

```
6 jobs, 174 GPU-hours, $507.85 spent; $328.53 of that was reserved capacity no job needed, claiming nothing on 1 row marked under or unknown.
```

For each job in the CSV: what it requested (card x count), what it needed
(the training peak the plan predicts at that batch), the smallest card that
holds it, a verdict, and the dollars a right-sized request would have saved
over the hours the reservation was held.

| verdict | means |
|---|---|
| `right-sized` | the request is the smallest capacity that holds the peak with 1.15x headroom, or one size up |
| `over` | a smaller card or fewer cards would have held it; the saving is priced on the cheapest one that does |
| `under` | the predicted peak does not fit what was requested: the job OOMed or relied on something the graph does not declare. No saving claimed |
| `unknown` | no graph (bad id, unreadable config, a card name it cannot resolve); the row says why. No saving claimed |

The CSV has a header row; column order is free. A sample is in
[`examples/jobs.sample.csv`](examples/jobs.sample.csv):

```csv
job_id,model,gpu,batch,hours,seq_len,lora_rank
ft-qwen-small,Qwen/Qwen3-0.6B,8xH100,8,6,2048,
lora-qwen-8b,Qwen/Qwen3-8B,A100-80,4,12,2048,16
bert-classifier,bert-base-uncased,A100-80,32,3,512,
tinyllama-lora,TinyLlama/TinyLlama-1.1B-Chat-v1.0,H100,8,5,2048,8
phi3-sft,microsoft/Phi-3-mini-4k-instruct,A100-40,8,10,4096,
gpt2-pretrain,openai-community/gpt2,4xA100-80,16,24,1024,
```

| column | required | |
|---|---|---|
| `job_id` | yes | any label |
| `model` | yes | a Hugging Face id, or a path to a `.neurarch.json` graph written by `neurarch-trace` |
| `gpu` | yes | `T4`, `L4`, `A10G`, `A100-40`, `A100-80`, `L40S`, `H100`, `H200`, or a count like `8xH100`. A bare `A100` is refused: the two differ by 2x in memory |
| `gpus` | no | card count, instead of `8xH100` |
| `hours` | yes | wall hours the job held the reservation |
| `batch` | no | per-device batch, default 32 |
| `seq_len` | no | sequence length for token models; default 2048, or the model's context if shorter |
| `lora_rank` | no | size the base frozen in bf16 (2 bytes per parameter) and only adapters (on every Linear but the head) as trainable |
| `attention` | no | `sdpa` (default), `flash` or `eager`. Only eager keeps the attention score matrices for backward |

`--prices prices.json` overrides the default list prices per GPU-hour
(`{"H100": 2.49, "A100-80": 1.79}`); cards it does not name keep theirs, and the
report says which were overridden. `--json` returns every row with the plan's
own `peakGb`, `smallestFitGpu`, `maxBatch` and `twoCardSplit`, plus `upperNeedGb` and
`fit`: a row whose capacity holds the estimate but not the conservative peak (the
estimate x 1.43, at or above the measured peak on 95% of held-out runs) is
`borderline`, says "measure once", and claims as not needed only what the
conservative peak would free.

**Three answers per card.** The training block prints each card green (the
conservative peak with 1.15x headroom fits), yellow `borderline` (the estimate
fits, the conservative peak does not: measure one step first) or red (the estimate
alone is past the card), then the upper bound, the largest batch it fits, and how
many copies of it fit each card and the smallest MIG slice on A100 / H100 (memory
only: compute and bandwidth are not considered). `--json` carries the same as
`cost.peakGbUpper`, `cost.upperBound`, `cost.gpuVerdict`, `cost.maxBatchSafe` and
`cost.shareable`; `cost.gpuFits` is unchanged.

**The memory model.** The peak is `buildPlan`'s training peak under AdamW with
bf16 autocast: weights, gradients and optimizer state plus activations (every
layer's output, the intermediates inside each layer, recurrent gate states, the
largest tensor's backward copy and, under eager attention, stored scores),
fitted on 178 measured runs. Held out one architecture at a time, the median
error is 7% on runs of 1 GB or more and it flagged 113 of the 131 times a run
did not fit a card; on 25 runs at the edge of a 24 GB card measured after the
fit, the median miss is 14%. Inference jobs and other optimizers will differ. A multi-card job
is sized as one model sharded across its cards (FSDP / ZeRO-3): the peak at the
global batch against the summed capacity. Default prices are Modal's on-demand
list prices, the same table the Neurarch app prices training with.

**What it does not know**: data loader memory, custom kernels beyond the
attention column, activation checkpointing (a checkpointed job needs less),
multi-node communication buffers, and throughput: the saving assumes the same
wall hours, so a request cut from 8 cards to 1 is capacity reserved and not
needed, not a promise the same job finishes as fast. The report prints all of
this next to the numbers.

## Is this parallel split legal, balanced, and worth running

```
npx neurarch layout <hf-id | graph.json> --tp 4 --pp 4 --dp 8 --micro 1 --global-batch 512 --seq-len 4096 \
    [--gpu h100] [--gpus 128] [--cp 2] [--ep 8] [--schedule 1f1b|interleaved --virtual 2] \
    [--layers 9,10,10,7] [--zero 1|2|3 | --fsdp] [--recompute] [--fused-ce] [--seq-hist hist.csv] [--json]
```

ByteDance traced five months of its own LLM training ("Understanding
Stragglers in Large Model Training Using What-if Analysis", OSDI 2025,
arXiv:2505.05713): 10.4% of allocated GPU-hours went to stragglers, 42.5% of
jobs ran at least 10% slower than their straggler-free what-if, and machine
problems explained the majority of the slowdown in only 1.7% of straggling
jobs. In 39.3% of jobs the last pipeline stage caused most of it, because it
carries the LM head and the loss on top of an even share of transformer
layers; uneven sequence lengths affected 21.4%, at 1.34x on average. Those are
configuration choices, and all of them are readable from the model before the
job starts.

`layout` checks five things:

1. **Legality** (exit 1): tp x pp x dp x cp against `--gpus`; TP against the
   attention heads, KV heads (a multiple of them is a replication warning),
   hidden and FFN widths; PP against the blocks and `--layers` against the
   block count; global batch = micro x grad-accum x dp; EP against the experts
   and dp x cp; CP against the sequence length; TP past one node.
2. **Stage balance**: a predicted forward + backward time per microbatch for
   every stage, the sum of its layers: each matmul at up to 40% of the card's
   peak, less when it is short (a per-card curve fitted to NeuSight's measured
   kernels on H100, L4, A100, V100 and T4; flat 40% on other cards), plus the
   bytes the memory-bound ops move (norms, elementwise, RoPE, the fp32
   cross-entropy) at 80% of its bandwidth. Embedding on the first stage, LM
   head and loss on the last. The step is the 1F1B or interleaved schedule
   simulated op by op at your microbatch count (a port of Primus's schedule
   simulator), so it prints the predicted slowdown against a perfect split at
   that count, the asymptotic one next to it, and the contiguous `--layers`
   split with the shortest simulated step.
3. **Pipeline bubble**: (p-1)/v over (m + (p-1)/v), and the microbatch count
   that brings it under 15%.
4. **Per-stage memory**: weights, gradients and Adam state for that stage's
   parameters after TP / EP / ZeRO sharding, plus activations for the
   microbatches 1F1B keeps in flight on that stage (four on stage 0 at PP 4,
   one on the last), against the card, with the same calibrated upper bound
   as the training-peak estimate. The stage with the loss also holds the fp32
   copy of the seq x vocab logits and its gradient (`--fused-ce` drops it).
5. **Sequence imbalance across DP ranks**, with `--seq-hist` (CSV of
   `len,count`): the expected slowest rank over the mean, with per-sequence
   work modelled as a*len + b*len^2 from the graph's own FLOPs, against a
   token-packed batch.

Qwen3-8B (151,936-token vocabulary, untied head) at TP 4 x PP 4 x DP 8:

```
$ npx neurarch layout Qwen/Qwen3-8B --tp 4 --pp 4 --dp 8 --micro 1 --global-batch 512 --seq-len 4096 --gpu h100
Parallel layout check: Qwen/Qwen3-8B
  128 GPUs (h100-sxm, 80 GB), 36 blocks, schedule 1f1b, ZeRO 0, 64 microbatches/step, global batch 512

  stage  blocks     extra      params    FLOPs/tok  ms/mb*  mem-bound  vs mean  act/mb  in-flight  peak/GPU    upper  fits
  0      1-9 (9)    embedding   2.36B  11.33 GFLOP      50        11%    0.94x  1.4 GB          4   16.8 GB  24.1 GB  fits
  1      10-18 (9)  -           1.74B  11.33 GFLOP      50        10%    0.94x  1.4 GB          3   12.4 GB  17.8 GB  fits
  2      19-27 (9)  -           1.74B  11.33 GFLOP      50        10%    0.94x  1.4 GB          2   11.1 GB  15.8 GB  fits
  3      28-36 (9)  head+loss   2.36B  15.06 GFLOP      63        12%    1.18x  1.6 GB          1   14.8 GB  21.2 GB  fits
  * predicted fwd+bwd ms per microbatch per GPU: matmuls at up to 40% of peak FLOPs (less for short GEMMs, from a measured curve for this card) plus memory-bound bytes (the mem-bound share) at 80% of memory bandwidth. Not measured.
  Stage 3's peak includes 1.2 GB of fp32 logits and their gradient for the loss (--fused-ce if the loss is fused or chunked).

  Balance: slowest stage 3 at 1.18x the mean stage's predicted time.
  Predicted step at 64 microbatches (1F1B schedule simulated op by op, a port of Primus's simulator): 4171 ms vs 3580 ms balanced, 16.5% slower than a perfect split (17.5% as microbatches grow).
  Rebalanced split 9,10,10,7: 1.05x, predicted 11.9% faster per step at 64 microbatches (3728 ms); 12.5% as microbatches grow.
  Bubble: 4.5% at 64 microbatches/step.

  warn  Stage 3 has 17.5% more predicted time than the mean stage (it also carries the LM head and the loss)
        Per-stage predicted ms per microbatch: 50.4 | 50.3 | 50.3 | 62.8. Every microbatch waits on the slowest stage, so at 64 microbatches per step the predicted step is 16.5% longer than a perfectly balanced split (1F1B schedule simulated op by op, a port of Primus's simulator, m = 64, forward a third of each stage). Predicted from the graph, not measured.
        fix: layersPerStage 9,10,10,7: predicted 11.9% faster steps at 64 microbatches (12.5% as microbatches grow).

  checked: tp-heads, tp-kv-heads, tp-hidden, tp-ffn, tp-node, cp-seq, batch-arithmetic, pp-over-blocks, stage-balance, pipeline-bubble, stage-memory
  skipped world-size: numGpus not given; the product tp x pp x dp x cp is taken as the world size.
  skipped dp-seq-imbalance: no sequence-length histogram given (seqLenHistogram / --seq-hist); padded or packed fixed-length batches are assumed.

  Derived from the graph, not measured. A stage's time is the sum of its layers: each matmul at 40% of the card's peak when long and less when short (a per-card curve fitted to NeuSight's measured kernels on H100, L4, A100, V100 and T4; flat 40% on other cards), plus memory-bound bytes (norms, elementwise ops, RoPE, the fp32 loss) at 80% of its memory bandwidth. Step time comes from simulating the 1F1B or interleaved schedule at this layout's microbatch count. Predicted speedups of a split landed within 5.4 points of measured on 2 and 4 L4 and within 2.3 on 2 H100; absolute step time runs over, by up to 7% on L4 and 27% on H100. Memory uses the same per-layer terms and calibrated upper bound as the training-peak estimate, plus the fp32 logits on the stage with the loss. Nothing here was timed on a GPU.
```

A Llama-3.1-8B layout (128,256-token vocabulary, the ungated
`NousResearch/Meta-Llama-3.1-8B` mirror of the config) with a small global
batch and variable-length data. `hist.csv` is `256,4000 / 1024,3000 /
2048,2000 / 4096,1000`:

```
$ npx neurarch layout NousResearch/Meta-Llama-3.1-8B --tp 4 --pp 4 --dp 8 --micro 1 --global-batch 64 --seq-len 4096 --gpu h100 --seq-hist hist.csv
Parallel layout check: NousResearch/Meta-Llama-3.1-8B
  128 GPUs (h100-sxm, 80 GB), 32 blocks, schedule 1f1b, ZeRO 0, 8 microbatches/step, global batch 64

  stage  blocks     extra      params    FLOPs/tok  ms/mb*  mem-bound  vs mean  act/mb  in-flight  peak/GPU    upper  fits
  0      1-8 (8)    embedding   2.27B  11.28 GFLOP      48        10%    0.95x  1.4 GB          4   16.3 GB  23.4 GB  fits
  1      9-16 (8)   -           1.74B  11.28 GFLOP      48        10%    0.95x  1.3 GB          3   12.4 GB  17.8 GB  fits
  2      17-24 (8)  -           1.74B  11.28 GFLOP      48        10%    0.95x  1.3 GB          2   11.1 GB  15.8 GB  fits
  3      25-32 (8)  head+loss   2.27B  14.43 GFLOP      58        12%    1.16x  1.6 GB          1   14.1 GB  20.1 GB  fits
  * predicted fwd+bwd ms per microbatch per GPU: matmuls at up to 40% of peak FLOPs (less for short GEMMs, from a measured curve for this card) plus memory-bound bytes (the mem-bound share) at 80% of memory bandwidth. Not measured.
  Stage 3's peak includes 1.1 GB of fp32 logits and their gradient for the loss (--fused-ce if the loss is fused or chunked).

  Balance: slowest stage 3 at 1.16x the mean stage's predicted time.
  Predicted step at 8 microbatches (1F1B schedule simulated op by op, a port of Primus's simulator): 611 ms vs 555 ms balanced, 10.0% slower than a perfect split (15.7% as microbatches grow).
  Rebalanced split 9,9,8,6: 1.07x, predicted 8.0% faster per step at 8 microbatches (565 ms); 8.4% as microbatches grow.
  Bubble: 27.3% at 8 microbatches/step (17+ for under 15.0%).
  DP sequence imbalance: slowest rank 1.529x the mean; packed 1.016x (monte-carlo).

  warn  Pipeline bubble is 27.3% of each step
        1F1B with PP 4 and 8 microbatches per step: (p-1) / (m + (p-1)). Every GPU idles this share of the step.
        fix: Use at least 17 microbatches per step (raise grad-accum, lower micro-batch, or lower DP) to bring it under 15.0%; the interleaved schedule also divides it by its virtual stages.
  warn  Uneven sequence lengths make the slowest of 8 DP ranks ~52.9% slower than the mean
        Each rank draws 8 sequences per step from your histogram; work per sequence is modelled as a*len + b*len^2 from this graph's FLOPs (attention is the len^2 term). Every rank waits for the slowest at the gradient all-reduce. Monte Carlo, fixed seed; derived, not measured.
        fix: Pack sequences to a fixed token budget per rank (with per-document attention masking), predicted 1.6%; or bucket by length so ranks in a step draw similar lengths.
  info  Stage 3 has 15.7% more predicted time than the mean stage (it also carries the LM head and the loss)
        Per-stage predicted ms per microbatch: 47.9 | 47.8 | 47.8 | 58.4. Every microbatch waits on the slowest stage, so at 8 microbatches per step the predicted step is 10.0% longer than a perfectly balanced split (1F1B schedule simulated op by op, a port of Primus's simulator, m = 8, forward a third of each stage). Predicted from the graph, not measured.
        fix: layersPerStage 9,9,8,6: predicted 8.0% faster steps at 8 microbatches (8.4% as microbatches grow).

  checked: tp-heads, tp-kv-heads, tp-hidden, tp-ffn, tp-node, cp-seq, batch-arithmetic, pp-over-blocks, stage-balance, pipeline-bubble, stage-memory, dp-seq-imbalance
  skipped world-size: numGpus not given; the product tp x pp x dp x cp is taken as the world size.

  Derived from the graph, not measured. A stage's time is the sum of its layers: each matmul at 40% of the card's peak when long and less when short (a per-card curve fitted to NeuSight's measured kernels on H100, L4, A100, V100 and T4; flat 40% on other cards), plus memory-bound bytes (norms, elementwise ops, RoPE, the fp32 loss) at 80% of its memory bandwidth. Step time comes from simulating the 1F1B or interleaved schedule at this layout's microbatch count. Predicted speedups of a split landed within 5.4 points of measured on 2 and 4 L4 and within 2.3 on 2 H100; absolute step time runs over, by up to 7% on L4 and 27% on H100. Memory uses the same per-layer terms and calibrated upper bound as the training-peak estimate, plus the fp32 logits on the stage with the loss. Nothing here was timed on a GPU.
```

What it is not: a timing. Every ms and every percentage above is predicted
from the graph and the card's datasheet numbers. It was checked against real
runs in `scripts/layout-calibration/` of the main repo: Qwen3-0.6B trained
with 1F1B on 2 and 4 L4s, where the predicted speedup of every split it was
asked about landed within 5.4 points of measured, and Qwen3-4B on 2 H100s,
within 2.3. On the first layout:

```
$ npx neurarch layout Qwen/Qwen3-0.6B --pp 4 --micro 1 --grad-accum 8 --seq-len 2048 --gpu l4
Parallel layout check: Qwen/Qwen3-0.6B
  4 GPUs (l4, 24 GB), 28 blocks, schedule 1f1b, ZeRO 0, 8 microbatches/step, global batch 8

  stage  blocks     extra      params    FLOPs/tok  ms/mb*  mem-bound  vs mean  act/mb  in-flight  peak/GPU    upper  fits
  0      1-7 (7)    embedding    266M  837.1 MFLOP      76        39%    0.77x  0.7 GB          4    7.8 GB  11.2 GB  fits
  1      8-14 (7)   -            110M  837.1 MFLOP      75        38%    0.76x  0.7 GB          3    4.1 GB   5.9 GB  fits
  2      15-21 (7)  -            110M  837.1 MFLOP      75        38%    0.76x  0.7 GB          2    3.5 GB   4.9 GB  fits
  3      22-28 (7)  head+loss    266M   1.77 GFLOP     168        48%    1.70x  0.7 GB          1    9.5 GB  13.6 GB  fits
  * predicted fwd+bwd ms per microbatch per GPU: matmuls at up to 40% of peak FLOPs (less for short GEMMs, from a measured curve for this card) plus memory-bound bytes (the mem-bound share) at 80% of memory bandwidth. Not measured.
  Stage 3's peak includes 2.5 GB of fp32 logits and their gradient for the loss (--fused-ce if the loss is fused or chunked).

  Balance: slowest stage 3 at 1.70x the mean stage's predicted time.
  Predicted step at 8 microbatches (1F1B schedule simulated op by op, a port of Primus's simulator): 1566 ms vs 1082 ms balanced, 44.7% slower than a perfect split (70.3% as microbatches grow).
  Rebalanced split 9,9,9,1: 1.05x, predicted 40.2% faster per step at 8 microbatches (1117 ms); 62.1% as microbatches grow.
  Bubble: 27.3% at 8 microbatches/step (17+ for under 15.0%).

  warn  Stage 3 has 70.3% more predicted time than the mean stage (it also carries the LM head and the loss)
        Per-stage predicted ms per microbatch: 76.2 | 74.8 | 74.8 | 167.5. Every microbatch waits on the slowest stage, so at 8 microbatches per step the predicted step is 44.7% longer than a perfectly balanced split (1F1B schedule simulated op by op, a port of Primus's simulator, m = 8, forward a third of each stage). Predicted from the graph, not measured.
        fix: layersPerStage 9,9,9,1: predicted 40.2% faster steps at 8 microbatches (62.1% as microbatches grow).
  warn  Pipeline bubble is 27.3% of each step
        1F1B with PP 4 and 8 microbatches per step: (p-1) / (m + (p-1)). Every GPU idles this share of the step.
        fix: Use at least 17 microbatches per step (raise grad-accum, lower micro-batch, or lower DP) to bring it under 15.0%; the interleaved schedule also divides it by its virtual stages.
  info  Tied LM head costed on the last stage
        The checkpoint ties the output head to the embedding (151936 x 1024). The weight is shared; the matmul and the loss are not, and under PP the last stage keeps its own copy of the matrix.
        fix: Nothing to change; this says why the last stage is heavier than its block count suggests.

  checked: tp-heads, tp-kv-heads, tp-hidden, tp-ffn, tp-node, cp-seq, batch-arithmetic, pp-over-blocks, stage-balance, pipeline-bubble, stage-memory
  skipped world-size: numGpus not given; the product tp x pp x dp x cp is taken as the world size.
  skipped dp-seq-imbalance: no sequence-length histogram given (seqLenHistogram / --seq-hist); padded or packed fixed-length batches are assumed.

  Derived from the graph, not measured. A stage's time is the sum of its layers: each matmul at 40% of the card's peak when long and less when short (a per-card curve fitted to NeuSight's measured kernels on H100, L4, A100, V100 and T4; flat 40% on other cards), plus memory-bound bytes (norms, elementwise ops, RoPE, the fp32 loss) at 80% of its memory bandwidth. Step time comes from simulating the 1F1B or interleaved schedule at this layout's microbatch count. Predicted speedups of a split landed within 5.4 points of measured on 2 and 4 L4 and within 2.3 on 2 H100; absolute step time runs over, by up to 7% on L4 and 27% on H100. Memory uses the same per-layer terms and calibrated upper bound as the training-peak estimate, plus the fp32 logits on the stage with the loss. Nothing here was timed on a GPU.
```

Measured on 4 L4s: the even split's step took 1478 and 1451 ms (two runs;
predicted 1566), and 9,9,9,1 was 35.3% and 34.4% faster (predicted 40.2%).
The last rank peaked at 9.7 GB on the even split and 7.3 GB on 9,9,9,1
(predicted 9.5 and 7.1).

Where it is off: absolute step time runs over, by 2% to 7% on L4 and 23% to
27% on H100, where long matmuls run well above the 40% the model assumes; it
still overprices the LM head there (head over one block measured at 0.69x and
0.97x the predicted ratio on two models), so the last-stage gap reads a
little high. The byte counts are
for the stock PyTorch / transformers kernels; a stack with fused norms and a
fused loss moves fewer bytes. Calibrate against one short profiled run before
trusting a percentage on a new card.

## Will this serving launch start, and hold what it promises

```
npx neurarch serve-check <hf-id | graph.json> --gpu h100 [--gpus 4] [--engine vllm|sglang|llamacpp] \
    [--vllm-version 0.19.1 | --sglang-version 0.5.22] [--against <old-hf-id>] \
    [--gpu-mem <GiB>] [--gpu-mem-used <GiB>]
    [--sampler temperature=0.7,top_p=0.8] [--receipt <startup plan | dir | vLLM log>] [--json] -- <launch command>
npx neurarch serve-check <hf-id> --gpu l4 --cmd "vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 32768"
```

Cards beyond the app's table: `a40`, `gh200-96g`, `gh200-144g`, `rtx-pro-6000`,
`ascend-910b` (memory only, no CUDA checks). `--gpu-mem <GiB>` sets the card's
total as torch reports it, on top of `--gpu` or alone for any other card;
`--gpu-mem-used <GiB>` is memory other processes already hold; vLLM's
`--kv-cache-memory-bytes` is read from the launch. When the repo publishes
`model.safetensors.index.json`, the weights read from config.json are compared
with its `total_size`, and past 10% apart the published size is used and the
report says so. Multimodal configs are checked on the language model's own
heads, widths and length, not the vision or audio tower's.

`--receipt` prints what vLLM measured next to the prediction. It reads a vLLM
startup plan (`VLLM_ENABLE_STARTUP_PLAN=1`, vLLM 0.26.0 and later, written to
`$VLLM_CACHE_ROOT/startup_plan/startup_plan_<fingerprint>.json`; give the file
or the directory and every rank is read) or a startup log ("Available KV cache
memory", "GPU KV cache size", "Estimated CUDA graph memory", ...). vLLM's own
stale-plan rules hold: a plan with another schema, a fingerprint that does not
match its file name, a non-positive size, or a free-memory baseline above this
card's memory is named and never quoted as a measurement. The fingerprint is a
hash of vLLM's internal config and cannot be recomputed outside vLLM, so the
receipt says it assumes the plan belongs to the launch you gave.

The launch command is the one you would run (`vllm serve ...`,
`python -m sglang.launch_server ...`, `llama-server -m x.gguf ...`). It reads
that, the model's `config.json`, `tokenizer_config.json`, `chat_template.jinja`
and `generation_config.json` from the Hub, and the card. For llama.cpp give the
repo the GGUF was converted from, since a `.gguf` carries no `config.json`; the
GGUF itself (`-m` a local file, or `-hf repo:QUANT` on the Hub, every shard of a
split file) is read by its header only, a few MB over HTTP range requests, so the
weights are the tensor table's real bytes, not a guess from the file name.

Why: across 66,584 public issues in 17 training, fine-tuning and serving repos
(2024 to 2026), the serving trackers grew 1.58x per month, and inside them the
fastest-growing classes are the arithmetic ones: parallel config 3.96x,
quantization / dtype 2.43x, max length and KV cache 2.41x. An empirical study
of 929 inference-engine bugs (Liu et al., arXiv 2506.09713, ACM TOSEM) puts
configuration at 23% of root causes. And serving config changes quality
silently: gpt-oss-120b scored 0.400 against 0.650 on the same weights because
the repo's Jinja template diverges from the harmony training format
([vllm-mlx #568](https://github.com/waybarrios/vllm-mlx/issues/568)); Moonshot
ships a [vendor verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier)
for Kimi K2 because hosts mis-set templates, tool-call schemas and sampling.

What it checks (exit 1 on any `block`):

1. **Parallel**: TP divides the attention heads; TP past the KV heads
   replicates them (warn) or does not divide them (block); TP divides the FFN
   or expert width, and a block-quantized checkpoint's per-rank slice holds
   whole blocks; TP x PP x DP against `--gpus`; expert parallel against the
   expert count; MoE at TP 4+ without EP (info).
2. **Context**: the served length (`--max-model-len`, `--context-length`,
   llama.cpp `-c` per slot) against `max_position_embeddings` scaled by
   `rope_scaling` the way vLLM scales it. vLLM and SGLang refuse to start past
   it, so that is a block; llama.cpp runs with a warning, so that is a warn; a
   learned position table is a block everywhere.
3. **Memory**, with each engine's own arithmetic, ported from its source and
   cited by file and commit:
   - **vLLM**: the KV cache spec per attention type (full, sliding window,
     chunked local, MLA, Mamba / Gated DeltaNet / KDA state, cross attention),
     KV heads replicated once TP passes them, the hybrid grouping and block
     size (a Mamba state sets the attention block size), and the reserve taken
     from total x `--gpu-memory-utilization` before the cache: weights,
     activation peak, non-torch memory and, from 0.20.0, CUDA graphs. The last
     three are measured by vLLM at startup and are estimates here, marked as
     such. It predicts the two lines vLLM prints, "GPU KV cache size: N tokens"
     and "Maximum concurrency for L tokens per request: Xx", and blocks where
     vLLM refuses to start.
   - **Version gates**: `gpu_memory_utilization` 0.9 before 0.20.0 and 0.92
     from it, CUDA graph memory counted from 0.20.0 (both in the 0.20.0 tag,
     though the log line says 0.21), sliding layers holding two batches in
     flight from 0.26.0, the token line printed from concurrency from 0.21.0.
     Without `--vllm-version` the newest release the tables were read from is
     assumed, and the report lists every default it filled in.
   - **SGLang**: its own `mem_fraction_static` formula (512 MB + 1.5 x chunked
     prefill + parallel slack + CUDA graph reserve, 10 GiB floor above 60 GiB)
     and tier defaults, a warn when `--mem-fraction-static` leaves less than
     that, and the KV tokens it would allocate.
   - **llama.cpp**: `-c` allocated up front, sliding-window layers sized the
     way `llama-kv-cache-iswa.cpp` sizes them, weights from the GGUF header.
4. **Quant and dtype vs the card**: each engine release's own
   `get_min_capability()` per method and compressed-tensors scheme, generated
   from vLLM (0.11.0, 0.19.1, 0.32.0, 0.36.0) and SGLang (0.5.22, 1.0.1) source by
   `scripts/gen-serve-engine-tables.mjs`, with the line it came from; methods
   vLLM moved to plugins (GGUF in 0.24.0, bitsandbytes in 0.28.0) name the
   plugin. For vLLM, also: an fp8 KV cache (`--kv-cache-dtype fp8`) on a card
   below sm80 is a block from vLLM 0.24.0 (only the Triton backend is left, and
   it refuses fp8 below sm89), and on sm80 to sm88 it runs through FlashInfer;
   a `--quantization` the checkpoint's `quant_method` does not accept is a block,
   by vLLM's own comparison (an AWQ checkpoint takes `awq_marlin` and `marlin`,
   not `gptq_marlin`; a compressed-tensors checkpoint takes no other name).
   The **vLLM recipe** for the model, when one of the 215 exists: a
   tool-call or reasoning parser that differs, a missing `--trust-remote-code`,
   a release below `min_vllm_version`, a card marked unsupported.
5. **Template and sampling**: a missing or overridden chat template; tool
   choice without a parser (vLLM refuses to start); a thinking template with
   no reasoning parser; sampler defaults the engine will apply against
   `generation_config.json` (vLLM reads it by default, `--generation-config
   vllm` turns that off, llama.cpp never reads it); pad == eos; BOS added twice;
   a short cited list of reported mismatches (gpt-oss Jinja vs harmony, Kimi K2
   tool calls, Qwen3 greedy decoding).
6. **Change** (`--against <old-model>`): which config keys, template and
   recommended sampling changed, and the memory numbers recomputed for both
   under the same flags.

**vLLM 0.34.0 and later.** That release sizes the KV cache differently: the
cache is committed after CUDA graph capture and warmup from the memory actually
free, and `gpu_memory_utilization` defaults to 1.0 (vllm-project/vllm#56492);
the default block size is 64 (#63231). `serve-check --vllm-version 0.34.0` uses
block size 64 and still estimates the KV budget the earlier way, at 0.92, and
says so in the report: upstream measured 4 to 10% more KV tokens than that
default, and 1 to 4% fewer at an explicit utilization. A request that misses the
estimate by less than 10% at the default is a warning there, not a refusal.
Nothing has been fitted to a 0.34 log yet. This is in the repository and not
yet in the release on npm.

Qwen3-8B on four L4s, with a length past the model and a batch the cache cannot hold:

```
$ npx neurarch serve-check Qwen/Qwen3-8B --gpu l4 --gpus 4 -- vllm serve Qwen/Qwen3-8B --tensor-parallel-size 4 --max-model-len 65536 --max-num-seqs 256
  Qwen/Qwen3-8B on vLLM
  TP 4 x PP 1 x DP 1, 4 x l4 (sm89), dtype bf16, weights unquantized, KV cache auto
  served length 65536 (--max-model-len 65536); the model's derived maximum 40960
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 2048 (vllm serve default on L4 (24 GB))

  memory per GPU, predicted: 22.04 GiB x 0.92 = 20.28 GiB
                   - weights 3.81 GiB
                   - activation peak 0.58 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 0.27 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.53 GiB (estimate; vLLM measures this)
                   = KV cache 15.08 GiB: 6,864 blocks of 64 tokens (36 full)
                   36,864 KV bytes per token over the full-length layers; one full-length request 2.25 GiB
                   vLLM would print: GPU KV cache size: 439,296 tokens; Maximum concurrency for 65,536 tokens per request: 6.70x
                   weights: 2 bytes per parameter (16-bit); within 0.0% of the checkpoint's 16.4 GB
                   card total: derived: nvidia-smi 23034 MiB less the 468 MiB gap measured on H100

  block Served length 65536 is past the model's 40960-token context
        The engine refuses to start ("User-specified max_model_len (65536) is greater than the derived max_model_len (40960)") unless VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 is set, and with it set, positions past the trained length are extrapolated.
        fix: Serve at most 40960, or add rope scaling where the model card supports it, with the card's own original length (e.g. --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":F,"original_max_position_embeddings":N},"max_position_embeddings":65536}', with N x F >= 65536; N is the native length the card states, which can be below max_position_embeddings; this engine does not scale max_position_embeddings for YaRN, so it is raised in the same override).
  warn  --max-num-seqs 256, but at most 6 requests fit at the full 65536 tokens
        vLLM's pool would hold 6,864 blocks of 64 tokens; a full-length request takes 1,024. Shorter requests pack more, but once long ones arrive the scheduler preempts or queues past ~6.
        fix: Set the flag to what fits (6), shorten the max length, use an fp8 KV cache, or add GPUs as DP replicas.
  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (22.04 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  The template has a thinking block and no --reasoning-parser is set
        The reasoning text comes back inside message.content instead of reasoning_content, which breaks clients that hide or strip it.
        fix: Add --reasoning-parser qwen3 (the vLLM recipe for Qwen/Qwen3-8B).
        source: github.com/vllm-project/recipes/blob/ccb0ffae52/models/Qwen/Qwen3-8B.yaml
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: gpu-count, tp-heads, tp-kv-heads, tp-ffn, context, quant-support, weights-vs-checkpoint, memory, memory-fit, chat-template, recipe, sampler

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

The FP8 build of Qwen3-30B-A3B at TP 4: the experts are 768 wide, a quarter is
192, and the checkpoint's FP8 blocks are 128 wide:

```
$ npx neurarch serve-check Qwen/Qwen3-30B-A3B-FP8 --gpu h100 --gpus 4 -- vllm serve Qwen/Qwen3-30B-A3B-FP8 --tensor-parallel-size 4 --max-model-len 32768
  Qwen/Qwen3-30B-A3B-FP8 on vLLM
  TP 4 x PP 1 x DP 1, 4 x h100-sxm (sm90), dtype bf16, weights fp8, KV cache auto
  served length 32768 (--max-model-len 32768); the model's derived maximum 40960
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 8192 (vllm serve default on H100 SXM (80 GB))
  default assumed: max_num_seqs 1024 (vllm serve default on H100 SXM (80 GB))

  memory per GPU, predicted: 79.19 GiB x 0.92 = 72.85 GiB
                   - weights 7.25 GiB
                   - activation peak 2.32 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 2.10 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.76 GiB (estimate; vLLM measures this)
                   = KV cache 60.42 GiB: 41,247 blocks of 64 tokens (48 full)
                   24,576 KV bytes per token over the full-length layers; one full-length request 0.75 GiB
                   vLLM would print: GPU KV cache size: 2,639,808 tokens; Maximum concurrency for 32,768 tokens per request: 80.56x
                   weights: fp8 weights (1 byte) with the embedding and LM head kept 16-bit; within 4.0% of the checkpoint's 32.4 GB
                   card total: vLLM log, llm-d-planner accuracy report (H100-80GB "physical 79.19 GiB")

  block TP 4 leaves 192 columns of the expert FFN width per rank, not a multiple of the checkpoint's 128-wide quant block
        The checkpoint is block-quantized (weight_block_size [128, ...]); each rank's slice must hold whole blocks, and vLLM refuses at load ("... is not divisible by weight quantization block_n = 128").
        fix: Use a TP size where 768 / TP is a multiple of 128 and every other TP rule passes: 1, 2; or enable expert parallelism so experts stay whole.
        source: Qwen deployment docs, vLLM FP8 troubleshooting: the same block_n = 128 error, fixed by lower TP or expert parallelism (qwen.readthedocs.io/en/latest/deployment/vllm.html)
  info  MoE with 128 experts at TP 4 without expert parallelism
        Every expert is split 4 ways, so each rank multiplies 192-wide expert slices and all-reduces after every MoE layer. Expert parallelism keeps experts whole and sends tokens to them instead.
        fix: Try --enable-expert-parallel (EP = TP x DP) and compare throughput.
  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (79.19 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  vLLM would log "GPU KV cache size: 2,639,808 tokens" and "Maximum concurrency for 32,768 tokens per request: 80.56x" (predicted)
        Per GPU: budget 79.19 GiB x 0.92 = 72.85 GiB; weights 7.25 GiB + activation peak 2.32 GiB + non-torch (NCCL, CUDA) 2.10 GiB + CUDA graphs 0.76 GiB; KV 60.42 GiB (16-bit). Pool: 48 full layers in blocks of 64 tokens.
  info  The template has a thinking block and no --reasoning-parser is set
        The reasoning text comes back inside message.content instead of reasoning_content, which breaks clients that hide or strip it.
        fix: Add --reasoning-parser qwen3.
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: gpu-count, tp-heads, tp-kv-heads, tp-ffn, tp-quant-group, expert-parallel, context, quant-support, weights-vs-checkpoint, memory, memory-fit, chat-template, sampler
  not checked: recipe: no vLLM recipe for "Qwen/Qwen3-30B-A3B-FP8" in the 216-recipe index (vllm-project/recipes@ccb0ffae52).

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

The same MoE at TP 8, past its 4 KV heads:

```
$ npx neurarch serve-check Qwen/Qwen3-30B-A3B --gpu h100 --gpus 8 -- vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 8 --max-model-len 32768
  Qwen/Qwen3-30B-A3B on vLLM
  TP 8 x PP 1 x DP 1, 8 x h100-sxm (sm90), dtype bf16, weights unquantized, KV cache auto
  served length 32768 (--max-model-len 32768); the model's derived maximum 40960
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 8192 (vllm serve default on H100 SXM (80 GB))
  default assumed: max_num_seqs 1024 (vllm serve default on H100 SXM (80 GB))

  memory per GPU, predicted: 79.19 GiB x 0.92 = 72.85 GiB
                   - weights 7.11 GiB
                   - activation peak 2.32 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 2.10 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.76 GiB (estimate; vLLM measures this)
                   = KV cache 60.57 GiB: 41,346 blocks of 64 tokens (48 full)
                   24,576 KV bytes per token over the full-length layers; one full-length request 0.75 GiB
                   vLLM would print: GPU KV cache size: 2,646,144 tokens; Maximum concurrency for 32,768 tokens per request: 80.75x
                   weights: 2 bytes per parameter (16-bit); within 0.0% of the checkpoint's 61.1 GB
                   card total: vLLM log, llm-d-planner accuracy report (H100-80GB "physical 79.19 GiB")
                   TP 8 is past 4 KV heads: each rank holds 1 full KV head, so KV per GPU stops shrinking at TP 4 (vLLM max(1, kv_heads // tp); NVIDIA/TensorRT-LLM@8e4f13322e heuristics.py max(tp_size, num_key_value_heads))

  warn  TP 8 is past 4 KV heads: each KV head is replicated 2x
        It starts, but every GPU stores a full KV head, so the KV cache per GPU stops shrinking at TP 4: the extra ranks hold copies, not more sequences.
        fix: TP 4 with DP 2 serves more sequences on the same GPUs, if the weights fit at TP 4.
  info  MoE with 128 experts at TP 8 without expert parallelism
        Every expert is split 8 ways, so each rank multiplies 96-wide expert slices and all-reduces after every MoE layer. Expert parallelism keeps experts whole and sends tokens to them instead.
        fix: Try --enable-expert-parallel (EP = TP x DP) and compare throughput.
  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (79.19 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  vLLM would log "GPU KV cache size: 2,646,144 tokens" and "Maximum concurrency for 32,768 tokens per request: 80.75x" (predicted)
        Per GPU: budget 79.19 GiB x 0.92 = 72.85 GiB; weights 7.11 GiB + activation peak 2.32 GiB + non-torch (NCCL, CUDA) 2.10 GiB + CUDA graphs 0.76 GiB; KV 60.57 GiB (16-bit, KV heads replicated past TP). Pool: 48 full layers in blocks of 64 tokens.
  info  The template has a thinking block and no --reasoning-parser is set
        The reasoning text comes back inside message.content instead of reasoning_content, which breaks clients that hide or strip it.
        fix: Add --reasoning-parser qwen3 (the vLLM recipe for Qwen/Qwen3-30B-A3B).
        source: github.com/vllm-project/recipes/blob/ccb0ffae52/models/Qwen/Qwen3-30B-A3B.yaml
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: gpu-count, tp-heads, tp-kv-heads, tp-ffn, expert-parallel, context, quant-support, weights-vs-checkpoint, memory, memory-fit, chat-template, recipe, sampler

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

FP8 on an A100 (sm80): it loads, as weight-only:

```
$ npx neurarch serve-check Qwen/Qwen3-8B --gpu a100-40g -- vllm serve Qwen/Qwen3-8B --quantization fp8 --max-model-len 32768 --reasoning-parser qwen3
  Qwen/Qwen3-8B on vLLM
  TP 1 x PP 1 x DP 1, 1 x a100-40g (sm80), dtype bf16, weights fp8, KV cache auto
  served length 32768 (--max-model-len 32768); the model's derived maximum 40960
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 2048 (vllm serve default on A100 (40 GB))
  default assumed: max_num_seqs 256 (vllm serve default on A100 (40 GB))

  memory per GPU, predicted: 39.54 GiB x 0.92 = 36.38 GiB
                   - weights 8.79 GiB
                   - activation peak 0.58 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 0.27 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.53 GiB (estimate; vLLM measures this)
                   = KV cache 26.21 GiB: 2,982 blocks of 64 tokens (36 full)
                   147,456 KV bytes per token over the full-length layers; one full-length request 4.50 GiB
                   vLLM would print: GPU KV cache size: 190,848 tokens; Maximum concurrency for 32,768 tokens per request: 5.82x
                   weights: fp8 weights (1 byte) with the embedding and LM head kept 16-bit
                   card total: derived: nvidia-smi 40960 MiB less the 468 MiB gap measured on H100

  warn  fp8 on A100 (40 GB) (sm80) is not native: it runs on a fallback kernel
        vLLM v0.36.0 accepts it here (minimum sm75), but native fp8 kernels need sm89+. On this card it runs as weight-only W8A16 through the FP8 Marlin kernel: weights are stored in fp8, the matmuls run in 16 bits, so the memory saving is there and the FP8 compute speedup is not.
        fix: Expect the memory saving and not the speedup; for native fp8 use an sm89+ card.
        source: vLLM docs, FP8 W8A8: "FP8 computation is supported on NVIDIA GPUs with compute capability >= 8.9"; "FP8 models will run on compute capability >= 7.5 (Turing) as weight-only W8A16, utilizing FP8 Marlin" (docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/)
  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (39.54 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  vLLM would log "GPU KV cache size: 190,848 tokens" and "Maximum concurrency for 32,768 tokens per request: 5.82x" (predicted)
        Per GPU: budget 39.54 GiB x 0.92 = 36.38 GiB; weights 8.79 GiB + activation peak 0.58 GiB + non-torch (NCCL, CUDA) 0.27 GiB + CUDA graphs 0.53 GiB; KV 26.21 GiB (16-bit). Pool: 36 full layers in blocks of 64 tokens.
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: gpu-count, tp-heads, tp-kv-heads, context, quant-support, memory, memory-fit, chat-template, recipe, sampler
  not checked: weights-vs-checkpoint: --quantization fp8 changes the weights at load, so the stored size says nothing about what is on the GPU.

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

gpt-oss-20b (MXFP4 experts) on an A100. Current vLLM runs it there through the
Marlin MXFP4 kernel, so this is a warn and not a block; on a T4 it is a block:

```
$ npx neurarch serve-check openai/gpt-oss-20b --gpu a100-80g -- vllm serve openai/gpt-oss-20b --max-num-seqs 64
  openai/gpt-oss-20b on vLLM
  TP 1 x PP 1 x DP 1, 1 x a100-80g (sm80), dtype bf16, weights mxfp4, KV cache auto
  served length 131072 (not set: the engine derives it from the config); the model's derived maximum 131072
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 2048 (vllm serve default on A100 (80 GB))

  memory per GPU, predicted: 79.15 GiB x 0.92 = 72.82 GiB
                   - weights 12.80 GiB
                   - activation peak 0.19 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 0.27 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.36 GiB (estimate; vLLM measures this)
                   = KV cache 59.19 GiB: 40,408 blocks of 64 tokens (12 sliding, 12 full)
                   49,152 KV bytes per token over the full-length layers; one full-length request 3.10 GiB
                   vLLM would print: GPU KV cache size: 2,504,187 tokens; Maximum concurrency for 131,072 tokens per request: 19.10x
                   weights: MXFP4 experts at 4.25 bits (4-bit values plus a shared 8-bit scale per 32) and everything else 16-bit, as gpt-oss's modules_to_not_convert lists; within 0.1% of the checkpoint's 13.8 GB
                   card total: vLLM log "total_gpu_memory (79.15GiB)" on A100-SXM4-80GB (github.com/vllm-project/vllm/issues/18446)
                   12 sliding-window layers (window 128): each holds at most the window plus the tokens in flight, not the whole sequence (vllm-project/vllm@83c9a547bf SlidingWindowSpec)

  warn  mxfp4 on A100 (80 GB) (sm80) is not native: it runs on a fallback kernel
        vLLM v0.36.0 accepts it here (minimum sm80), but native mxfp4 kernels need sm90+. On this card it runs on Ampere and Ada through the Marlin MXFP4 MoE kernel (weight-only), not the Hopper / Blackwell MXFP4 path.
        fix: Expect the memory saving and not the speedup; for native mxfp4 use an sm90+ card.
        source: vLLM gpt-oss recipe: "GPT-OSS works on Ampere devices by default, using the TRITON_ATTN attention backend and Marlin MXFP4 MoE"; the quantization table footnote: "Turing does not support Marlin MXFP4" (docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)
  warn  --max-num-seqs 64, but at most 19 requests fit at the full 131072 tokens
        vLLM's pool would hold 40,408 blocks of 64 tokens; a full-length request takes 2,115. Shorter requests pack more, but once long ones arrive the scheduler preempts or queues past ~19.
        fix: Set the flag to what fits (19), shorten the max length, use an fp8 KV cache, or add GPUs as DP replicas.
  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (79.15 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  gpt-oss: the Jinja chat template in the repo was reported to diverge from the harmony training format (not vLLM)
        Same weights, same payload, same harness: 0.400 on vllm-mlx against 0.650 on Ollama on a 20-task agentic benchmark. The bundled template differs from harmony in developer-block order, tool-call header placement and tool-result wrapping. An engine that renders the Jinja template inherits that; vLLM renders gpt-oss through openai-harmony instead.
        fix: No change needed on this engine; keep it in mind if the deployment moves.
        source: github.com/waybarrios/vllm-mlx/issues/568; vLLM gpt-oss recipe (openai-harmony rendering)
  info  pad_token_id 199999 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: gpu-count, tp-heads, tp-kv-heads, expert-parallel, context, quant-support, weights-vs-checkpoint, memory, memory-fit, chat-template, recipe, known:gpt-oss-jinja-vs-harmony, sampler

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

llama.cpp with `-c` past the model's context, and llama.cpp's own sampling
defaults against the model's:

```
$ npx neurarch serve-check Qwen/Qwen3-8B --gpu l4 -- llama-server -hf unsloth/Qwen3-8B-GGUF:Q4_K_M -c 65536 -ngl 99 -ctk q8_0 -ctv q8_0
  Qwen/Qwen3-8B on llama.cpp
  1 x l4 (sm89), weights Q4_K_M, KV cache q8_0/q8_0
  served length 65536 (-c 65536 (one unified KV buffer, so one sequence may use all of it)); the model's derived maximum 40960

  memory per GPU, predicted: card 24.0 GB, weights 5.02 GB, KV for 65,536 tokens 5.13 GB (allocated up front), total 10.16 GB
                   78,336 KV bytes per token; one full-length sequence 5.13 GB
                   weights: 399 tensors in the GGUF header, mostly Q4_K (file type Q4_K_M), summed at ggml's block sizes (ggml-org/llama.cpp@547208dca ggml-common.h); read from huggingface.co/unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf

  warn  Served length 65536 is past the model's 40960-token context
        llama.cpp runs past n_ctx_train with a warning; rotary positions keep computing, and quality past the trained length is not something the config vouches for.
        fix: Serve at most 40960, or add rope scaling where the model card supports it, with the card's own original length (e.g. --rope-scaling yarn --rope-scale F --yarn-orig-ctx N, with N x F >= 65536; N is the native length the card states, which can be below max_position_embeddings).
  warn  Sampling defaults differ from the model's generation_config.json: temperature 0.8, top_k 40
        temperature 0.8 (recommended 0.6, from llama.cpp default); top_k 40 (recommended 20, from llama.cpp default). Applies to every request that does not send its own value. Model makers have traced host-to-host quality gaps to exactly this (Moonshot: "a significant portion" of discrepancies came from decoding-parameter misuse).
        fix: Pass --temp 0.6 --top-p 0.95 --top-k 20 (llama.cpp does not read generation_config.json).
        source: kimi.com/blog/kimi-vendor-verifier
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.

  checked: context, gguf-header, memory, memory-fit, chat-template, sampler
  not checked: parallel: llama.cpp splits whole layers (and their KV) across GPUs by default (--split-mode layer), so no head or width divisibility applies.
  not checked: quant-support: llama.cpp's CUDA backend runs every GGUF type on these cards; support is not a per-architecture table.
```

Swapping a model behind the same flags:

```
$ npx neurarch serve-check Qwen/Qwen3-8B --gpu h100 --against Qwen/Qwen2.5-7B-Instruct -- vllm serve Qwen/Qwen3-8B --max-model-len 32768 --reasoning-parser qwen3
  Qwen/Qwen3-8B on vLLM
  TP 1 x PP 1 x DP 1, 1 x h100-sxm (sm90), dtype bf16, weights unquantized, KV cache auto
  served length 32768 (--max-model-len 32768); the model's derived maximum 40960
  engine vLLM 0.36.0 (assumed; pass --vllm-version to change)
  default assumed: gpu_memory_utilization 0.92, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)
  default assumed: block size 64 (vLLM >= 0.34.0 default; 16 before)
  default assumed: CUDA graph memory taken from the KV budget (vLLM >= 0.20.0)
  default assumed: max_num_batched_tokens 8192 (vllm serve default on H100 SXM (80 GB))
  default assumed: max_num_seqs 1024 (vllm serve default on H100 SXM (80 GB))

  memory per GPU, predicted: 79.19 GiB x 0.92 = 72.85 GiB
                   - weights 15.26 GiB
                   - activation peak 2.32 GiB (estimate; vLLM measures this)
                   - non-torch (NCCL, CUDA) 0.27 GiB (estimate; vLLM measures this)
                   - CUDA graphs 0.64 GiB (estimate; vLLM measures this)
                   = KV cache 54.37 GiB: 6,185 blocks of 64 tokens (36 full)
                   147,456 KV bytes per token over the full-length layers; one full-length request 4.50 GiB
                   vLLM would print: GPU KV cache size: 395,840 tokens; Maximum concurrency for 32,768 tokens per request: 12.08x
                   weights: 2 bytes per parameter (16-bit); within 0.0% of the checkpoint's 16.4 GB
                   card total: vLLM log, llm-d-planner accuracy report (H100-80GB "physical 79.19 GiB")

  info  vLLM 0.36.0 sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate
        From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (79.19 GiB x 0.92). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.
        source: https://github.com/vllm-project/vllm/pull/56492
  info  vLLM would log "GPU KV cache size: 395,840 tokens" and "Maximum concurrency for 32,768 tokens per request: 12.08x" (predicted)
        Per GPU: budget 79.19 GiB x 0.92 = 72.85 GiB; weights 15.26 GiB + activation peak 2.32 GiB + non-torch (NCCL, CUDA) 0.27 GiB + CUDA graphs 0.64 GiB; KV 54.37 GiB (16-bit). Pool: 36 full layers in blocks of 64 tokens.
  info  pad_token_id 151643 is also an EOS id
        Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.
        fix: For fine-tuning, set a distinct pad token.
  info  model_type: qwen2 -> qwen3
        A different architecture family: the engine loads a different model class, and every family-specific flag (tool-call parser, reasoning parser, chat template) must be re-chosen.
  info  num_hidden_layers: 28 -> 36
        Layer count changes weights and KV per token; PP stage splits must be redone.
  info  hidden_size: 3584 -> 4096
        Width changes weights, the TP divisibility of every linear, and activation memory.
  info  num_attention_heads: 28 -> 32
        Head count changes which TP sizes are legal.
  info  num_key_value_heads: 4 -> 8
        KV heads change KV bytes per token and where TP starts replicating KV.
  info  head_dim: (absent) -> 128
        Head dimension changes KV bytes per token and the attention kernels that apply.
  info  intermediate_size: 18944 -> 12288
        FFN width changes weights and which TP sizes divide it.
  info  vocab_size: 152064 -> 151936
        Vocabulary changes the embedding and LM head; the tokenizer changes with it, so token budgets and stop ids measured on the old model no longer apply.
  info  max_position_embeddings: 32768 -> 40960
        The longest servable length changes; --max-model-len / --context-length may now be past it or leave length unused.
  info  sliding_window: 131072 -> null
        Sliding window changes KV per token at long lengths and which attention backends apply.
  info  chat_template: hash 6aca5d55 -> hash 1bae85c9
        Every chat request renders differently: re-render a reference conversation (with tool calls) and re-run the evals that depend on format.
  info  generation_config.temperature: 0.7 -> 0.6
        The recommended sampling changes; a gateway that pins the old value now overrides the new model's recommendation.
  info  generation_config.top_p: 0.8 -> 0.95
        The recommended sampling changes; a gateway that pins the old value now overrides the new model's recommendation.
  info  generation_config.repetition_penalty: 1.05 -> (absent)
        The recommended sampling changes; a gateway that pins the old value now overrides the new model's recommendation.
  info  weights per GPU: 15.2 GB -> 16.4 GB
        Same engine flags and card, computed for both models.
  info  KV bytes per token per GPU: 57,344 -> 147,456
        Same engine flags and card, computed for both models.
  info  concurrent full-length sequences (upper bound): 31 -> 12
        Same engine flags and card, computed for both models.
  info  derived maximum length: 32768 -> 40960
        Same engine flags and card, computed for both models.

  checked: gpu-count, tp-heads, tp-kv-heads, context, quant-support, weights-vs-checkpoint, memory, memory-fit, chat-template, recipe, sampler, change

  Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine's own arithmetic, ported from its source (vLLM's KV cache groups and blocks, SGLang's mem_fraction_static formula, llama.cpp's sliding-window cells); the terms an engine measures at startup (vLLM's activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. Checked against vLLM's own logged numbers: 16 llm-d-planner H100 runs, KV memory mean absolute error 0.33% (in-sample for one fitted factor); given the KV memory vLLM logged, 21 public logs, token count 1.07% and concurrency 3.95%; end to end on 9 public logs, median 7.63% with outliers past 100%; vision-language launches end to end on 10 public logs, median 5.96%; the CUDA graph term against the estimate vLLM printed, 10 held-out public logs, mean absolute error 0.38 GiB (scripts/serve-check-validation.ts). Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.
```

Every run ends with the basis paragraph, left out above: what is predicted,
what is estimated, and the accuracy below.

How close the prediction is to what vLLM logged, by llm-d-planner's method
(percent error against the engine's own "Available KV cache memory" and "GPU
KV cache size" lines), on public data only and no GPU time
(`npx vite-node --script scripts/serve-check-validation.ts`):

| set | what goes in | quantity | n | mean abs error | median abs error |
| --- | --- | --- | ---: | ---: | ---: |
| A. llm-d-planner's vLLM 0.19.0 runs, H100 | card, flags, config | KV GiB | 16 | 0.33% | 0.13% |
| A | | KV tokens | 6 | 0.12% | 0.13% |
| B. public GitHub issue logs | the KV memory vLLM logged | KV tokens | 21 | 1.07% | 0.01% |
| B | | max concurrency | 21 | 3.95% | 0.02% |
| C. the same logs, end to end | card, flags, config | KV GiB | 9 | 85.89% | 7.63% |
| C | | KV tokens | 11 | 76.20% | 8.69% |

Set A is in-sample for the one fitted constant (16 bytes per sampler logit in
the activation estimate). Set B is out of sample and isolates the ported KV
arithmetic: full attention, sliding window (gemma-2, gemma-3, gpt-oss),
chunked local (Llama 4), Mamba-2 (Nemotron-H), Gated DeltaNet (Qwen3-Next,
Qwen3.5), KDA (Kimi Linear) and Whisper's cross attention all land within
0.6% on tokens; the misses are a gemma-3 run whose scheduler token budget the
flags do not show (concurrency +60%) and two Gated DeltaNet dev builds (+8% and
+13%). Set C is where the estimates show: the median run is within 8%, and the
mean is carried by runs whose startup the flags do not describe (a gpt-oss-120b
run whose CUDA graphs took 9.79 GiB, a Kimi Linear run at 64,000 batched
tokens, a gemma-3 run whose vision encoder is profiled too). For reference,
llm-d-planner reports 7.82% mean absolute error on KV memory and 16.65% on
concurrency for its own planner on vLLM 0.19 / H100.

The quant tables are generated, not kept by hand: `get_min_capability()` per
method and compressed-tensors scheme from vLLM 0.11.0, 0.19.1 and 0.32.0 and
SGLang 0.5.22, each with its commit (`src/utils/serveEngineTables.generated.ts`,
regenerated by `node scripts/gen-serve-engine-tables.mjs --vllm <clone>
--sglang <clone> --recipes <clone>`). Where the two engines disagree on the
same card (SGLang wants sm80 for fp8 and AWQ-Marlin, vLLM sm75) the finding
says so. Whether a method runs natively or on a fallback kernel (fp8 on sm80
runs weight-only through FP8 Marlin, MXFP4 on sm80 through Marlin, NVFP4 below
sm100 weight-only) is from vLLM's docs, which the registry does not encode.
GGUF tensor bytes use ggml's block sizes; llama.cpp's sampler defaults come
from its [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

What it is not: a launch. vLLM measures its activation peak, non-torch memory
and CUDA graph pool at startup; here they are estimates, labelled in the
output. A card's usable total is a logged value for H100 and A100-80GB and is
derived from nvidia-smi for the rest. Template checks read files and do not
render a conversation, so "no template finding" does not prove two stacks
produce the same prompt. Not covered: TensorRT-LLM (whose
`free_gpu_memory_fraction` is a share of free memory after weights, not of the
card), SGLang's separate sliding-window and Mamba pools, sparse-attention
indexer caches (DeepSeek V3.2 / V4), multimodal encoder profiling,
attention-backend numerics, LoRA adapters, speculative decoding, disaggregated
prefill / decode, and anything about throughput or latency.

## A policy the repo checks in: `.neurarch.yml`, waivers, baselines, SARIF

Every check above prints what it computed. A `.neurarch.yml` at the repository
root says what this repository does about it: which findings block, which are
accepted until a date by a named owner, which were already there before
anyone looked, and what budget a run may not cross. The same file is read by
the CLI, by the SkyPilot admin policy and by the SLURM helper, through one
engine (`src/utils/policy/`), so a CI check and an admission decision over the
same file cannot disagree. With no policy file, no baseline and no policy
flag, nothing here runs and the CLI behaves exactly as before.

```yaml
# yaml-language-server: $schema=https://neurarch.com/schema/neurarch-policy-v1.json
version: 1
extends: [neurarch>recommended]       # neurarch>strict | neurarch>advisory | local>path | github>org/repo//path.yml#tag
defaults:
  gpu: h100                           # used when the command names no --gpu
  seq_len: 4096                       # used when the command names no --seq-len
budget:
  cards_allowed: [h100, h200]         # also max_params: 70B, max_cost_per_run_usd: 2000
rules:
  layout/pipeline-bubble: block       # off | info | warn | block; "memory/*" and "*" re-level warnings and blocks
waivers:
  - rule: layout/stage-imbalance
    owner: "@li"
    reason: "LM head stage measured at 1.17x on the cluster; rebalance lands with the v2 recipe"
    expires: 2026-12-15
  - rule: serve/context-over-derived
    model: "Qwen/*"                   # scope: model, path and cluster globs
    owner: "@ana"
    reason: "YaRN x4 validated to 131k on our eval set"
```

The schema is published at
[neurarch.com/schema/neurarch-policy-v1.json](https://neurarch.com/schema/neurarch-policy-v1.json)
(`npx neurarch policy schema` prints it); `examples/.neurarch.yml` has every
field. `npx neurarch policy show` is the effective policy after presets, with
each waiver's dates and where they came from:

```
$ npx neurarch policy show
.neurarch.yml  extends neurarch>recommended
  defaults  gpu=h100  seq_len=4096
  budget    cards_allowed=h100,h200
  rule      layout/pipeline-bubble: block
  waiver    layout/stage-imbalance  owner=@li  created 2026-10-14 (git-blame)  in force until 2026-12-15
  waiver    serve/context-over-derived model=Qwen/*  owner=@ana  created 2026-10-18 (git-blame)  in force until 2026-11-17 (defaulted: created + 30 days)
  info      policy/waiver-expiry-defaulted: Waiver for serve/context-over-derived has no expiry: it applies until 2026-11-17 (created + 30 days)
```

A check run under it prints its own report unchanged, then what the policy
decided and why the exit code is what it is:

```
$ npx neurarch layout Qwen/Qwen3-8B --tp 4 --pp 8 --dp 4 --micro 1 --global-batch 512 --source train.sh
  policy default: --gpu h100 (from .neurarch.yml)
  policy default: --seq-len 4096 (from .neurarch.yml)
Parallel layout check: Qwen/Qwen3-8B
  ...
  policy  policy .neurarch.yml (extends neurarch>recommended)
    warn  layout/uneven-default-split: 36 layers do not divide evenly into PP 8
    warn  layout/stage-imbalance: Stage 7 has 46.2% more predicted time than the mean stage (it also carries the LM head and the loss)  [waived by @li until 2026-12-15]
           reason: LM head stage measured at 1.17x on the cluster; rebalance lands with the v2 recipe
    info  policy/waiver-expiry-defaulted: Waiver for serve/context-over-derived has no expiry: it applies until 2026-11-17 (created + 30 days)
    nothing blocks, 1 waived: exit 0
```

**Waivers never last forever.** Trivy and Snyk both treat a waiver with no
expiry as permanent. Here a missing or unreadable `expires` is `created + 30
days`, and an info finding says the default was taken. A missing `created` is
the git blame date of the waiver's line, else the date the first run saw it
(recorded in `.neurarch/waivers-seen.json`, so it does not move; commit it),
never "now", which would renew the waiver on every run. A waiver with no
`owner` or no `reason` does not apply, and says so. An expired waiver brings
its finding back and is a finding itself (`policy/waiver-expired`, a block
under `neurarch>strict`). A waiver is in force through its expiry day (UTC).
Findings about the policy file cannot themselves be waived.

**Inline waivers** go in the file the run was checked from (`--source`): a
launch script, an sbatch file, a recipe. Same fields, same engine, dated by git
blame of the comment's line, scoped to that file:

```bash
# neurarch-ignore: serve/context-over-derived reason="YaRN validated to 64k" owner=@ana expires=2026-12-01
vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 65536   # neurarch-ignore: serve/rope-static,serve/kv-under-one-sequence owner=ops reason='canary only'
```

**Baselines** judge only what is new. `npx neurarch baseline <check ...>` runs
the check and writes what it found to `.neurarch/baseline.json` (rule id plus a
fingerprint over the checker, rule, model, source file and the finding's title
with numbers removed, so a re-estimate of a known problem is not "new"). Later
runs report and fail on new findings only; `--all` shows the rest:

```
$ npx neurarch baseline layout Qwen/Qwen3-8B --tp 4 --pp 8 --dp 4 --micro 1 --global-batch 512 --source train.sh
  baseline  2 findings from this run written to .neurarch/baseline.json (2 in the file). Later runs fail only on new ones; --all shows every one.

$ npx neurarch layout Qwen/Qwen3-8B --tp 3 --pp 8 --dp 4 --micro 1 --global-batch 512 --source train.sh
  ...
  policy  policy .neurarch.yml (extends neurarch>recommended), baseline .neurarch/baseline.json
    block layout/tp-heads: TP 3 does not divide 32 attention heads
    block layout/tp-kv-heads: TP 3 neither divides nor is a multiple of 8 KV heads
    block layout/tp-hidden: TP 3 does not divide hidden size 4096
    3 blocking, 1 waived, 2 in baseline (2 not shown; --all to show): exit 1
```

**SARIF 2.1.0** for every check (`layout`, `serve-check`, the main check's data
fit, memory plan, lint and change gate, the budget lines and the policy's own
findings): `--sarif out.sarif`. Each rule carries full metadata; each result
carries `partialFingerprints.primaryLocationLineHash`, computed with GitHub's
own algorithm (ported from codeql-action, MIT), so an API upload deduplicates
like an Action upload, plus `neurarchFinding/v1`. A waived finding stays in the
file with a `suppressions` entry (owner, reason, expiry). GitHub shows a pull
request alert only on a line the pull request changed, and these findings are
about a whole launch, so results anchor to a changed line in `--source` when
`--changed-lines` is given (a `git diff -U0` file, or `path:3-5,9`), preferring
one that names the flag (`--tp`, `--max-model-len`, the model id), and
otherwise to the line that names the flag or the model.
`examples/github-precheck.yml` is a complete workflow with
`github/codeql-action/upload-sarif`:

```yaml
- run: git diff -U0 "origin/${{ github.base_ref }}...HEAD" > changes.diff
- run: |
    mkdir -p sarif
    npx --yes neurarch layout Qwen/Qwen3-8B --tp 4 --pp 4 --dp 8 --micro 1 --global-batch 512 \
      --source recipes/qwen3/train.sh --changed-lines changes.diff --sarif sarif/layout.sarif
- uses: github/codeql-action/upload-sarif@74c1aea9df7c0f02e9b7bfe4a8935abf2e5e3aa6 # v3.39.5
  if: always()
  with:
    sarif_file: sarif
```

Flags on every check: `--policy <file>` (default: the nearest `.neurarch.yml`
up to the repo root, or `NEURARCH_POLICY`), `--no-policy`, `--sarif <file>`,
`--source <file>`, `--changed-lines <diff | spec>`, `--cluster <name>` (or
`NEURARCH_CLUSTER`, `SLURM_CLUSTER_NAME`), `--baseline <file>`, `--all`. A
policy file that cannot be read stops the run with exit 2 and the reasons: a
policy read halfway is one nobody wrote. `npx neurarch policy validate` checks
it alone. Presets are fetched only for `github>` references (raw.githubusercontent.com,
`GITHUB_TOKEN` when set); `neurarch>` presets are built in.

## A record someone else can verify: `--attest`, `--cyclonedx`

```
npx neurarch serve-check Qwen/Qwen3-8B --gpu l4 --gpus 4 \
  --attest precheck.intoto.json --cyclonedx precheck.cdx.json \
  -- vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 32768
npx neurarch layout ./graph.json --tp 4 --pp 2 --dp 8 --attest r.json --model-dir ./checkpoint
npx neurarch policy apply --json --attest r.json --model-dir ./checkpoint < findings.json
```

`--attest` (on the main check, `layout`, `serve-check` and `policy apply`)
writes an [in-toto Statement v1](https://github.com/in-toto/attestation/blob/main/spec/v1/statement.md)
with in-toto's own [test-result](https://github.com/in-toto/attestation/blob/main/spec/predicates/test-result.md)
predicate: `result` (`PASSED`, `WARNED`, `FAILED`; `FAILED` whenever the run
exits non-zero), `passedTests` / `warnedTests` / `failedTests` by rule id, and
in `configuration` the CLI version and the sha256 of every file whose code or
tables decided the verdict (the bundles, the repo's `.neurarch.yml`, the
`--source` file). The verdicts, findings and the command line sit in one
extension field, `neurarchPrecheck`, described by
<https://neurarch.com/schema/precheck-attestation-v1.json>.

The subjects are the model's files, hashed and named the way OpenSSF
[model-transparency](https://github.com/sigstore/model-transparency)
(`model_signing`) does it, and the first subject is the root digest
`model_signing sign` signs, so a model signature and a pre-check record point
at the same bytes. `--model-dir` hashes a local copy; without it a Hub id is
read at the commit `main` points to (LFS files by their recorded sha256, small
files downloaded and hashed), and a graph file is its own subject.

The output is deterministic: keys sorted, no clock. A time appears only with
`--attest-time <RFC 3339>`, a URL only with `--attest-url`, so two runs over
the same inputs write the same bytes and a record can be diffed and signed.
`examples/github-attest.yml` signs it with `actions/attest`, after which
`gh attestation verify <model file> -R <owner>/<repo> --predicate-type https://in-toto.io/attestation/test-result/v0.1`
finds it.

`--cyclonedx` writes a CycloneDX 1.6 BOM with one `machine-learning-model`
component (its files as `file` components with SHA-256 hashes) carrying the
verdicts as `neurarch:` properties: `neurarch:training:peak_gb`,
`neurarch:training:smallest_card`, `neurarch:serve:verdict`,
`neurarch:layout:verdict` and the rest listed in
`src/utils/attestation/index.ts`. A fragment to merge into the BOM your SBOM
tool already writes; valid against the official 1.6 schema on its own.

## weights-diff: what differs between two local checkpoints

```
npx neurarch weights-diff <a> <b> [--json] [--max-tensors N]
```

`<a>` and `<b>` are `.safetensors` files or directories of them. It hashes every tensor and, for each
changed 2-D tensor, reads both sides' values to say how many columns and rows moved, how large the
change is against the tensor's norm, and how much of it one rank-1 component explains. Everything is
read on your machine. Exit code is 0 when the weights match and 1 when they differ, so it can gate a
promotion.

Each checkpoint also gets a digest that survives re-sharding. Post it as `weights_digest` to the
self-hosted `POST /v1/outcome` and the ledger can say when one model name ran as two sets of bytes.

It reports which values differ. It says nothing about what the difference does to behaviour.

## robot-check: will a LeRobot policy's actions mean what they meant in training

```
npx neurarch robot-check <hf-id[@revision] | checkpoint-dir> [--no-dataset] [--json]
```

A LeRobot policy outputs normalized actions. What the robot executes is those numbers after the
postprocessor unnormalizes them, with statistics stored outside the weights. Swap the statistics and
every action moves while the weights stay byte-identical; one published measurement
(arXiv 2606.03724) has LIBERO-Goal falling from 28/28 to 2/28 under such a swap.

It reads `config.json`, `policy_preprocessor.json`, `policy_postprocessor.json`, the statistics files
they point at, and the training dataset's `meta/stats.json` named in `train_config.json`, at one
commit. It blocks on: a pipeline that normalizes with no statistics file; a statistics file that is
referenced but missing; statistics stored only under keys the runtime never looks up (such as
`so100.buffer.action.mean`, which LeRobot passes through unchanged, with no error); a normalization
mode whose statistics are absent; an action dimension that disagrees with `config.json`; a NaN or
infinite statistic; a preprocessor and postprocessor that disagree on the action statistics or mode;
a preprocessor that normalizes actions with no step in the postprocessor to unnormalize them; and a
`state_file` that is an absolute path or climbs out of the checkpoint with `..` (LeRobot joins it onto
the checkpoint directory and loads whatever is at that path). It warns on statistics that drift from
the named dataset, statistics padded to `max_action_dim`, a camera key declared as STATE, a missing
postprocessor (expected for a value or reward model), the pre-processor legacy format (LeRobot 0.6 and
later need it migrated), and a policy-specific normalization step it does not model (GR00T, MolmoAct2,
G05 ship their own): those are a warning, never a pass, because their statistics were not checked.

Every file is treated as untrusted input: a safetensors header over the format's own 100 MB limit, or
an offset outside the file, is refused before anything is allocated, and nothing over 64 MB is read.

Exit code 0 on pass or warn, 1 on block, 3 when a file could not be read: an unread file is never a
pass. A base checkpoint you are about to fine-tune blocks by design, because it carries no statistics
yet.

It runs no model and says nothing about whether the policy succeeds at its task.

## scan: a dependency scan for the models your code pulls

```bash
npx neurarch scan [paths...] [--json] [--no-template] [--fix] [--cyclonedx out.cdx.json]
```

Reads the same files `pin-check` reads and keeps every model download, pinned or not. For each model it reads the Hub API at your pinned commit and at `main`, the recorded change history at [neurarch.com/changes](https://www.neurarch.com/changes/), and, when the pin has moved, renders the chat template at both commits. Findings come in three lanes, and the lanes are never mixed:

- **security**: Python the loader runs from the repository (`auto_map` with `trust_remote_code`) that is unpinned, changed since your pin, or lives in another repository; weights available only in pickle formats.
- **behavior**: upstream changes since your pin to the template, tokenizer, EOS or generation defaults. Not vulnerabilities: what the model receives changed.
- **hygiene**: downloads not pinned to a commit.

Output on a four-line sample (2026-11-17, live Hub and the published feed, trimmed):

```
  nomic-ai/nomic-embed-text-v1.5 @ 91d2d6bfdddf
    high   security Its auto_map imports code from nomic-ai/nomic-bert-2048. Loaded with trust_remote_code=True,
                    transformers pins that code only with code_revision=; revision= alone pins
                    nomic-ai/nomic-embed-text-v1.5 and still loads the other repository's main.
  Qwen/Qwen3-8B @ e8bbd8252970
    high   behavior Qwen3-8B: the chat template changed and renders differently (tool-call-parts) ... (2025-05-19).
```

The cross-repository rule is transformers' own code: `dynamic_module_utils.get_class_from_dynamic_module` fills `code_revision` from `revision` only when the code sits in the same repository ([v4.57.1, lines 595 to 602](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/dynamic_module_utils.py#L595-L602)). On 2026-11-17, 150 of the 608 models we track ran code from their repository; 17 of the 150 tracked models that run code from their repository load it from another one.

For a pinned model whose `main` has moved, the scan compares the two revisions file by file, by content hash, and says which kind of file differs: weights (`weights-changed`, high), tokenizer or config (`files-changed`), the licence text (`licence-file-changed`), or nothing but the README (`pin-behind-docs-only`: moving the pin loads the same weights, tokenizer, config and code). A safetensors copy added next to an existing weight file is not counted as a change. On NeMo-Retriever at `ebc87c9` (2026-11-20), 12 of the 28 pins were behind `main`: 8 were README-only, and 4 had changed code, config, chat template or licence text.

**LoRA adapters.** An adapter is read where it is named: `PeftModel.from_pretrained(base, "org/adapter")`, vLLM `--lora-modules name=org/adapter`, SGLang `--lora-paths`, and an exported `adapter_config.json` in the tree. For each one the scan reads the tensor names in the adapter's and the base's safetensors headers (range requests; no weights are downloaded, nothing is run) and compares the adapter's target modules with the modules the base checkpoint has:

- `adapter-noop-wrapper`: the adapter's modules are named without the `language_model` level the base keeps them under. vLLM loaded such an adapter without an error and applied none of it through 0.32.0, and applies it from 0.33.0 ([vllm#34186](https://github.com/vllm-project/vllm/issues/34186), fixed by #62224). High when the file pins a vLLM version before 0.33.0 (an image tag or a pip pin in the same file), medium when the version is not in the file.
- `adapter-no-match`: none of the adapter's target modules exists in the base.
- `adapter-base-differs`: the launch line serves the adapter on a different id than its `adapter_config.json` names.
- `adapter-base-unpinned` (low): the adapter's config names its base without a commit.

Measured on 2026-11-20 against the 600 most-downloaded Hub adapters: of the 379 that could be read, 20 carry the `language_model` signature, 16 of them on Qwen3.5 bases. The scan flags all 20 and none of 50 controls. None was run on vLLM here; the claim about engine behavior is the engine's own issue tracker's. `--no-adapter` skips the check.

**Deployment manifests.** A model named only in a manifest is read in the
spelling its tool uses: an `hf://owner/model[:revision]` address (KServe
`storageUri`, KServe `LLMInferenceService`, llm-d `modelArtifacts`), a flag
inside a YAML list or a split `entrypoint:` and `command:` (`--model_id` for the
KServe Hugging Face runtime, `--model-path` for SGLang), `model_source` (Ray
Serve) and `modelURL` (the vLLM production stack's values). The fix is written
the way that format takes a commit (`hf://owner/model:<sha>`,
`--model_revision=<sha>`, an entry in `vllmConfig.extraArgs`). Measured on
2026-11-25 on 214 public manifests from GitHub code search: 154 name a Hub
model on a line that is not commented out, and the scan read a model from 28 of
them before these readers and from all 154 after. The yardstick is a regular
expression, not a hand count; the other 60 files keep the model in a template
value, an OCI image or a volume, or name none.

**The engine is a dependency too.** When a file states its vLLM version (an
image tag, a `vllm==` pin), `scan` lists what later vLLM release notes record
for the model family that file serves (tool calling, prompt rendering, adapter
loading, quantization) and the breaking changes and removals since, each with
its pull request. The rows come from
<https://www.neurarch.com/engine-changes/vllm.json>, built from vLLM's own
release notes (31 releases in 2026). It says what the notes say changed, never
whether your outputs change, and it never blocks. `--no-engine` skips it.
SGLang has the same record (`/engine-changes/sglang.json`, from its 2026
releases) and an SGLang launch gets the same note. Both records are refreshed
daily.

**Host retirement dates.** When Together AI or Tinker removes a model the scan
found from serverless inference, fine-tuning or training, `scan` says so with
the date and the host's suggested replacement, read daily from each host's
deprecations page (<https://www.neurarch.com/retirements/index.json>). Always
low: your own copy of the model is unaffected; it matters if you fine-tune or
serve it there.

Where the model id or commit lives elsewhere, it is still read: module constants (`MODEL_ID = "..."` then `from_pretrained(MODEL_ID, revision=REV)`), pin tables (a dict that maps repo ids to commits, such as the `HF_MODEL_REVISIONS` table in NVIDIA's NeMo-Retriever, where the scan read 3 models before and 31 after, 28 of them pinned), metadata records with a Hub id and a commit (MTEB's `ModelMeta(name=..., revision=...)`), and serving env vars in Kubernetes manifests, compose files and Dockerfiles (`MODEL_ID`, `REVISION`, as TGI and TEI read them). An env-only reference gets no remote-code finding unless the file sets `TRUST_REMOTE_CODE`, because those images run their own implementation, not the repository's Python. A `config.json` that names a Hub repository as its attention implementation (`_attn_implementation_internal`) is a security finding: transformers before 5.3.0 downloads and runs that repository's code (CVE-2026-4372). An id that reaches the load as a default value is read too and marked as one in the output: a parameter default (`def __init__(self, model_name="org/model")`), an argparse default read as `args.model_name`, an instance attribute, an `os.getenv("MODEL", "org/model")` fallback. `--fix` lists these instead of editing them, because a pin written at that call would apply to whatever id a caller passes. LangChain and LlamaIndex `HuggingFaceEmbedding(s)` are read, with the pin LangChain keeps in `model_kwargs`. Measured on 353 public files that name a model importing code from another repository (sampled 2026-11-17): the model is reported in 241, up from 204 before these were read. The rest pass the id through a registry dict, a list, or another file before the load; that is not followed yet. A Python load that does not pass `trust_remote_code` gets no remote-code finding, the same as a serving image without `TRUST_REMOTE_CODE`: `AutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5")` runs none of that repository's Python, and was reported as high before 0.4.1.

`--fix` holds the code you run today. Where a model imports code from another repository it adds `code_revision=` at that repository's current commit (for sentence-transformers, inside `model_kwargs` and `config_kwargs`, merged into a literal dict if one is there), and where a remote-code load is not pinned it adds `revision=` at the model's current commit. Nothing you run changes on the day; it stops changing underneath you. Python calls and `vllm serve` lines are edited in place; a `**kwargs` call, a dict built elsewhere, a notebook, a metadata record or an env var is listed with the exact value to add, never guessed. Review with `git diff`; in CI, hand the working tree to a pull-request action.

`--cyclonedx out.cdx.json` writes a CycloneDX 1.6 BOM (validated against the 1.6 JSON schema): one `machine-learning-model` component per model with a `pkg:huggingface/<id>@<commit>` purl, each cross-repository code repository as a dependency, and each finding as a vulnerability entry carrying its lane and the recommendation it is evidence for: NIST SP 800-218A PW.4.4 (verify acquired AI models, including configuration parameters, and scan them before use), PS.3.1 / PS.3.2 (inventory and provenance), and NIST AI 600-1 GV-1.6-003 (record versions of underlying models). These are recommendations; the BOM says so, and is evidence toward them, not a certification.

Exit 1 when any finding is high. Network: huggingface.co and www.neurarch.com; only public model ids are requested, nothing from the scanned repository is sent. Set `HF_TOKEN` for gated repos.

## watch: what changed upstream since your pin

```bash
npx neurarch watch [paths...] [--json] [--since YYYY-MM-DD] [--github-issue] [--fail-on kinds]
```


For running on a schedule. It finds the models your code pulls with the same reader as `scan`, and for each one pinned to a commit lists what the change record at [neurarch.com/changes](https://www.neurarch.com/changes/) holds for it after that commit's date. Each event has its date, what changed, the record's link and the files that pin the model (`path:line`). The kinds:

- `chat-template`: the template changed and renders a different prompt, or changed and was not rendered. A template edit that renders the same prompt is not listed.
- `weights`: the weight files' hashes moved.
- `structural`, `tokenizer`, `generation-defaults`: config, tokenizer or generation_config keys changed. A format-only re-save is not listed.
- `erased-commit`: a head the daily record saw is no longer in main's history (force-push, squash). When it is the commit you pin, the event says so.
- `licence`: the card's licence, the LICENSE file or gating changed.
- `remote-code`: the Python the loader runs from the repository changed.
- `repository`: the owner the Hub reports changed, or the repository stopped answering.
- `retirement`: Together AI or Tinker dated the model for removal from a service.
- `new-commit`: main is at a commit newer than your pin.

A reference with no pin gets one line: there is nothing to compare against, and `pin-check` prints the revision to add. `--since` counts events after a date instead, for unpinned references too.

The daily record starts on 2026-10-18. Earlier rows come from each model's Hub git history where the Hub still has it, so a commit erased before then is not in the record.

`--github-issue` opens or updates one issue per model with events, titled `Upstream change: <model> (<kinds>)`, with the events newest first, the pinned files and the next step: run `neurarch gate` at the new commit before moving the pin. It needs `GITHUB_TOKEN` and `GITHUB_REPOSITORY`, both set inside GitHub Actions; without them it prints what it would post and calls no GitHub API. A rerun finds the issue by the marker `<!-- neurarch-watch:<model> -->` in its body and updates it in place, and an unchanged state is not re-posted. Nothing is closed automatically, and a closed issue is not reopened: new events after it get a new issue.

Exit 0 after a completed comparison, whatever it found: it is an alert, not a gate. Exit 1 when the change record could not be read (nothing was compared), when the GitHub API refused a write, or when `--fail-on chat-template,weights,...` matches an event; 2 on a usage error. As a daily workflow ([examples/github-watch.yml](examples/github-watch.yml)):

```yaml
name: neurarch watch
on:
  schedule:
    - cron: '17 6 * * *'
  workflow_dispatch:

permissions:
  contents: read
  issues: write

jobs:
  watch:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4.4.0
      - uses: actions/setup-node@49933ea5288caeca8642d1e84afbd3f7d6820020 # v4.4.0
        with:
          node-version: 22
      - name: Upstream changes since the pins
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          # HF_TOKEN: ${{ secrets.HF_TOKEN }}   # for gated repositories
        run: npx -y neurarch@latest watch . --github-issue
```

Network: huggingface.co, www.neurarch.com and, with `--github-issue` and a token, the repository's GitHub API. Only public model ids are requested from the first two.

## Which Hugging Face downloads are not pinned to a commit

```
npx neurarch pin-check [paths...] [--resolve] [--json] [--sarif pins.sarif]
```

A model id with no revision loads whatever `main` points at on the day the job
runs: weights, tokenizer, chat template and config can all move under the same
name. `pin-check` reads `.py`, `.ipynb`, YAML, shell scripts and Dockerfiles for
`from_pretrained`, `load_dataset`, `hf_hub_download`, `snapshot_download`,
`pipeline(model=...)`, `vllm serve`, `python -m sglang.launch_server`, the vLLM
API server module, `huggingface-cli download` / `hf download`, and YAML model
keys (`base_model`, `model_name_or_path`, `model`, ...) without a revision.

| Rule | Code | Default | What it means |
|---|---|---|---|
| `pin/hf-unpinned` | NX-PIN-001 | warn | a repo id and no revision |
| `pin/hf-floating-revision` | NX-PIN-002 | warn | the revision is `main`, a tag or `refs/pr/N`, which can move |
| `pin/hf-unpinned-dynamic` | NX-PIN-003 | info | the repo id is a variable and there is no revision |

It follows Bandit's B615 (`huggingface_unsafe_download`): a revision of at least
7 hex characters is a commit; a revision written as an expression is given the
benefit of the doubt; `./`, `/` and `../` are local; `# nosec` and
`# nosec B615` are honoured. On Bandit's own example file it flags the same 15
lines Bandit 1.9.4 flags and none of the safe ones (a test). Where it differs:
it also reads serving launches, CLI downloads, YAML recipes and notebooks; a
repo id in a variable is `info`, not a warning, because that variable is a
local checkpoint about as often as a Hub id; `**kwargs`, `local_files_only=True`,
`load_dataset("json", ...)`-style local builders and paths like `os.path.join(...)`
or `output_dir` are not reported.

`--resolve` asks the Hub for the commit `main` points at now and writes it into
the fix (`revision="<sha>"`, `--revision <sha>` or `model_revision: <sha>`,
whichever the file uses). It is the only network call, and it is off by
default. Once a model is pinned, extend the Renovate preset at
<https://www.neurarch.com/changes-feeds/renovate/preset.json> and Renovate opens
a PR when a tracked model moves, linking what changed key by key.

Severity, waivers (`# neurarch-ignore: pin/hf-unpinned owner=... reason=...`
in the file), the baseline and `--sarif` all come from the policy layer below;
`rules: { pin/*: block }` in `.neurarch.yml` makes it a gate.

Measured on public files, judged by hand line by line (2026-10-18):

| Sample | Files | Findings | Wrong | Missed (in scope) |
|---|---|---|---|---|
| Tuning set (the rules above were adjusted on it) | 25 from 25 repos | 42 | 0 (4 before tuning) | 0 (5 before tuning) |
| Held out (read once, nothing changed after) | 18 from 18 repos | 18 | 2, both `info`: a variable naming a directory the script had just downloaded into | 0 |

Calls outside the list (`SentenceTransformer("...")`, `vllm.LLM(model=...)`, a
`--tokenizer` flag, Kubernetes `args:` lists) are not read, so "missed" counts
only the forms above.

## What it refuses to do

- **No safetensors index on the Hub** → it prints nothing and says so. A
  derived count with nothing to check it against looks authoritative and means
  nothing.
- **A quantized checkpoint** → the counts are reported and explicitly marked
  not comparable. Packed storage counts stored elements under a packing scheme,
  not logical parameters, so the delta measures the packing, not us.
- **A multi-tower config** (CLIP, LLaVA) → same, with the sub-models named. The
  checkpoint carries every tower; the graph carries what the reader
  reconstructs, so a gap is a statement about what we read.
- **Weight sharing** (`num_hidden_groups`) → the graph counts blocks in the
  forward pass, so a structural count is necessarily larger than the file.

## Usage

```
npx neurarch <model-id>            # bert-base-uncased, Qwen/Qwen3-8B, ...
npx neurarch <model-id> --layers   # every layer, not the first 12
npx neurarch <model-id> --json     # machine-readable
npx neurarch rightsize jobs.csv    # requested vs needed GPU over past jobs
npx neurarch layout <model-id> --tp 4 --pp 4 --dp 8 --global-batch 512 --seq-len 4096   # parallel split check
npx neurarch serve-check <model-id> --gpu h100 -- vllm serve <model-id> ...   # serving launch check
npx neurarch mcp                   # the MCP server (neurarch-mcp) on stdio, for a coding agent
```

To give Claude Code the same checks as tools: `claude mcp add neurarch -- npx -y neurarch mcp`.
It starts the same server as `npx -y neurarch-mcp`, with stdio passed through.

Exit code is `1` when the model cannot be read or a check blocks, `0`
otherwise, so it composes in a script.

Set `HF_TOKEN` to read a gated repo. The token is sent only to
`huggingface.co`. Nothing is uploaded anywhere and nothing is stored.

## Related

- <https://neurarch.com/compare>: the same comparison for two models, in a
  browser, no account
- `POST https://www.neurarch.com/api/v1/check`: run the checks on a graph of
  your own
- [`neurarch-lint`](https://www.npmjs.com/package/neurarch-lint): the same
  checks against PyTorch source

## template-check: the prompt vLLM sends, against the reference

```
npx neurarch template-check <hf-id> [--at <rev>] [--tool-parts] [--json]
npx neurarch template-check <hf-id> --from <rev> [--to <rev>] [--tool-parts] [--json]
```

A chat template is code shipped in the model repository, and two things change
what it produces without anyone touching your deployment: the engine, and an
upstream commit. vLLM's default `--chat-template-content-format auto` hands a
template that reads content parts its system, user and assistant messages as a
list of text parts; transformers' `apply_chat_template` is usually called with
strings. `template-check` renders the template both ways on a system+user turn,
a multi-turn chat and a tool call, and prints the first place the prompts
diverge. Exit 1 on a difference, so it can gate CI.

How vLLM hands tool results was measured on vLLM 0.33.0 (2026-11-13, through
its own `parse_chat_messages`): a string tool result stays a string. Older
stacks passed tool results as parts, which is what broke GLM-5.1's tool calls
until its 2026-04-16 template fix; `--tool-parts` renders that case:

```
npx neurarch template-check zai-org/GLM-5.1 --at f5ed80ea7943de93bdb66223a637d7c3af6d8fe4 --tool-parts
DIFFERENT prompt: reference (string content) vs vllm (parts content)
  same        system+user
  same        multi-turn
  different   tool-call at char 811
```

On vLLM 0.33.0 itself, `google/gemma-4-31B-it` differs on the system turn (one
extra space). Rendered with @huggingface/jinja; `same` holds for these
conversations, not every input. SGLang and llama.cpp are not modelled.
