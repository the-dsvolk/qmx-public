# Judge models: accuracy and latency (December 2026)

qmx's **judge** files every new lesson: it merges it into an existing lesson, keeps it as new, drops
it as a repeat, or retires an older lesson it makes obsolete. A wrong merge can lose a lesson's main
rule; a wrong retirement hides a lesson that is still true. This study replays 51 such decisions with
known answers against three local models, all served with vLLM on an NVIDIA DGX Spark (GB10, 128 GB
unified memory).

![Accuracy vs time](accuracy-vs-time.svg)

## Result

| | **Qwen3.8-27B** | **Qwen4-35B-A3B** | **Inkling-2-Mini** |
|---|---|---|---|
| Best setup | thinking off in every call | thinking off, except the retirement check: thinking + [rewritten prompt](retire-prompt-reliance.txt) | same as Qwen4 |
| set1: earlier filing mistakes (15) | 15/15 | 15/15 | 15/15 |
| set2 merge: should merge (7) | 4/7 | 4/7 | **6/7** |
| set2 new: should stay new (5) | 5/5 | 5/5 | 5/5 |
| set5 merge: should merge, near-duplicate path (7) | 6/7 | 6/7 | 5/7 |
| set5 new: should stay new, near-duplicate path (5) | 5/5 | 5/5 | 2/5 |
| set4 keep: refuse a wrong retirement (7) | 7/7 | 7/7 | 6/7 |
| set4 retire: allow a real retirement (5) | 5/5 | 5/5 | 5/5 |
| **Accuracy** | **47/51 (92%)** | **47/51 (92%)** | **44/51 (86%)** |
| Time: set1 / set2 / set5 / set4 | 288 / 267 / 102 / 81 s | 178 / 248 / 74 / 181 s | 397 / 276 / 296 / 429 s |
| **Total time** | 738 s (12.3 min) | **682 s (11.4 min)** | 1397 s (23.3 min) |
| Per case, mean / median | 14.5 / 11.7 s | **13.4 / 11.0 s** | 27.4 / 22.8 s |

- **Qwen3.8 and Qwen4 tie at 47/51**, and three of their four misses are the same cases. Qwen4
  gets there only with help on the retirement check; Qwen3.8 needs none.
- **Qwen4 is 1.6× faster on ordinary calls** (454 s for all 51 with thinking off) but spends that
  back on the retirement check when it thinks there: 682 s against Qwen3.8's 738 s overall.
- **Inkling is the best at merging** (6/7 in set 2) **but merges too much** in the near-duplicate
  path (2/5 lessons that should stay new), and is about twice as slow.

## Thinking on the retirement check: it depends on the model

The retirement check is the call that must quote a contradiction before a lesson is retired. qmx can
give that one call its own settings (`judge_retire_*`, below), so a model can think on this rare,
costly decision while every other call stays fast. Set 4 (12 cases) under each setup:

| Retirement check | Qwen3.8-27B | Qwen4-35B-A3B | Inkling-2-Mini |
|---|---|---|---|
| Thinking off | **12/12** (81 s) | 9/12 (55 s) | 8/12 ¹ |
| Thinking, built-in prompt | 11/12, 9/12 (1232 s, 1022 s) | 11/12, 9/12 (~200 s) | 9/12 ¹ |
| Thinking + rewritten prompt | not tested | **12/12, 12/12, 12/12** (~200 s) | 10/12, 11/12, 11/12 (~420 s) |

Several numbers in one cell are repeat runs: thinking samples at temperature 1.0, so runs differ.

- **Thinking hurts Qwen3.8.** It is already 12/12 without it; with thinking it got 11/12 and 9/12,
  once even retiring a lesson that was still true, and the 12 checks took 13–15× longer.
- **Thinking alone doesn't fix the weaker judges.** With the built-in prompt, Qwen4 and Inkling still
  refuse real retirements, and how many changes from run to run.
- **Thinking plus the rewritten prompt does.** The [rewritten prompt](retire-prompt-reliance.txt)
  frames the decision as a *reliance test*: would a reader who follows the old lesson's main rule
  now be doing something the new lesson says not to? It brought Qwen4 to 12/12 in all three runs and
  Inkling's real retirements from 2/5 to 4/5 and 5/5.

So `judge_retire_*` is for weaker judges; leave it unset for a judge that already gets retirements
right.

¹ Inkling's thinking-off and thinking + built-in prompt runs used an earlier version of the replay
script that did not record its merge mode; their full scores (41/51 and 38/51) are in
[results.csv](results.csv) but are not strictly comparable.

## Setup

### Models and serving

| | Qwen3.8-27B | Qwen4-35B-A3B | Inkling-2-Mini |
|---|---|---|---|
| Weights | `unsloth/Qwen3.8-27B-NVFP4` (dense 27B, NVFP4) | `Qwen/Qwen4-35B-A3B-FP8` (official; MoE, 35B total / 3B active, plus an n-gram table and an MTP drafter) | `thinkingmachines/Inkling-2-Mini` |
| Engine | vLLM 0.33.0 | vLLM `vllm/vllm-openai:qwen4` image (Rust frontend) | vLLM 0.34.1 nightly |
| Speculative decoding | DFlash2 drafter, 10 tokens | MTP, 1 token | DSpark, 7 tokens |
| Memory / context | GPU util 0.4, 80K context | util 0.62, fp8 KV cache, n-gram table on disk, 256K | util 0.8, 256K |
| Thinking off means | `enable_thinking: false` | `enable_thinking: false` (= `reasoning_effort: off`) | `reasoning_effort: none` (still ~400 reasoning tokens) |
| Spark | shared with qmx's embedder and reranker | alone | alone |

Qwen4's launch follows the community recipe
[tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)
(its long-context profile). At GPU utilization 0.75 that recipe reports a GB10 freezing; 0.62 ran
the whole study with ~38 GB of memory to spare. Inkling follows the official vLLM recipe for the
DGX Spark.

### Judge settings (all runs)

The settings qmx's production judge uses, with only the server and model changed: temperature 0,
`judge_filing_rules = "v2"`, `judge_reasoning_field = true` (the reply's JSON starts with a
`reasoning` field the model fills before deciding), `judge_merge_steps = true`,
`judge_match_pool = 10`, `chat_short_max_tokens = 6144`, and `judge_merge_mode = "append"` (a merge
appends the new sentences to the lesson's detail instead of rewriting it). Qwen3.8 scores 47/51 with
the default rewrite merge too.

The best setup for Qwen4 and Inkling, as qmx config:

```toml
# ~/.qmx/config.toml: every judge call fast, the retirement check thinks with the rewritten prompt
chat_think       = "false"
judge_merge_mode = "append"
judge_retire_think       = "high"     # Qwen4: reasoning_effort high
judge_retire_temperature = 1.0
judge_retire_top_p       = 0.95
judge_retire_max_tokens  = 16384      # thinking shares the output budget
judge_retire_timeout     = 1200
judge_retire_prompt      = "/path/to/retire-prompt-reliance.txt"
```

`judge_merge_mode` and the `judge_retire_*` settings landed in qmx on 2026-12-01; older copies don't
have them.

### The 51 cases

Real filing decisions from one person's lesson store (a frozen copy), each with a hand-checked
expected outcome. Every run starts from the same copy of the store.

| Set | Cases | What passes |
|---|---|---|
| set1 | 15 | Candidates that earlier judge versions mishandled: replaced the wrong lesson, overwrote a lesson's main rule, bloated a lesson. Passes if the action is right and the existing lesson's main rule survives. |
| set2 | 7 + 5 | The decision call alone. 7 candidates should merge into a given lesson (with its main rule kept); 5 should stay new next to a close match. |
| set5 | 7 + 5 | The same 12 pairs through the near-duplicate check (`judge_merge_steps`), which decides whether a stored lesson already says the candidate's main rule. |
| set4 | 7 + 5 | The retirement check. 7 proposals to retire a lesson that is still true (must refuse); 5 real replacements (must allow). |

One set-2/set-5 merge case is missed by every model in both paths; its expected label is doubtful.

### How time was measured

Wall time per case on the client, summed over the 51 cases; one request at a time per server. A case
is one to three judge calls; embeddings come from the same separate server in every run.

## Caveats

- **Small set.** 51 cases from one person's lessons; one case is worth two points of accuracy.
- **Repeat runs.** Thinking-off runs are at temperature 0 and reproducible; the retirement-check
  thinking runs sample at 1.0 and were run two or three times.
- **Hardware load.** Qwen3.8's Spark also serves qmx's embedder and reranker, so its times may be a
  little high. The others ran alone on an identical second Spark.
- **Combined totals.** Some setups were rerun on set 4 only; [results.csv](results.csv) marks
  those rows with 12 cases. The full-run rows are the ones with 51.

## Files

- [results.csv](results.csv): every run, one row each: per-set scores, per-set and total time,
  mean and median seconds per case.
- [retire-prompt-reliance.txt](retire-prompt-reliance.txt): the rewritten retirement-check prompt,
  usable as `judge_retire_prompt`.
- [accuracy-vs-time.svg](accuracy-vs-time.svg): the chart above (full runs only).
