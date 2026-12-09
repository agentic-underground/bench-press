# bench-press

Correctness-gated speed benchmarks for local LLM runtimes — lemur first, with llama.cpp as the
baseline. Rust only. A fast wrong answer is a fail: every run is scored before its speed counts.

## Two things it does

**One prompt, checked.** Generate one task, run it once, print the expected answer next to the
runtime's answer and the timings. Exit 0 = correct, 1 = wrong, 2 = refused/failed.

    bench-press one --runtime lemur --bin <lemur>/target/release/lemur \
        --model <weights>/Qwen3-0.6B-Q8_0.gguf --machine-class cpu --len 4096 --seed 0

**A batch, measured.** One untimed warm-up, then `samples × reps` timed runs; with
`--until-rel-ci 0.02` it keeps adding runs until the decode rate's 95% CI is within ±2% of its
median (capped by `--max-runs`). Prints median, 95% CI (order statistics — no normality assumed),
±%, and range for prompt tok/s, decode tok/s, TTFT and end-to-end, plus accuracy.

    bench-press batch --runtime llama-server --bin <llama.cpp>/build/bin/llama-server \
        --model <weights>/Qwen3-0.6B-Q8_0.gguf --machine-class cpu --len 4096 --samples 5 --reps 2

    bench-press summarize <runs>.jsonl [...]

## Setup

`BENCH_PRESS_DATA` must point at the materials store (datasets, tokenizer, run records live
there, never in this repo). Expected layout:

    $BENCH_PRESS_DATA/
      tokenizers/qwen3/tokenizer.json         Qwen/Qwen3-0.6B tokenizer (Apache-2.0)
      ruler/RULER-src/                        git clone of NVIDIA/RULER
      ruler/wonderwords/wonderwords/assets/   word lists from the wonderwords 2.2.0 wheel
      livecodebench/code_generation_lite/     HF dataset livecodebench/code_generation_lite
      livebench/{reasoning,math,coding,...}/  HF datasets livebench/*
      livebench/LiveBench-src/                git clone of LiveBench/LiveBench (scorer provenance)
      runs/                                   JSONL run records (default output)
      sha256-cache.json                       model hashes, keyed by name+size+mtime

## How runtimes are driven

Same templated prompt bytes, greedy, same token budget — matching lemur's `bench/headtohead.py`.
The harness applies Qwen3's chat template itself (lemur `--raw`), so thinking on/off is the
harness's choice, not the runtime's.

| runtime | how | timings come from |
|---|---|---|
| lemur | `lemur run --raw --prompt-file … --ctx <len> --vram 0\|N --trace --trace-out` (an older lemur without those flags gets `--prompt`, up to the 128 KiB argv cap; read from `lemur run --help`) | lemur-trace report |
| llama.cpp | `llama-server -c <len> -np 1 -ngl 0\|999`, `/completion` streamed | server `timings` + harness clock for TTFT |

Definitions: **TTFT** = ready/request → first token (prompt processing + one decode step; lemur's
model load is recorded separately as `load_s`). **prompt tok/s** = prompt tokens / TTFT for lemur;
llama-server's own `prompt_per_second`. **decode tok/s** = (generated − 1) / (last − first token).

## Records

One JSON line per run (`src/record.rs`): runtime + commit, model file + sha256, machine class
(never a hostname or path), placement, ctx, suite, task id, dataset version, flags, prompt and
output tokens, timings, status (ok / refused / failed), correct, output sha256. A runtime that
declines a task in a clean one-line error is recorded as `refused`, not a crash: for lemur that is
exit 7 (no VRAM), 8 (no placement fits) or 9 (too long for the context); any other non-zero exit,
signal or panic is `failed`.

## Suites

| suite | status |
|---|---|
| `ruler-niah` — RULER niah_single_1 (noise haystack, 7-digit needle) | working |
| `livebench-reasoning` — LiveBench zebra_puzzle / spatial / web_of_lies_v2, thinking on, `--max-tokens` default 8192; `--seed` is the question index; live set only unless `--include-removed` | working (not yet run against a model) |
| RULER other tasks, LiveCodeBench (coding) | planned |

LiveBench scoring is a port of LiveBench's own scorers (`v1/livebench/process_results/reasoning/*`),
checked against golden cases those Python functions computed (`tests/fixtures/livebench_scoring.json`,
LiveBench f292e1b). It scores only the text after `</think>`. It needs the LiveBench source cloned
to `$BENCH_PRESS_DATA/livebench/LiveBench-src`, whose commit goes into `dataset_version` with the
parquet's sha256.

The RULER generator is a port of `scripts/data/synthetic/niah.py`: same template, needle,
haystack, answer prefix and sizing, but seeded ChaCha8 rather than Python's Mersenne Twister, so
a seed draws different keys than RULER's own scripts would. `dataset_version` records the RULER
commit plus the generator version.

## Licence

MIT or Apache-2.0, at your option (`LICENSE-MIT`, `LICENSE-APACHE`), as for lemur.
