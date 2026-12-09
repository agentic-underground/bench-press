# Runtimes in the head-to-head comparisons

Decided by the user, 2026-12-09. Owner of the comparisons: the H2H session (lemur's LEAD calls on it
with `RERUN: <suite> at <sha>`). Every rival is run **once** per rival version; lemur is re-run
whenever a feature lands.

## The field

| runtime | role in the table | weights it is given | machine class |
|---|---|---|---|
| lemur | subject | GGUF (Q8_0 today) | cpu, 3090, desktop GPU |
| llama.cpp (`llama-server`) | incumbent baseline | same GGUF | cpu, 3090 |
| Ollama | llama.cpp's packaged form | same GGUF | cpu, 3090 |
| vLLM | server engine | same GGUF where it loads it; native quant at matched bits/weight | 3090 |
| SGLang | server engine | same GGUF where it loads it; native quant at matched bits/weight | 3090 |
| ExLlamaV3 (TabbyAPI) | consumer-GPU single-user reference | EXL3 at matched bits/weight (no GGUF) | 3090 |
| mistral.rs | Rust peer | same GGUF | cpu, 3090 |
| OpenVINO GenAI | CPU engine | same GGUF where it loads it; OpenVINO IR at matched bits/weight | cpu |

Which rivals load the same GGUF for Qwen3 dense and Qwen3 MoE is **unverified**. Each adapter's first
job is to probe that, and the answer is recorded here.

## Rules

1. **Every runtime in the cross-runtime tables runs in a Docker container with `--network=none`,
   lemur, llama.cpp and Ollama included.** Nothing is installed on the host, so every row has the
   same sandbox and the same image runs on the desktop or on the server. lemur's own RERUN series for
   LEAD (bench.md decode-vs-context and similar) stays on the host, for continuity with its history. Images are pulled or built beforehand, which is the only step that needs the network. At run
   time the container sees the weights read-only, plus the GPU (`--gpus device=N`, nvidia runtime) or
   no GPU at all for a CPU run. The client that times the runtime reaches it inside the container's
   own network namespace (loopback, which `--network=none` keeps), via `docker exec` or by running
   bench-press in the container. No port is ever published.
2. **Quant parity takes two forms, and each row states which it is.**
   - *Same GGUF*: the identical file lemur reads, with its sha256 in the record.
   - *Matched bits/weight*: the runtime's native format at the nearest bpw. Q8_0 (8.5 bpw) pairs with
     an 8-bit weight format (FP8 weight-only, INT8 W8A16, or EXL3 8.0, whichever the runtime
     supports on Ampere; this is to be verified per runtime, since the 3090 has no FP8 tensor cores). Q4_K_M
     (~4.8 bpw) pairs with AWQ/GPTQ 4-bit g128 or EXL3 at ~4.8. The record carries the quant name and
     the source repo plus revision.
   - The correctness gate applies to both forms: a wrong answer is a fail, whatever its speed.
3. **Load shape: single stream.** One request at a time, as the suite runs today. Concurrency is
   prepared for but out of scope. The record and the adapter keep a `concurrency` field (always 1
   for now) so that a later 1/4/16 sweep adds rows rather than a schema change. lemur will support
   concurrent requests later.
4. **Benchmarks**: the speed suite as it is (decode tok/s, TTFT and peak VRAM; 30B decode against
   context), RULER niah, LiveBench reasoning, and LiveCodeBench once built. LiveCodeBench's code
   runner is itself a `--network=none` container.
5. **Four sizes for every benchmark**, chosen per run:
   | size | questions / runs | for | when |
   |---|---|---|---|
   | `quick` | 1 | fast-checking that a runtime works and answers correctly | any time, in a lock slot |
   | `small` | 5 | a first look | in a lock slot |
   | `sound` | until the statistics close: speed runs until the median's 95% CI is within ±2% (`--until-rel-ci`); accuracy gets enough questions that the CI on the difference between runtimes is stated and reported | fair and trustworthy published rows | scheduled with LEAD |
   | `full` | the whole set | milestone comparisons, overnight | **on demand only**: the machines are left alone for it and the user asks for it |
6. Same prompt bytes for every runtime (the harness applies Qwen3's chat template), greedy decoding,
   and the same token budget. A CPU run hides every GPU (`CUDA_VISIBLE_DEVICES=` and no `--gpus`).

## How each runtime is driven

- **Served runtimes** (`src/served.rs`): vLLM, SGLang, mistral.rs and Ollama (`--runtime vllm |
  sglang | mistral-rs | ollama --bin <image>@sha256:… --where gpu --card N`), and llama-server's
  own build in a base image (`--runtime llama-container --bin <build dir> --image <image>@sha256:…`).
  Each runs as `docker run --network=none --gpus device=N`, with the weights, the tokenizer and the
  client script mounted read-only, serving one stream on the container's loopback with no prefix
  cache. No port is published. The timing client (`src/client.py`, embedded in bench-press) runs in
  a second container that joins the server's network namespace (`--network=container:<server>`),
  which holds only loopback. Its clock starts at the request, inside the sandbox, so starting that
  container is not timed, and every engine is timed by the same client.
- The rates are the engine's own account where it gives one, as lemur's trace is. vLLM: the
  change across the request in `/metrics`' prefill and decode time and token counters, and a change
  of anything but one request refuses the timing. llama-server: its final event's timings. Ollama:
  its final event's durations. SGLang and mistral.rs give no per-request account, so theirs come
  from the client's stream: prompt tokens over the time to the first text, and the tokens after the
  first over first-to-last text. Every served record also carries that client-stream decode rate,
  so the two accounts can be compared wherever both exist.
- A served record names the image by digest and the version the image reports. It carries no VRAM,
  because the container's processes are not bench-press's, and some engines reserve the card up
  front.
- vLLM 0.25.1 does not load a GGUF: before any weights, its speculator check reads the `.gguf` file
  as a JSON config and stops. It races on safetensors weights of matched bits per weight instead.
  Its start-up also stops if the card's free memory RISES while it profiles, which another process
  on the same card can cause by releasing memory; race it on a card nothing else is changing.
- Ollama cannot generate past end-of-sequence (it has no ignore-EOS option), so it cannot run a
  forced 256-token decode, and it reuses the KV cache of an identical earlier prompt, so repeating
  one prompt times its cache, not its prompt reading. It is not raced where either matters.
- mistral.rs takes a GGUF's own tokenizer. Qwen3's tokenizer.json (151,669 entries) does not match
  the GGUF's padded vocabulary (151,936), and mistral.rs refuses the pair, so it is not given one.
- llama.cpp's build keeps its shared libraries beside the binary, so its version is asked with that
  directory on the library path.
