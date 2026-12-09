"""bench-press's timing client for a served runtime. It runs in a sidecar container that shares the
server container's network namespace (`docker run --network=container:<server>`), which holds only
loopback: the request never leaves the sandbox, and the clock is not charged for starting the sidecar.

  health PATH   exit 0 when GET PATH answers 200
  run           read {"api", "model", "prompt", "max_tokens", "ignore_eos", "metrics"} as JSON on
                stdin (an empty "model" is resolved from /v1/models before the clock starts);
                stream one greedy completion; print one JSON line: the text, the client's
                request-to-first-text, request-to-last-text and request-to-end times, the usage or
                final event the server sends, and (when "metrics") /metrics before and after

  api: "openai"  POST /v1/completions          (vLLM, SGLang, mistral.rs)
       "llama"   POST /completion              (llama-server; its final event carries its timings)
       "ollama"  POST /api/generate, raw       (Ollama; its final event carries its durations)

Standard library only. bench-press does all the arithmetic, so it can be tested there.
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
PREFILL_COUNT = "vllm:request_prefill_time_seconds_count"


def get(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status, r.read().decode()


def prefill_count(text):
    n = 0.0
    for line in text.splitlines():
        if line.startswith(PREFILL_COUNT):
            n += float(line.rsplit(" ", 1)[1])
    return n


def body(req):
    api, p, n = req["api"], req["prompt"], req["max_tokens"]
    if api == "openai":
        b = {"model": req["model"], "prompt": p, "max_tokens": n, "temperature": 0, "stream": True,
             "stream_options": {"include_usage": True}}
        if req["ignore_eos"]:
            b["ignore_eos"] = True
        return "/v1/completions", b
    if api == "llama":
        b = {"prompt": p, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False, "stream": True}
        if req["ignore_eos"]:
            b["ignore_eos"] = True
        return "/completion", b
    if api == "ollama":
        # Ollama has no ignore-EOS option: a run that ends early says so in its generated count.
        return "/api/generate", {"model": req["model"], "prompt": p, "raw": True, "stream": True,
                                 "options": {"temperature": 0, "top_k": 1, "num_predict": n, "seed": 0}}
    raise SystemExit(f"unknown api {api}")


def texts(api, ev):
    if api == "openai":
        return [c.get("text") or "" for c in ev.get("choices") or []]
    if api == "llama":
        return [ev.get("content") or ""]
    return [ev.get("response") or ""]


def run():
    req = json.load(sys.stdin)
    api = req["api"]
    if api == "openai" and req["model"] == "":
        # A server that names the model itself (mistral.rs): ask it, before the clock starts.
        req["model"] = json.loads(get("/v1/models")[1])["data"][0]["id"]
    before = get("/metrics")[1] if req.get("metrics") else None
    path, b = body(req)
    r = urllib.request.Request(BASE + path, data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    out, usage, final, first, last, chunks = [], None, None, None, None, 0
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(r, timeout=3600)
    except urllib.error.HTTPError as e:
        print(json.dumps({"http_status": e.code, "error": e.read().decode(errors="replace")[:4096]}))
        return
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if api != "ollama":
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                line = line[6:]
            if not line:
                continue
            ev = json.loads(line)
            got = "".join(texts(api, ev))
            if got:
                now = time.perf_counter() - t0
                if first is None:
                    first = now
                last = now
                chunks += 1
                out.append(got)
            if api == "openai" and ev.get("usage"):
                usage = ev["usage"]
            if (api == "llama" and ev.get("stop")) or (api == "ollama" and ev.get("done")):
                final = ev
    e2e = time.perf_counter() - t0
    after = None
    if req.get("metrics"):
        # The server books a request's times when it finishes; wait until this one is booked.
        want, deadline = prefill_count(before) + 1, time.monotonic() + 5
        while True:
            after = get("/metrics")[1]
            if prefill_count(after) >= want or time.monotonic() > deadline:
                break
            time.sleep(0.05)
    print(json.dumps({
        "output": "".join(out), "ttft_s": first if first is not None else e2e,
        "last_s": last if last is not None else e2e, "e2e_s": e2e, "chunks": chunks,
        "usage": usage, "final": final, "metrics_before": before, "metrics_after": after,
    }))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "health":
        try:
            status, _ = get(sys.argv[2], timeout=2)
        except Exception:
            return 1
        return 0 if status == 200 else 1
    if sys.argv[1:] == ["run"]:
        run()
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
