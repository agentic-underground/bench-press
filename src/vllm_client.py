"""bench-press's timing client for an OpenAI-compatible server (vLLM), run INSIDE the server's
container by `docker exec`, so the request never leaves the container's own loopback.

  health        exit 0 when /health answers 200
  run           read {"model", "prompt", "max_tokens", "ignore_eos"} as JSON on stdin; stream one
                greedy completion; print one JSON line: the text, the client's request-to-first-text
                and request-to-last-byte times, the usage, and /metrics before and after (raw text,
                parsed by bench-press, which takes the rates from the server's own counters)

Standard library only: it runs on whatever Python the image carries.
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


def run():
    req = json.load(sys.stdin)
    _, before = get("/metrics")
    body = {
        "model": req["model"], "prompt": req["prompt"], "max_tokens": req["max_tokens"],
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
        "ignore_eos": bool(req["ignore_eos"]),
    }
    r = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    out, usage, finish, first = [], None, None, None
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(r, timeout=3600)
    except urllib.error.HTTPError as e:
        print(json.dumps({"http_status": e.code, "error": e.read().decode(errors="replace")[:4096]}))
        return
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            for c in ev.get("choices") or []:
                if c.get("text"):
                    if first is None:
                        first = time.perf_counter() - t0
                    out.append(c["text"])
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
    e2e = time.perf_counter() - t0
    # The server books a request's times when it finishes; wait until this one is booked.
    want = prefill_count(before) + 1
    after = before
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        _, after = get("/metrics")
        if prefill_count(after) >= want:
            break
        time.sleep(0.05)
    print(json.dumps({
        "output": "".join(out), "ttft_s": first if first is not None else e2e, "e2e_s": e2e,
        "usage": usage, "finish_reason": finish, "metrics_before": before, "metrics_after": after,
    }))


def main():
    if sys.argv[1:] == ["health"]:
        try:
            status, _ = get("/health", timeout=2)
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
