"""bench-press's OpenVINO GenAI runner. It runs inside the OpenVINO image with --network=none and the
model mounted read-only at /model. It reads {"prompt", "max_tokens", "ignore_eos"} as JSON on stdin,
loads the pipeline on the CPU, and generates greedily from the raw prompt (the harness has already
applied the chat template). It prints one JSON line: the text, and OpenVINO GenAI's own account of
that generation: load time, time to first token, mean time per output token, and the token counts.
Loading is not part of any rate. Standard library and openvino_genai only.
"""
import json
import sys

import openvino_genai as g


def main():
    req = json.load(sys.stdin)
    pipe = g.LLMPipeline("/model", "CPU")
    cfg = g.GenerationConfig()
    cfg.max_new_tokens = req["max_tokens"]
    cfg.ignore_eos = bool(req["ignore_eos"])
    cfg.do_sample = False
    cfg.apply_chat_template = False
    res = pipe.generate([req["prompt"]], cfg)
    m = res.perf_metrics
    print(json.dumps({
        "output": res.texts[0],
        "load_ms": m.get_load_time(),
        "ttft_ms": m.get_ttft().mean,
        "tpot_ms": m.get_tpot().mean,
        "generate_ms": m.get_generate_duration().mean,
        "input_tokens": m.get_num_input_tokens(),
        "generated_tokens": m.get_num_generated_tokens(),
        "version": g.__version__,
    }))


if __name__ == "__main__":
    main()
