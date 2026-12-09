# Sources

Public materials this harness is built on. Datasets live in the materials store
(`$BENCH_PRESS_DATA`), not in this repository.

## Papers (this folder)

| file | paper |
|---|---|
| `livecodebench-2403.07974.pdf` | Jain et al., *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code*, arXiv:2403.07974 |
| `livebench-2406.19314.pdf` | White et al., *LiveBench: A Challenging, Contamination-Limited LLM Benchmark*, arXiv:2406.19314 |
| `ruler-2404.06654.pdf` | Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, arXiv:2404.06654 |

## Datasets and code (materials store)

| what | from | fetched |
|---|---|---|
| LiveCodeBench code generation (lite) | huggingface.co/datasets/livecodebench/code_generation_lite | 2026-12-08 |
| LiveBench reasoning, math, coding, data_analysis, language, instruction_following | huggingface.co/datasets/livebench/* | 2026-12-08 |
| RULER source (task generators) | github.com/NVIDIA/RULER @ db43f92 | 2026-12-08 |
| SQuAD v2.0 dev (RULER qa_1) | rajpurkar.github.io/SQuAD-explorer | 2026-12-08 |
| HotpotQA dev distractor (RULER qa_2): `ruler/hotpotqa-hf/distractor/validation-00000-of-00001.parquet`, 7 405 questions, sha256 `c20b638c…f7c6` | huggingface.co/datasets/hotpotqa/hotpot_qa @ 1908d6a (Parquet; same fields as the original JSON: question, answer, context titles and sentences) | 2026-12-09 |
| wonderwords 2.2.0 word lists (RULER niah keys) | PyPI wheel | 2026-12-08 |
| Qwen3 tokenizer.json | huggingface.co/Qwen/Qwen3-0.6B | 2026-12-08 |
