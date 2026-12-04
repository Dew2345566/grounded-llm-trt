# Grounded Q&A LLM — Hardware-Accelerated ROS2 Assistant

[![CI](https://github.com/Dew2345566/grounded-llm-trt/actions/workflows/ci.yml/badge.svg)](https://github.com/Dew2345566/grounded-llm-trt/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A Llama-3-8B assistant fine-tuned with QLoRA on ROS2 documentation, grounded with a
> custom PyTorch RAG pipeline, and accelerated for inference with NVIDIA TensorRT-LLM.

**Status:** Phases 1–3 (data, QLoRA, retrieval, RAG generation) complete; TensorRT-LLM and full evaluation in progress.

---

## The finding in one example

Question: **"How do I install colcon on Ubuntu?"**

| Stage | What it produces | Verdict |
|---|---|---|
| Base Llama-3-8B-Instruct | `sudo apt install colcon` | No such package |
| + QLoRA fine-tune | `sudo apt install colcon-common-extensions` | Right shape, wrong string |
| + Retrieval-grounded generation | `sudo apt install python3-colcon-common-extensions` | Exact string, copied from the rank-1 chunk (cosine 0.782) |

Fine-tuning teaches form, retrieval supplies facts.

## Why this project

Large language models answer ROS2 questions confidently and often incorrectly. This project
tests a full pipeline for fixing that: domain fine-tuning for style and terminology,
retrieval for factual grounding, and compiled inference so the result is fast enough to
actually use.

Every layer is built from primitives rather than framework abstractions — the training loop,
the retriever, and the evaluation harness are all hand-written, so each design decision is
inspectable and defensible.

## Results

### Data pipeline

| Stage | Count |
|---|---|
| ROS2 documentation `.rst` files | 334 |
| Sections parsed | 4,707 |
| Chunks (≤512 bge tokens, measured with the real tokenizer; 260 stubs dropped) | 5,893 |
| Synthetic Q&A pairs (from 255 documents) | 2,163 |
| Train / validation (split by document) | 1,881 / 282 |

### QLoRA training

| Setting | Value |
|---|---|
| Base model | `NousResearch/Meta-Llama-3-8B-Instruct` |
| Quantisation | 4-bit NF4 + double quantisation |
| LoRA | r=16, alpha=32, attention + MLP projections |
| Hardware / precision | Kaggle T4, fp16 + GradScaler |
| Batching | micro-batch 1 x grad-accum 16, sequence length 512 |
| Steps | 351 |
| Best validation loss | 1.4835 (perplexity 4.41) at step 100 |

The model overfits after about one epoch, so the step-100 checkpoint is the one used.

### Retrieval

BAAI/bge-base-en-v1.5, exact cosine similarity via one matmul and `torch.topk`;
2,163 questions over 5,893 chunks.

| hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|
| 0.458 | 0.656 | 0.728 | 0.812 | 0.573 |

These numbers are a lower bound: each question has a single gold chunk, so a correct chunk
from another document counts as a miss. hit@5 is 0.754 on high-lexical-overlap questions
versus 0.599 on low-overlap ones.

### Ablation (6 hand-checked questions)

| Configuration | Fully correct (6 hand-checked questions) | Exact `python3-colcon-common-extensions` (Ubuntu + RHEL) | Notes |
|---|---|---|---|
| Base Llama-3-8B | 1/6 | no | Invents `ros2 init` and `apt install colcon` |
| Base + RAG | not hand-graded yet | yes, 2/2 | Copies the command from the retrieved chunk |
| + QLoRA fine-tune | 2/6 | no | 3 more improved; correct style, wrong exact strings |
| + QLoRA + RAG | not hand-graded yet | yes, 2/2 | Same exact string, in a shorter answer |

Generated on RTX 5070 Ti, 4-bit NF4, fp16 compute, greedy, max 150 new tokens; results in `benchmarks/ablation_rag.json`.

Retrieval alone already fixes the base model on these questions, so the fine-tune's measured
contribution is style and length (27.3 vs 85 mean new tokens with context), not facts. The
val-set evaluation will test whether that holds.

Val-set ablation with correctness and faithfulness metrics: pending (Phase 5).

### Inference benchmark

| Backend | Precision | Batch | Tokens/sec | TTFT (ms) |
|---|---|---|---|---|
| HF Transformers | FP16 | 1 | pending | pending |
| vLLM | FP16 | 1 | pending | pending |
| TensorRT-LLM | FP16 | 1 | pending | pending |
| TensorRT-LLM | INT8 | 1 | pending | pending |

Hardware: RTX 5070 Ti 16 GB (Blackwell, sm_120); T4 if time allows.

## Architecture

```
ROS2 .rst docs
      │
      ├─► chunking + metadata ──► embeddings ──► PyTorch top-k retriever ─┐
      │                                                                   │
      └─► synthetic Q&A pairs ──► QLoRA fine-tune ──► merge ──► TRT-LLM ──┴─► grounded answer
```

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | YAML configs for training and RAG |
| `data/` | Dataset build scripts and processed artifacts |
| `src/training/` | Hand-written QLoRA training loop, adapter merge |
| `src/rag/` | Embedding, retrieval, and generation pipeline |
| `src/deploy/` | TensorRT-LLM export and serving |
| `src/eval/` | Retrieval and answer-quality evaluation |
| `benchmarks/` | Throughput and latency results |
| `tests/` | Unit tests for data and retrieval logic |

## Quickstart

```bash
git clone https://github.com/Dew2345566/grounded-llm-trt.git
cd grounded-llm-trt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_corpus.sh   # ROS2 docs pinned to 46ba778 (2026-07-27)
```

Note: `requirements.txt` is being re-pinned to the versions actually tested (torch 2.11+cu128, transformers 5.x).

## Design decisions

Full reasoning, alternatives and "revisit if" conditions are in [`docs/DESIGN.md`](docs/DESIGN.md).

- Hand-written training loop instead of HF `Trainer`, so gradient accumulation, masking and mixed precision are visible.
- Completion-only loss: labels are `-100` on every prompt token.
- Train/validation split by document, never by question, to limit leakage.
- Exact tokenizer counts instead of `chars/4`, which is off by about 44% on technical text.
- Exact matmul retrieval instead of a vector database: 5,893 x 768 fits in memory.
- Best checkpoint chosen by validation loss (step 100), not the final step.

## Limitations

Full list in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

- Retrieval metrics are a lower bound (single gold label per question), and synthetic questions echo chunk vocabulary.
- The base-vs-tuned ablation covers only 6 hand-graded questions; it is not statistically meaningful.
- Dense retrieval misses exact CLI flags described in words; a BM25 hybrid is future work.
- The ROS2 docs corpus is pinned to commit 46ba778 via `scripts/fetch_corpus.sh`; a later clone gave different counts (336 files / 5,950 chunks).

## License

MIT

## Author

Dew — 3rd-year Robotics & AI Engineering, KMITL  
GitHub: [@Dew2345566](https://github.com/Dew2345566)
