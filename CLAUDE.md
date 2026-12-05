# Grounded Q&A LLM — Claude Code project memory

Repo: https://github.com/Dew2345566/grounded-llm-trt
Local (Windows PC): `C:\Users\User\Desktop\vs code\project\grounded-llm-trt`

## Who you are working with

Dew — 3rd-year Robotics & AI Engineering student at KMITL, also at 42 Bangkok. This is
his portfolio project for AI internships (NVIDIA Summer 2027 is the primary target;
Agoda Bangkok is also on the list). He reads Thai and English and wants to be able to
**defend every line in an interview**, so understanding matters as much as shipping.
Sessions are usually evenings, 1–3 hours; some are short.

## How this session is organised: instructor + coder

| Role | Model | Defined in | Job |
|---|---|---|---|
| **instructor** (main session) | Opus 5.5 (`claude-opus-5-5`) | `.claude/agents/instructor.md` | Talks to Dew, plans, explains theory, writes briefs, reviews diffs, runs verification, commits |
| **coder** (subagent) | Sonnet 5.5 (`claude-sonnet-5-5`) | `.claude/agents/coder.md` | Implements briefs: writes and edits code and docs, runs tests and smoke checks, reports back |

The instructor does not edit files. All writing goes through the coder, and every
coder change is reviewed by the instructor before it is committed.

## The project

A Llama-3-8B assistant for ROS2 documentation, in three layers:
1. **QLoRA fine-tuning** (hand-written PyTorch loop) — teaches ROS2 style and terminology
2. **RAG** (pure PyTorch retrieval, bge-base-en-v1.5) — grounds answers in the real docs
3. **TensorRT-LLM** — compiled inference, benchmarked against HF Transformers

The core finding so far, which every later phase should keep demonstrating:
base Llama-3 says `sudo apt install colcon` (no such package); the fine-tuned model says
`colcon-common-extensions` (right shape, wrong string); retrieval returns the exact
`python3-colcon-common-extensions` at rank 1 (score 0.782). Fine-tuning teaches form,
retrieval supplies facts.

## Current state (verified against the repo on 2026-12-04)

| Phase | Status | Key numbers |
|---|---|---|
| 1 Data | ✅ done | 334 `.rst` → 4,707 sections → 5,893 chunks (exact tokenizer, 260 stubs dropped) → 2,163 Q&A pairs across 255 docs → train 1,881 / val 282, split by document, zero leakage |
| 2 QLoRA | ✅ trained | Kaggle T4, fp16 + GradScaler (`src/training/train_qlora_t4.py`), 351 steps, best val loss **1.4835** (ppl 4.41) at **step 100**; overfits after ~1 epoch. Base vs tuned: 1/6 → 2/6 fully correct (`benchmarks/ablation_base_vs_tuned.json`) |
| 3 RAG | ✅ done (dense) | `embed.py`, `retriever.py`, `retrieval_eval.py` done: hit@1 0.458, hit@5 **0.728**, hit@10 0.812, MRR 0.573 (a lower bound — see learnings). `pipeline.py` 2×2 compare run on the 5070 Ti: both RAG configs copy `python3-colcon-common-extensions`; peak 7.06 GB (`benchmarks/ablation_rag.json`) |
| 4 TRT-LLM | 🟡 FP8 TRT-LLM runs (1.4.0rc4, D:/llm/quant/llama3-8b-ros2-fp8, 8.47 GB); keeps python3-colcon-common-extensions on Ubuntu + RHEL RAG; **benchmark done** (`benchmarks/benchmark.md`, HF NF4 vs TRT-LLM FP8, 5070 Ti): decode 7-9x at b=1, ~6x at b=8, TTFT 4-5x on RAG prompts; between-run spread ~±10%. Merge verified earlier: top-1 0.993, KL 3.2e-4 (D:/llm/merged/llama3-8b-ros2-bf16) | `merge_adapter.py`, `verify_merge.py`, `src/trtllm/quantize.py`, `src/trtllm/generate.py`, `scripts/trtllm.sh` |
| 5 Eval + app | ⬜ not started | |

The trained adapter is **not in git**: it lives at `adapter/qlora-ros2/best/` on the
Windows PC (gitignored), with a backup `adapter.zip`. Not yet on the Hugging Face Hub.

### Known repo debt (fix early — cheap, and recruiters see it)
- `requirements.txt` pins torch 2.4 / transformers 4.44, but everything has actually run on
  torch 2.10–2.14 and transformers 5.x. Re-pin to tested versions.
- `configs/qlora_ros2.yaml` does not match the real run (it says gated `meta-llama`,
  micro-batch 2, seq 1024, 3 epochs; reality was `NousResearch/Meta-Llama-3-8B-Instruct`,
  micro-batch 1 × accum 16, seq 512, best checkpoint at step 100). The training scripts do
  not read the YAML at all.
- Locally (2026-12-04): 60 tests pass, `ruff check src tests data` clean with ruff 0.17.6 pinned in CI. GitHub Actions status unverified (gh not authenticated); confirm green after the next push.

## Machines — where each kind of work can run

| Machine | Can run | Cannot run | Notes |
|---|---|---|---|
| **Windows PC**, RTX 5070 Ti 16 GB (Blackwell, sm_120) | Everything: 4-bit generation, training, TRT-LLM | — | Needs torch **cu128** wheels (torch 2.11+cu128 installed). Native **bf16**. Python 3.10. Default shell is CMD; paths contain a space, so quote them. peft 0.21.3, bitsandbytes 0.50.2, accelerate 1.15.0 installed and tested; Llama-3-8B cached. WSL2 Ubuntu 24.04 (distro "Ubuntu"); Docker Desktop data on `D:\docker`; `.wslconfig` 24 GB RAM + 8 GB swap; the TRT-LLM image is 54.7 GB. 34 GB RAM; C: nearly full (66 GB free) → large artefacts (merged checkpoint, WSL distro, Docker data) go on D: (177 GB free), e.g. `D:\llm\` |
| **MacBook** (Apple Silicon) | Data pipeline, embedding on MPS (3.8× faster than Windows CPU), retrieval, tests | `bitsandbytes`, CUDA, TRT-LLM | Use `/Library/Frameworks/Python.framework/Versions/3.10/bin/python3`. The conda `base` torch is broken |
| **Kaggle** T4 ×2 (Turing, sm_75) | Training, generation | bf16 | ~15 GB usable per GPU, 30 GPU-hours/week, use one GPU |

**TensorRT-LLM facts** (verified against 1.4.0rc4 on 2026-12-04; re-verify if the image tag
changes):
- Linux only. On this PC it runs in WSL2, preferably in the NGC release container
  `nvcr.io/nvidia/tensorrt-llm/release`.
- TRT-LLM 1.4 removed the TensorRT engine backend (no `trtllm-build`, no
  `convert_checkpoint.py`). It uses the PyTorch backend only, through the LLM API,
  `trtllm-serve` or `trtllm-bench`, and loads HF checkpoints directly.
- The support matrix lists SM120 with FP16/BF16/FP8/FP4/INT8/INT4.
- Llama-3-8B bf16 is about 16 GB and does not fit the 16 GB 5070 Ti. The TRT-LLM model
  must be quantised (FP8 or NVFP4 via ModelOpt, or INT4-AWQ). The HF baseline stays NF4
  (bitsandbytes).
- API facts (1.4.0rc4): `llm.generate({"prompt_token_ids": ids}, sp)` takes pre-tokenised
  prompts. Greedy is `SamplingParams(temperature=0.0, top_k=1, end_id=128009, pad_id=128009)`.
  `KvCacheConfig(free_gpu_memory_fraction=..)` defaults to 0.9. `LLM(max_seq_len,
  max_batch_size, max_num_tokens)`. Quantise with the ModelOpt HF export flow
  (`mtq.quantize` + `export_hf_checkpoint`); TRT-LLM auto-detects `hf_quant_config.json`.
- Run everything through `bash scripts/trtllm.sh <cmd>`.

## Hard rules (both agents)

1. **No high-level abstractions where the mechanics are the point:** no HF `Trainer` /
   `SFTTrainer`, no LangChain / LlamaIndex. Retrieval is a normalised matrix, one matmul,
   `torch.topk`.
2. **Completion-only loss:** labels are `-100` on every prompt token.
3. **Single GPU.** QLoRA: 4-bit NF4, double quantisation, gradient checkpointing.
   Compute dtype is **fp16 + GradScaler on Turing (T4)** and **bf16 on Ampere or newer**.
   With a scaler the order is `scaler.scale(loss).backward()` → `scaler.unscale_(opt)` →
   `clip_grad_norm_` → `scaler.step(opt)` → `scaler.update()`.
4. **Measure, don't guess.** Every data or model step prints statistics and sanity checks
   (counts, min/median/p95/max, pass/fail lines). A script that runs without error is not
   evidence that it is correct.
5. **Ablations change one variable:** same prompt scaffolding, greedy decoding
   (`do_sample=False`), same questions.
6. **Never commit** data (`data/raw`, `data/processed`), weights, adapters, engines,
   `.env`, or tokens. Never print a token or key.
7. **Ask Dew before adding a dependency.** Pin versions that were actually tested.
8. **Fast-moving APIs** (TensorRT-LLM, transformers 5.x, peft, bitsandbytes): check the
   current docs or the installed version instead of relying on memory.
9. **Target Python 3.10.** No multi-line expressions or reused quote types inside
   f-strings (3.12+ only).
10. **Smoke test before a full run:** tiny config, 1–3 steps, check memory and loss,
    then scale.

## Hard-won learnings (do not relearn these)

- **Measure the assembled text, not the parts.** `pack_units()` summed per-unit token counts
  and produced 47 chunks over the 512 limit; `enforce_limit()` re-measures the joined string.
- **`chars/4` is wrong for technical text** by about 44% (snake_case, paths and flags
  tokenise at ~2.2 chars/token). Always count with the real tokenizer of the model that
  will consume the text — bge for chunks (512 limit), Llama for prompts.
- **Regex has no state.** Inline-markup cleanup has to skip fenced code blocks, or it eats
  the fences (code-block rate dropped from 24% to 1%).
- **Self-retrieval checks compare scores, not indices.** The corpus has 20 exact duplicate
  chunks; ties are not failures.
- **Single-gold-label retrieval eval underestimates.** Concepts like parameters appear in
  several tutorials, so a correct chunk from another document scores as a miss. hit@5 0.728
  is a lower bound. Generated questions also echo chunk vocabulary: hit@5 is 0.754 on
  high-overlap questions and 0.599 on low-overlap ones.
- **Dense retrieval misses exact flags** described in words (for example
  `--packages-skip-build-finished`). This motivates a BM25 + dense hybrid.
- **transformers 5.x:** `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`,
  not a list or tensor. Pass `return_dict=True` and read `["input_ids"]`. The code already
  handles both versions.
- **Dedup on answers within one chunk** (Jaccard ≥ 0.45). Paraphrased questions share
  little vocabulary (0.30) even when their answers match (0.467).
- **Split by document, never by question.** Cross-platform twins (Ubuntu/RHEL, Python/C++
  tutorials) still leak a little: 39.7% of val questions have >90% vocabulary coverage.
- **GPU memory:** in notebooks, delete the model, `gc.collect()` and
  `torch.cuda.empty_cache()` between runs, or the next load OOMs. The T4 smoke test
  peaked at 13.8 GB of 14.5 GB.
- **Environments:** never mix conda and pip for torch in one environment. Use
  `python -m pip`, never bare `pip`. RTX 50-series needs cu128 wheels; `is_available()`
  returns True even when kernels are missing, so test with a real CUDA op.
- **Quota-bound generation:** the Q&A generator caches every API response keyed by
  `(chunk_id, model, per_chunk)`, so a rate-limit wall costs nothing on re-run.
- **Two machines push to the same repo** (Windows PC and MacBook as `cthongsa`). Start every
  session with `git fetch` and `git log main..origin/main`; local history alone missed
  pipeline.py (bcc6a02) on 2026-12-04.
- **Greedy is not cross-GPU reproducible with 4-bit:** Session 9 (T4) vs 5070 Ti matched
  5/6 tuned, 0/6 base. Regenerate all ablation columns on one machine.
- **A verification metric must be sensitive to the bug it targets:** compare the delta path
  (LoRA is about 1% of the output), and prove it with a mutation test.
- **HF downloads can hang silently** (0 MB/s, process alive). Measure bytes over 20 s;
  restarting resumes `.incomplete` files; `HF_HUB_DISABLE_XET=1` worked once.
- **Under TRT-LLM, `torch.cuda.max_memory_allocated` reads 0** (the model runs in a worker
  process); measure GPU memory with `nvidia-smi`.
- **Weight amax does not depend on calibration data; activation amax grows with calibration
  size** (median 8.44 → 9.69 from 4 → 128 samples).

## Sprint: finish by Sunday 2026-12-06 (about 3 h per session, riskiest first)

- **Session 1 (Fri Dec 4) — done:** pytest testpaths + ruff config pinned; corpus SHA pinned
  (`scripts/fetch_corpus.sh`); `build_qa` stop condition fixed with a regression test;
  `src/training/merge_adapter.py` (streaming per-shard merge into bf16 on D:, verified per
  module, by next-token logits on CPU in bf16, and by NF4 generation on the 6 questions);
  WSL2 + Docker installed by Dew, container pulled.
- **Session 2 — done (about 30 min of the 3 h box):** FP8-quantised merged model (8.47 GB)
  answers the 6 questions under TRT-LLM 1.4.0rc4; both RAG answers keep
  `python3-colcon-common-extensions`. Plan was: TRT-LLM spike, hard time-box 3 h: the container sees the GPU → the
  TinyLlama example runs → our merged model, quantised (FP8/NVFP4/INT4-AWQ), answers the 6
  eval questions. Fallback if quantising on 16 GB is impossible: benchmark
  `nvidia/Llama-3.1-8B-Instruct-FP8` for speed only, and say so in LIMITATIONS. If WSL2
  itself fails: stop and tell Dew.
- **Session 3 (benchmark half done 2026-12-05, `answer_eval.py` still to do):**
  `src/eval/benchmark.py` (HF NF4 vs TRT-LLM: tokens/s, TTFT, peak memory,
  batch 1/4/8, same prompts, hardware stated); `src/eval/answer_eval.py` over all 282 val
  questions × 4 configs, run overnight. Metrics with no new dependencies: token F1 vs
  reference, code-span recall, grounded-span rate, answer length.
- **Session 4:** `src/deploy/app.py` (Gradio): chat, sources with scores and doc links,
  Base / Fine-tuned / +RAG toggle. Dew records the demo GIF.
- **Session 5:** README final pass (results first, all three tables, GIF), requirements
  re-pinned to installed versions, LIMITATIONS, CI green, push.
- **Cut unless ahead:** BM25 hybrid, vLLM, T4 benchmark, Dockerfile, HF Hub upload.

## Coding standards

Python 3.10+, type hints on public functions, dataclass configs, CLI with sensible
defaults for every script, docstrings that explain **why** (match the existing files'
style), small focused modules, pytest for data processing and retrieval math, grep-able
stdout logging. Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`). Code, comments,
commits and docs in English.

## Documentation discipline

Every session ends with:
- a `docs/LOGBOOK.md` entry (goal, done, numbers, bugs, next step)
- a `docs/DESIGN.md` entry for each real decision (choice, alternatives, reasoning with
  measured numbers, revisit-if)
- `docs/LIMITATIONS.md` updated when a weakness is found
- a commit

These files are the raw material for the README, for interviews, and for the Thai
study volumes Dew wants written at the end of the project.

## Definition of done

A recruiter-ready public repo: README with real results first; benchmark table with
hardware stated; three-way ablation table; 60–90 s demo GIF; honest limitations; green CI;
pinned requirements; reproducible from a fresh clone (corpus SHA pinned).
