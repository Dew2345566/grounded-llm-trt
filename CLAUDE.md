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
| 3 RAG | 🟡 mostly | `embed.py`, `retriever.py`, `retrieval_eval.py` done: hit@1 0.458, hit@5 **0.728**, hit@10 0.812, MRR 0.573 (a lower bound — see learnings). `pipeline.py` written but **never run** (needs CUDA) |
| 4 TRT-LLM | ⬜ not started | `merge_adapter.py` does not exist yet |
| 5 Eval + app | ⬜ not started | |

The trained adapter is **not in git**: it lives at `adapter/qlora-ros2/best/` on the
Windows PC (gitignored), with a backup `adapter.zip`. Not yet on the Hugging Face Hub.

### Known repo debt (fix early — cheap, and recruiters see it)
- `README.md` on GitHub is still the day-1 placeholder ("Phase 1", empty tables). Real
  numbers exist; they were drafted but never committed.
- `docs/LIMITATIONS.md` contains Session 11/12 logbook text instead of limitations.
  `docs/LOGBOOK.md` is missing sessions 3–8 and 10–12.
- `check.py` (repo root) and `data/diag.py` are throwaway diagnostics that got committed.
- `requirements.txt` pins torch 2.4 / transformers 4.44, but everything has actually run on
  torch 2.10–2.14 and transformers 5.x. Re-pin to tested versions.
- `configs/qlora_ros2.yaml` does not match the real run (it says gated `meta-llama`,
  micro-batch 2, seq 1024, 3 epochs; reality was `NousResearch/Meta-Llama-3-8B-Instruct`,
  micro-batch 1 × accum 16, seq 512, best checkpoint at step 100). The training scripts do
  not read the YAML at all.
- The ROS2 docs corpus is not pinned to a commit SHA, so the numbers are not reproducible
  from a fresh clone (a later clone gave 336 files / 5,950 chunks).
- `data/build_qa.py` line ~502 still stops on `n_failed > 20 and n_failed > n_called`,
  which never fires once most calls have succeeded (it printed 412 errors when the daily
  quota ran out). Replace with a consecutive-failure counter that resets on success.
- CI runs `ruff check src tests data` and `pytest -q`. 15 tests pass; ruff status unverified.

## Machines — where each kind of work can run

| Machine | Can run | Cannot run | Notes |
|---|---|---|---|
| **Windows PC**, RTX 5070 Ti 16 GB (Blackwell, sm_120) | Everything: 4-bit generation, training, TRT-LLM | — | Needs torch **cu128** wheels (torch 2.11+cu128 installed). Native **bf16**. Python 3.10. Default shell is CMD; paths contain a space, so quote them |
| **MacBook** (Apple Silicon) | Data pipeline, embedding on MPS (3.8× faster than Windows CPU), retrieval, tests | `bitsandbytes`, CUDA, TRT-LLM | Use `/Library/Frameworks/Python.framework/Versions/3.10/bin/python3`. The conda `base` torch is broken |
| **Kaggle** T4 ×2 (Turing, sm_75) | Training, generation | bf16 | ~15 GB usable per GPU, 30 GPU-hours/week, use one GPU |

TensorRT-LLM platform support changes between releases. **Check the current docs before
planning Phase 4**; assume it may need WSL2 or Docker on the Windows PC.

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

## Remaining roadmap (in order)

**Phase 3 — finish**
1. Run `src/rag/pipeline.py --compare` on the Windows PC with the adapter at
   `adapter/qlora-ros2/best`, over `benchmarks/eval_questions.txt` → fill column 3 of the
   ablation table. The question to answer: does the model copy
   `python3-colcon-common-extensions` from the context?
2. Optional: `bm25.py` plus a dense / sparse / hybrid hit@5 ablation.

**Phase 4 — TensorRT-LLM** (the riskiest part)
3. `src/training/merge_adapter.py` → standalone FP16 (or bf16) checkpoint.
4. Feasibility spike: install TRT-LLM and build a tiny engine — nothing else — to learn
   the real platform constraints first.
5. `src/deploy/export_trtllm.sh` → FP16 engine, then INT8 / FP8.
6. `src/eval/benchmark.py` → tokens/s and TTFT, HF Transformers vs TRT-LLM (vLLM if
   feasible), batch 1/4/8, hardware stated. RTX 5070 Ti first; T4 as a second architecture
   if time allows.

**Phase 5 — evaluation, app, polish**
7. `src/eval/answer_eval.py` → three-way ablation over the val set (correctness and
   faithfulness), not just six questions.
8. `src/deploy/app.py` (Gradio): chat, retrieved sources with scores and doc links, and a
   Base / Fine-tuned / +RAG mode toggle. Record the demo GIF from it.
9. README final pass, re-pinned `requirements.txt`, Dockerfile, green CI.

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
