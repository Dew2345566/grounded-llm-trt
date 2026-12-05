# Development Logbook

One entry per working session. Useful for the README write-up later, and for remembering
why something was done a certain way three weeks after doing it.

## Session template
**Date / duration:**
**Goal:**
**Done:**
**Blocked on:**
**Next session starts with:**

---

## 2026-07-27 — Session 1
**Goal:** Repository scaffold and project setup.
**Done:** Directory structure, README skeleton, .gitignore, pinned requirements, docs stubs.
**Blocked on:** —
**Next session starts with:** Cloning ROS2 docs source and inspecting .rst structure.

## 2026-07-28 — Session 2
Done: cloned ROS2 docs (334 .rst), wrote data/parse_rst.py.
Corpus: 4,707 sections, ~993k tokens, 24% contain code.
Sizes: median 507 chars, p95 2,480, max 29,769.
Friction: most of the session went to Windows path/download issues,
not the code. Fix: get git push working.
Next: chunking — split 363 oversized sections, merge tiny ones.

## 2026-07-29 — Sessions 3–8 (reconstructed): chunker
Reconstructed from commit history on 2026-12-04; exact session boundaries not recorded.
Commit 1cb8a79: token-aware chunker with stub filtering and limit enforcement.
Lessons that belong here: pack_units() summed per-unit token counts and produced 47 chunks
over the 512 limit; enforce_limit() now re-measures the joined string. chars/4 is off by
about 44% on technical text (snake_case, paths and flags tokenise at ~2.2 chars/token), so
chunks are counted with the real bge tokenizer.

## 2026-07-30 — Sessions 3–8 (reconstructed): Q&A generation
Reconstructed from commit history on 2026-12-04; exact session boundaries not recorded.
Commit 6cb35ff: Q&A dataset generation with provider adapter, validation and dedup.
Answer-level dedup within a chunk (Jaccard >= 0.45), because paraphrased questions share
little vocabulary (0.30) even when their answers match (0.467). Every API response is
cached keyed by (chunk_id, model, per_chunk), so a rate-limit wall costs nothing on re-run.

## 2026-08-02 — Sessions 3–8 (reconstructed): Phase 1 complete
Reconstructed from commit history on 2026-12-04; exact session boundaries not recorded.
Commit f82ce5f: complete Phase 1 data pipeline. Commit bc52df8: ignore machine-specific
VS Code settings. Phase 1 end state (from CLAUDE.md): 334 .rst -> 4,707 sections -> 5,893
chunks (260 stubs dropped) -> 2,163 Q&A pairs across 255 docs -> train 1,881 / val 282,
split by document, zero leakage.

## 2026-08-04 — Sessions 3–8 (reconstructed): QLoRA training on Kaggle T4
Reconstructed from commit history on 2026-12-04; exact session boundaries not recorded.
Commit aeff549: T4-adapted QLoRA training script and base vs fine-tuned ablation.
fp16 + GradScaler because Turing has no bf16. Best val loss 1.4835 at step 100; overfits
after about one epoch. Commit b881eb4 updated this logbook. Per-session details for the
period 2026-07-29 to 2026-08-04 beyond the above were not recorded.

## Session 9 — Base vs fine-tuned comparison
Bug: transformers 5.x apply_chat_template breaks generate() too (BatchEncoding,
not tensor). Same root cause as the dataset bug.
Base, 6 ROS2 questions, greedy: 1/6 correct. Fabricated `ros2 init`,
`apt install colcon`, .action = Message/Action/Server, wrong --symlink-install
default, invented --build-base purpose.
Fine-tuned (best/, val 1.4835): 2/6 fully correct, 3 improved.
  .action → "goal, result, feedback" ✓
  Style transfer strong: 1-3 sentences + fenced command (training median 131 chars).
KEY FINDING: tuned says `colcon-common-extensions`, real is
`python3-colcon-common-extensions`. Learned the SHAPE, not the exact string.
→ This is the argument for RAG, demonstrated rather than asserted.

## 2026-08-08 — Session 10 — Chunk embedding
Reconstructed from commit 77644c2 (feat: chunk embedding with index verification).
Finding: the corpus contains 20 exact duplicate chunks, so self-retrieval checks must
compare scores, not indices; ties are not failures.

## 2026-08-10 — Session 11 — Phase 3 retrieval
Date taken from commit 4aafc73.
retriever.py: bge query prefix, exact matmul + topk, no vector DB.
Fixed torch for sm_120 (cu128) — RTX 5070 Ti now usable, 2,163 queries in ~30s.
retrieval_eval.py on 2,163 questions:
  hit@1 0.458 | hit@3 0.657 | hit@5 0.728 | hit@10 0.812 | MRR 0.573
  Chance hit@5 = 5/5893, so 0.728 is about 858x chance (computed 2026-12-04; an earlier
  unverified chance-ratio claim was removed).
Lexical overlap gap +0.154 (low 0.599 / high 0.754) — vocabulary echo inflates
  the headline ~15 points, but low-overlap subset still 0.599 = real semantics.
FINDING: hit@5 is a LOWER BOUND. Single gold labels penalise correct retrieval
  from a different document. Verified: "declare a string parameter" returned 3
  correct chunks (0.82/0.78/0.77), scored as a miss because gold was the tf2
  tutorial. → LIMITATIONS.md + future work: multi-label ground truth.
Next: pipeline.py (retrieval → prompt → generate), then 3-way ablation.

## 2026-09-12 — Session 12 — pipeline.py + Mac reproduction (MacBook)
Reproduced the full pipeline on macOS (M-series, MPS).
  MPS embedding: 224s vs 855s on Windows CPU — 3.8x faster.

FINDING 1 — corpus not pinned:
  Windows clone (2026-07-28): 334 files, 4,707 sections, 5,893 chunks
  Mac clone (2026-08-xx):     336 files, 4,758 sections, 5,950 chunks
  ros2_documentation moves; --depth 1 always fetches HEAD, so README numbers
  are not reproducible from the quickstart. Fix: pin a commit SHA.

FINDING 2 — tokenizer gap confirmed independently:
  chars/4 estimate -> 5,167 chunks; real tokenizer -> 5,950 (+15%).
  Second machine, same direction as the +44% token error measured in Phase 1.

Env lesson: conda + pip both installing torch broke the C++ linkage
  (Symbol not found: __ZN2at17toDLPackVersioned...). Never mix them for torch.
  Also had three Pythons; `pip` and `python` resolved differently.
  Use `python -m pip`, always.

pipeline.py written: three modes (base/tuned/rag), one model with
  disable_adapter() toggling, greedy decoding, context in USER turn.
  Untested — needs CUDA. Next session on Windows.

## 2026-12-04 — Session 13 — RAG generation + docs cleanup (Windows PC, ~2 h)
**Goal:** Run the retrieval -> prompt -> generation pipeline for the first time and fill the
2x2 ablation; clean up the docs debt.
**Done:**
- Agent setup committed; README results-first rewrite plus docs repair (08c0488).
- Installed peft 0.21.3, bitsandbytes 0.50.2, accelerate 1.15.0.
- NF4 spike on sm_120 passed (output cosine 0.9959 vs fp16).
- Wrote `src/rag/pipeline.py` and 7 tests (22 pass).
- Ran the 2x2 compare, {base, tuned} x {no context, RAG} on 6 questions (fee17b4).
**Numbers:**
- Peak 7.06 GB (load 5.89 GB). Q1 top-1 cosine 0.782, context 886 Llama tokens.
- Both base_rag and tuned_rag output `python3-colcon-common-extensions` for Ubuntu (apt) and
  RHEL (dnf); base and tuned without context do not.
- Verbatim groundedness of code spans: base_rag 19/19, tuned_rag 5/6 (the miss is a valid
  `colcon build --packages-select demo_nodes_cpp` not present verbatim in the context).
- Mean new tokens: base 150 (always truncated), base_rag 85, tuned 23.8, tuned_rag 27.3.
- Session 9 reproduction under greedy decoding: tuned 5/6 identical, base 0/6 (first
  divergence at tokens 117, 128, 16, 56, 137, 62). Accepted as numerical drift (T4 vs 5070 Ti).
**Bugs:**
- (a) `pipeline.py` was recorded in CLAUDE.md as written but had never been committed.
  Correction (2026-12-04): pipeline.py WAS committed on the MacBook (bcc6a02, 2026-09-12) but this PC never fetched it. The session-13 orientation checked local history only. The Windows version was written independently and is the one kept (it ran and produced ablation_rag.json); the Mac version remains in history at bcc6a02.
- (b) peft, bitsandbytes and accelerate were missing on the PC.
- (c) The HF download stalled at 0 MB/s after 2.4 GB (process alive, 4 `.incomplete` blobs).
  A 20 s byte-rate measurement showed it was hung, not slow. Restarting with
  `HF_HUB_DISABLE_XET=1` resumed at 23 MB/s and finished in 12 min. One data point, cause
  not proven.
- (d) Bare `pytest` at the repo root collects `data/raw/ros2_docs` tests and errors;
  `pytest tests` is clean.
**Next:** Add pytest `testpaths = ["tests"]`; install ruff and lint; then Phase 4 step 3,
`merge_adapter.py`.

## 2026-12-04 — Session 14 — Sprint session 1: hygiene + adapter merge (Windows PC)
**Goal:** Clear the cheap repo debt, then turn base + LoRA adapter into one standalone bf16
checkpoint and measure whether it behaves like the original.
**Done:**
- ruff/pytest config pinned and all lint errors fixed (145dfd7).
- ROS2 docs corpus pinned to 46ba778 (a fresh clone gives 334 `.rst`) and sprint roadmap
  written (62f81cc).
- `build_qa` stops after N consecutive API failures instead of comparing totals (12733e3).
- `.gitattributes` keeps LF endings for `.sh` files (33a8dce).
- `src/training/merge_adapter.py`: streaming per-shard merge into bf16, with delta-path
  verification (599a4f3).
- `src/training/verify_merge.py`: teacher-forced logit comparison and NF4 generation of the
  merged weights (4aa2357).
**Numbers:**
- Merge: 224/224 modules merged, scale 2.0, 36.9 s, peak RSS 12.4 GB, 16.07 GB written on D:.
- Update size ||delta||/||W||: median 1.1%, max 2.4%.
- bf16 rounding noise relative to the update: median 0.15, max 0.31 (worst modules are
  `k_proj`, which have the smallest updates). This matches the ulp estimate
  (2^-8/sqrt(12) / 0.011 ~ 0.1).
- Delta-path verify on 8 modules: delta_err 0.08-0.26, cosine >= 0.968.
- Logits, merged bf16 vs base bf16 + adapter, teacher-forced on 6 questions, 143 answer
  positions: top-1 agreement 0.993, top-5 overlap 0.989, mean KL 3.2e-4, max KL 2.2e-3,
  max |dlogit| 0.31. Teacher-token top-1: base + adapter 0.944, merged 0.951.
- Greedy NF4 generation of the merged weights (fp16 compute, 150 tokens): 3/6 identical to
  the NF4 + adapter reference, mean 23.7 vs 23.8 new tokens, `colcon-common-extensions`
  kept in 1/1 reference answers that contain it (peak 5.81 GB).
**Bugs:**
- (a) 30 ruff errors from unpinned ruff 0.17 defaults: CI was probably red.
- (b) The `build_qa` stop rule compared total failures against successes, so it never fired.
- (c) The first verify metric was relative to the full output (LoRA is about 1% of it), so a
  2x scale bug would have passed at 0.0055 < 0.01. Fixed with a delta-path metric and
  mutation tests; the threshold was tightened 0.5 -> 0.4 after the probe showed 0.502 for a
  2x too-large scale.
- (d) peft + accelerate CPU offload needs `offload_dir` (it spilled 3.5 GB to D:).
- (e) Instructor errors caught by the coder: Q4 (RHEL) was not a signature question (its
  reference answer is `sudo dnf install colcon`), and the instructor's JSON check used the
  wrong key.
**Next:** Dew installs WSL2 + Docker (Docker Desktop disk image on D:) and pulls the
TRT-LLM release container (check the NGC tag: rc3 vs rc4 disagreement). Then session 2 is
the TRT-LLM spike.

## 2026-12-04 — Session 15 — Sprint session 2: TensorRT-LLM spike (Windows PC)
**Goal:** TRT-LLM spike, time-boxed to 3 h (18:25 to 21:25): container sees the GPU, a tiny
model runs, our merged model quantised to FP8 answers the 6 eval questions. Finished at about
18:55, roughly 30 min of the box.
**Done:**
- Environment: WSL2 Ubuntu 24.04.4 (distro "Ubuntu"), GPU visible in WSL (driver 591.86).
  Docker Desktop 28.2.2 with its disk image moved to `D:\docker\DockerDesktopWSL`.
  `C:\Users\User\.wslconfig`: memory=24GB, swap=8GB (Docker went from 16.6 GB to 24 GiB).
- Pulled `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc4`: 54.7 GB unpacked, ~29 MB/s. 1.4.0rc4 is
  the latest non-nightly 1.4 tag; there is no GA 1.4.0 yet.
- Verified in the container: tensorrt_llm 1.4.0rc4, modelopt 0.46.0, transformers 5.5.4,
  torch 2.14 (CUDA 13.4), Python 3.12. `trtllm-serve` and `trtllm-bench` exist, `trtllm-build`
  does not (engine backend removed). GPU shows as sm_120, bf16 matmul works. The container
  runs in CUDA minor-version compatibility mode (built for 13.4, driver supports 13.1).
- TinyLlama-1.1B smoke test: first load 297 s (including the download); 2 prompts x 32 tokens
  in 1.82 s; greedy output "Paris.".
- `src/trtllm/quantize.py`: FP8 PTQ with ModelOpt (HF export flow).
- `src/trtllm/generate.py`: runs the 6 questions on the FP8 model and writes
  `benchmarks/trtllm_fp8_answers.json`. `scripts/trtllm.sh` runs everything in the container.
**Numbers:**
- Calibration: 128 seeded ROS2 chunks, 40/169/499 tokens (min/median/max).
- Placement during calibration: 25 modules on GPU, 11 offloaded to CPU.
- 224/224 Linear layers quantised; `lm_head` and `embed_tokens` stay bf16.
- Weight amax 0.050/0.339/0.832, identical to the 4-sample smoke test (weight scales do not
  depend on data). Input amax 0.424/9.69/390; the median rose from 8.44 with 4 samples to
  9.69 with 128. Zero/NaN/inf/missing values: 0.
- Size 8.47 GB, down from 16.07 GB bf16.
- Time: load 93.5 s, calibrate 174.5 s, export 82.4 s. Peak GPU 11.86 GiB, peak RSS 16.42 GB.
- 6 questions on TRT-LLM FP8: all 33 checks pass (rebuilt `context_chars` equal the stored
  values; prompt token counts equal HF for all 12 prompts; single BOS; the engine echoed back
  the exact prompt ids).
- tuned: identical to HF NF4 on 1/6; mean new tokens 25.0 vs 23.8.
- tuned_rag: identical on 3/6; mean new tokens 27.5 vs 27.3; grounded spans 5/5 vs HF 5/6.
- **Key result:** both the Ubuntu and the RHEL tuned_rag answers contain the exact
  `python3-colcon-common-extensions` (the RHEL answer is identical to HF). The tuned (no-RAG)
  answers still say `colcon-common-extensions`. The core finding survives FP8 + TRT-LLM.
- Spike timing, not a benchmark: load 188.6 s, 12 answers in 4.3 s, nvidia-smi 13,526 MiB used
  after load (whole GPU, KV fraction 0.3).
**Bugs / lessons:**
- (a) `torch.cuda.max_memory_allocated` reads 0 under TRT-LLM because the model runs in a
  worker process; measure with nvidia-smi.
- (b) C: free space dipped from 58 to 40 GB during the pull and recovered to 44 GB (transient).
**Next:** Session 3: `src/eval/benchmark.py` (HF NF4 vs TRT-LLM FP8: tokens/s, TTFT, peak
memory via nvidia-smi, batch 1/4/8), plus `answer_eval.py` over the 282 val questions overnight.

## 2026-12-05 — Session 16 — Sprint session 3: HF NF4 vs TensorRT-LLM FP8 benchmark (Windows PC)
**Goal:** Sprint session 3, first half: `src/eval/benchmark.py`, HF NF4 vs TRT-LLM FP8 on
identical token-id prompts: TTFT, decode tok/s, e2e, GPU memory, batch 1/4/8, hardware stated.
`answer_eval.py` is the second half and is still to do.
**Done:**
- `src/eval/benchmark.py` reviewed and smoke-tested on both backends (HF 33/33, TRT 34/34
  checks); committed as 3bc8a01 (benchmark) and 97c090a (Windows 11 naming, variance caveat).
- Full runs: HF 39/39 checks, TRT 40/40 checks. The report merges the two JSONs only because
  the prompt sha256 matches (`9f32b06af343dd09`); the script refuses mismatched files.
- Output: `benchmarks/benchmark.md` (report), `benchmarks/bench_hf_nf4.json`,
  `benchmarks/bench_trtllm_fp8.json`.
- Method: greedy, exactly 128 new tokens forced on both sides, 1 warm-up + 3 timed pairs of
  (1 token, 128 tokens), medians. Scenarios: `rag` (6 prompts, 766/1133/1212 tokens) and
  `short` (6 prompts, 35/36/39 tokens). Batches cycle the 6 prompts to length b.
**Numbers (RTX 5070 Ti 16 GB, driver 591.86, Windows 11 build 26200, TRT-LLM in the NGC
container under WSL2; from `benchmarks/benchmark.md`):**

| scenario | b | TTFT HF / TRT (ms) | TTFT x | decode HF / TRT (tok/s) | decode x | e2e HF / TRT (s) | e2e x | peak HF / TRT (MiB) |
|---|---|---|---|---|---|---|---|---|
| rag | 1 | 340.8 / 66.8 | 5.11x | 10.3 / 88.2 | 8.59x | 12.70 / 1.51 | 8.43x | 7970 / 13142 |
| rag | 8 | 2262.6 / 536.8 | 4.22x | 93.0 / 520.5 | 5.60x | 13.19 / 2.49 | 5.30x | 10439 / 14300 |
| short | 1 | 131.2 / 40.6 | 3.23x | 10.1 / 73.9 | 7.35x | 12.77 / 1.76 | 7.25x | 7780 / 14294 |
| short | 8 | 127.8 / 84.7 | 1.51x | 88.8 / 557.0 | 6.28x | 11.58 / 1.91 | 6.06x | 7955 / 14281 |

- b=4 sits in between (rag decode 6.12x, short 6.48x; the full table is in the report).
- Load: HF 60.4 s (the first run took 33.8 s because of the disk cache) vs TRT 213.8 s.
- Idle GPU memory before load was 1,656 MiB (HF) and 2,128 MiB (TRT) with Docker Desktop
  running (616 MiB without it). After load: HF 7,483 MiB, TRT 13,026 MiB.
- **Physics check.** TRT b=1 decode of about 78 tok/s is 12.8 ms/step. The weight-read floor
  is 8.5 GB / 896 GB/s = 9.5 ms (about 105 tok/s ceiling), so TRT reaches about 74% of
  the bandwidth limit (9.5 / 12.8): plausible, not magic. HF takes about 100 ms/step against about 6 ms to
  read 5.4 GB of NF4 weights, so HF decode is not bandwidth-bound: the time goes to the
  bitsandbytes dequantise step and the Python `generate()` overhead per step. This also
  explains why the HF per-sequence rate is flat at 10-12 tok/s from b=1 to b=8 and the total
  throughput scales about linearly with b (rag 10.1 -> 77.6 tok/s, short 10.0 -> 88.5).
- TTFT speedup shrinks on `short` at b=4/8 (1.5x): with 36-token prompts prefill is tiny and
  both sides are dominated by the first decode step.
**Bugs / lessons:**
- (a) HF `peak_mib` was cumulative across cells: the torch caching allocator keeps freed
  blocks reserved and nvidia-smi sees them, so short b=1 (36-token prompt) read 8,990 MiB,
  above rag b=1 at 8,007. Fixed with `gc.collect()` + `torch.cuda.empty_cache()` + a short
  sleep before each cell and a recorded `cell_start_mib`. In the smoke run short b=1 is now
  7,593 MiB against 8,948 for rag b=4.
- (b) `platform.release()` returns "10" on Windows 11; the report said "Windows 10". Fixed by
  reading the build number (>= 22000 is Windows 11), with a unit test.
- (c) Docker Desktop was not running at first (exit 127 from `scripts/trtllm.sh`); start it
  before running the container.
- (d) The N=8 smoke decode rates were about 50% too high for HF (15-18 vs 10 tok/s at N=128):
  too few decode steps to measure, so smoke runs check plumbing, not speed.
**Finding (variance):** TRT b=1 decode read rag 88.2 and short 73.9 tok/s in the main run, but
a reversed-order rerun (short first, b=1 only) gave 78.0 and 78.0, so the gap was run
variance, not a scenario effect. SM clocks swung between 1,545 and 2,820 MHz while the
temperature stayed at 49-66 C (not thermal). Between-run spread is about +-10%; HF reruns
agree within about 3% on decode.
**Next:** `src/eval/answer_eval.py` over the 282 val questions x 4 configs (token F1, code-span
recall, grounded-span rate, answer length), run overnight; then the Gradio app (session 4).
