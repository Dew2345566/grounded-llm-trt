# Design Decisions

Running log. Each entry: what was decided, what the alternatives were, and why.
Written as decisions are made, not reconstructed at the end.

## Template

### [Date] — Decision title
**Choice:**
**Alternatives considered:**
**Reasoning:**
**Revisit if:**

---

### 2026-07-27 — Hand-written training loop instead of HF Trainer
**Choice:** Implement the QLoRA training loop manually.
**Alternatives considered:** `transformers.Trainer`, `trl.SFTTrainer`, Axolotl.
**Reasoning:** The abstractions hide gradient accumulation, loss masking, and mixed-precision
handling — exactly the mechanics this project exists to demonstrate understanding of.
**Revisit if:** Multi-GPU distributed training becomes necessary.

### 2026-08-04 — Completion-only loss
**Choice:** Labels are `-100` on every prompt token; loss is computed only on the answer.
**Alternatives considered:** Loss over the whole sequence (prompt + answer).
**Reasoning:** The prompt contains the question (and later retrieved context); training on
it teaches the model to reproduce questions rather than answer them, and dilutes the
gradient. Masking keeps the signal on the completion.
**Revisit if:** Training on long retrieved contexts where learning to quote them is wanted.

### 2026-08-02 — Split by document, not by question
**Choice:** Train/validation split on source documents: train 1,881 / val 282 pairs, zero
document leakage.
**Alternatives considered:** Random split over Q&A pairs.
**Reasoning:** Several questions come from the same chunk and share facts, so a random split
would put near-duplicates on both sides and flatter the validation loss. Cross-platform twin
documents (Ubuntu/RHEL, Python/C++) still leak a little: 39.7% of val questions have >90%
vocabulary coverage.
**Revisit if:** The twin-document leakage needs closing (group twin documents before splitting).

### 2026-07-29 — Exact tokenizer counts instead of chars/4
**Choice:** Count tokens with the real tokenizer of the consuming model (bge for chunks, with
a 512 limit; Llama for prompts) and re-measure the assembled string.
**Alternatives considered:** The `chars/4` heuristic; summing per-unit token counts.
**Reasoning:** chars/4 is off by about 44% on technical text (snake_case, paths and flags
tokenise at ~2.2 chars/token). Summing per-unit counts produced 47 chunks over the limit;
`enforce_limit()` re-measures the joined string.
**Revisit if:** The embedding model or its context length changes.

### 2026-08-10 — Exact matmul + topk instead of a vector database
**Choice:** Normalised embedding matrix, one matmul, `torch.topk`.
**Alternatives considered:** FAISS, a vector database.
**Reasoning:** 5,893 x 768 fits in memory, search is exact, and 2,163 queries run in about
30 s on the RTX 5070 Ti. An approximate index adds a dependency and recall loss with no
speed need at this size.
**Revisit if:** The corpus grows by orders of magnitude (millions of chunks).

### 2026-08-04 — fp16 + GradScaler on the T4
**Choice:** fp16 compute with `torch.cuda.amp.GradScaler`, in the order scale/backward,
unscale_, clip_grad_norm_, step, update.
**Alternatives considered:** bf16.
**Reasoning:** Turing (T4, sm_75) has no native bf16. fp16 needs loss scaling to avoid
gradient underflow.
**Revisit if:** Training on Ampere or newer (for example the RTX 5070 Ti), where bf16 needs no scaler.

### 2026-08-04 — Checkpoint selection by validation loss
**Choice:** Use the step-100 checkpoint (val loss 1.4835, perplexity 4.41), not the final
step of 351.
**Alternatives considered:** Final checkpoint; fixed number of epochs.
**Reasoning:** Validation loss is lowest at step 100 and the model overfits after about one
epoch on 1,881 examples.
**Revisit if:** The training set grows or regularisation changes the overfitting point.

### 2026-12-04 — 2x2 ablation {base, tuned} x {no context, context}, not three columns
**Choice:** Run four configurations: base, base + RAG, tuned, tuned + RAG.
**Alternatives considered:** Three columns (base, tuned, tuned + RAG).
**Reasoning:** Without base + RAG you cannot tell whether fine-tuning adds anything once
retrieval is present. Measured: for facts it does not here (both RAG configs copy
`python3-colcon-common-extensions` for Ubuntu and RHEL), but it does for brevity (27.3 vs 85
mean new tokens with context).
**Revisit if:** The val-set evaluation shows the fine-tune adding correctness on top of retrieval.

### 2026-12-04 — Regenerate every column on one machine and dtype
**Choice:** Re-run the no-context cells on the RTX 5070 Ti (fp16 compute) instead of reusing
the Session 9 outputs from the T4.
**Alternatives considered:** Reuse `benchmarks/ablation_base_vs_tuned.json` for the first two columns.
**Reasoning:** Greedy decoding is not reproducible across GPUs with 4-bit matmuls. Measured:
0/6 base answers and 5/6 tuned answers reproduced Session 9, so mixing machines would mix
numerical drift into the comparison.
**Revisit if:** A deterministic-kernel setting makes cross-GPU output stable.

### 2026-12-04 — Load once and toggle with `disable_adapter()`
**Choice:** Load the 4-bit base once, wrap it with the LoRA adapter, and run the base
configurations inside `model.disable_adapter()`.
**Alternatives considered:** Load the base and the adapter model separately.
**Reasoning:** One 5.9 GB load (peak 7.06 GB) instead of two, and "base" is guaranteed to be
the same quantised weights as "tuned".
**Revisit if:** The adapter is merged (Phase 4) and the two models become separate checkpoints.

### 2026-12-04 — Streaming per-shard merge instead of `merge_and_unload()`
**Choice:** Merge the adapter ourselves, one safetensors shard at a time: W' = W + scale *
(B @ A) in fp32, rounded once to bf16, then write the shard and free it.
**Alternatives considered:** peft `merge_and_unload()` on a loaded model.
**Reasoning:** Peak RAM about 12 GB (measured 12.4 GB RSS) versus at least 16 GB for a full
bf16 model in memory on a 34 GB machine with about 13 GB free. The mechanics are also
explicit and measurable: every module gets its rounding loss (median 0.15, max 0.31) and a
delta-path check.
**Revisit if:** RAM drops further. Then stream the writes tensor by tensor with `safe_open`
instead of serialising the whole shard.

### 2026-12-04 — Verify on the delta path, and prove the check with mutation tests
**Choice:** Compare d_merged = x (W' - W)^T with d_ref = scale * x A^T B^T, and run mutation
tests (wrong scale in both directions, wrong-module delta) that must fail the check.
**Alternatives considered:** Compare the full layer output of merged vs base + adapter.
**Reasoning:** A check must be able to fail on the bug it exists for. The update is about 1%
of the output, so the full-output metric passed a 2x scale error at 0.0055 (threshold 0.01).
The delta-path error flags 0.5x scale at 1.08 and 2x scale at 0.50, while a correct merge
scores 0.08-0.26 (bf16 rounding noise); threshold 0.4 sits between them.
**Revisit if:** The adapter changes (DoRA, bias terms, rank patterns): the merge formula
and this check would both need to change, and the merge script aborts on those configs.

### 2026-12-04 — FP8 per-tensor (ModelOpt FP8_DEFAULT_CFG) as the TRT-LLM format
**Choice:** Quantise the merged bf16 model to FP8 (per-tensor, weights and activations) with
ModelOpt `FP8_DEFAULT_CFG`; `lm_head` and `embed_tokens` stay bf16.
**Alternatives considered:** NVFP4 (about 5 GB, faster on Blackwell, more error); INT4-AWQ
(weight-only, activations stay 16-bit).
**Reasoning:** Exact-string fidelity comes first, because the project's finding is that
retrieval supplies exact strings. FP8 is 8.47 GB (down from 16.07 GB bf16), which leaves room
for the KV cache on 16 GB. Measured: both RAG answers still contain
`python3-colcon-common-extensions`.
**Revisit if:** The benchmark shows memory-bound decode where NVFP4 would pay off, or if
fidelity on the 282-question eval is fine and a smaller format is worth testing.

### 2026-12-04 — Calibrate on in-domain ROS2 chunks
**Choice:** Calibrate on 128 seeded ROS2 doc chunks (40/169/499 tokens, min/median/max).
**Alternatives considered:** Generic text; the 6 eval questions.
**Reasoning:** The activation scale is amax/448, so out-of-domain text underestimates amax and
clips real prompts. Measured: the median input amax was 8.44 with 4 samples and 9.69 with 128;
weight amax was identical in both runs (0.050/0.339/0.832) because it does not depend on data.
The calibration data (doc chunks) is not the eval set (the 6 questions).
**Revisit if:** The input amax keeps growing with more samples, or outputs show clipping.

### 2026-12-04 — Rebuild RAG prompts from stored chunk_ids and pass token ids
**Choice:** The TRT-LLM run rebuilds each RAG prompt from the chunk_ids stored in
`benchmarks/ablation_rag.json` instead of re-retrieving, and passes pre-tokenised ids to the
engine.
**Alternatives considered:** Re-run retrieval; pass text and let TRT-LLM tokenise.
**Reasoning:** Only one variable should change (runtime + quantisation). Proof: prompt token
counts match HF for 12/12 prompts, rebuilt `context_chars` equal the stored values, and the
engine echoes back the exact ids (33/33 checks pass).
**Revisit if:** The prompt template or retriever changes.

### 2026-12-04 — Spike engine settings
**Choice:** KV `free_gpu_memory_fraction` 0.3, `max_batch_size` 1, `max_seq_len` 2048, block
reuse off.
**Alternatives considered:** The default fraction 0.9.
**Reasoning:** The spike answers 6 questions at batch 1, so a small KV pool is enough and
keeps the GPU free for other work (13,526 MiB used after load).
**Revisit if:** Session 3 benchmarks batch 4 and 8: raise the fraction and batch size.

### Corpus is not pinned — reproducibility gap
Cloned 2026-07-28 → 334 files, 4,707 sections, 5,893 chunks.
Cloned 2026-08-xx → 336 files, 4,758 sections, 5,950 chunks.
ros2_documentation moves; --depth 1 always fetches HEAD, so benchmark numbers
cannot be reproduced from the quickstart as written.
Fix: pin a commit SHA in the clone step.
Also confirmed on a second machine: chars/4 estimate gives 5,167 chunks vs
5,950 with the real tokenizer (+15%).

### 2026-12-05 — Benchmark method: forced length + T_1/T_N subtraction
**Choice:** For each (scenario, b) cell, time a run that produces exactly 1 new token (T_1) and
a run that produces exactly 128 (T_N), take medians over 3 reps after 1 warm-up, and derive
TTFT = T_1 and decode tok/s = b*(N-1)/(T_N - T_1). Output length is forced on both backends
(HF `min_new_tokens == max_new_tokens`, TRT `ignore_eos`) and every run's token counts are
checked. Both runtimes receive the same token ids, fingerprinted by a SHA-256 stored in each
JSON; `--report` refuses to merge files whose hashes differ.
**Alternatives considered:** Streaming with per-token timestamps; `trtllm-bench`; per-token
callbacks or a logits processor that records timestamps.
**Reasoning:** HF `generate()` exposes no per-token times, and streaming or callbacks add work
to the very loop being timed (per-step Python overhead already dominates the HF loop).
If one backend stops early at an EOS the other does not hit, it looks faster while doing less
work, so forcing the length is what makes the rates comparable. The subtraction removes
prefill and the first token without any timestamps. `trtllm-bench` has no HF counterpart, so
it would not be the same measurement on both sides. Measured: all 39 HF and 40 TRT checks pass,
including exact token counts per request and the identical prompt hash (`9f32b06af343dd09`).
**Revisit if:** vLLM is added as a third backend, or p99 latency under concurrent load matters
(this method measures one closed batch, not a request stream).

### 2026-12-05 — Batches cycle the 6 prompts; KV block reuse off
**Choice:** A batch of size b is the scenario's six prompts cycled to length b (b=8 repeats
prompts 1 and 2). TRT-LLM runs with KV block reuse disabled.
**Alternatives considered:** Different prompts per batch slot (only 6 exist per scenario);
block reuse on (the TRT-LLM default).
**Reasoning:** With reuse on, a duplicated prompt in the batch would get a free prefix-cache
hit that HF does not get, which would flatter TTFT on TRT-LLM. Cycling keeps the b=1, b=4 and
b=8 batches nested and identical on both backends.
**Revisit if:** The benchmark should model a production server, where prefix caching (shared
system prompt or repeated context) is a real advantage worth measuring separately.
