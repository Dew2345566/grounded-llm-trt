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

## Session 12
Not recorded.
