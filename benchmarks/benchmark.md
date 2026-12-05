# Benchmark: HF Transformers NF4 vs TensorRT-LLM FP8

Hardware: NVIDIA GeForce RTX 5070 Ti (16 GB), driver 591.86, host Windows 11 (build 26200); TensorRT-LLM ran in the NGC container under WSL2 (Linux 6.6.87.2-microsoft-standard-WSL2 (WSL2)). Desktop session active on the same GPU.

- HF: transformers 5.14.1, bitsandbytes 0.50.2, torch 2.11.0+cu128, model `D:/llm/merged/llama3-8b-ros2-bf16`, NF4 + double quant, bf16 compute, sdpa.
- TRT-LLM: 1.4.0rc4, torch 2.14.0a0+b2c75dd062.nv26.09, model `/llm/quant/llama3-8b-ros2-fp8`, quantisation `{'quant_algo': 'FP8', 'kv_cache_quant_algo': None, 'exclude_modules': ['lm_head', 'model.embed_tokens']}`.
- Prompts (identical token ids, sha256 `9f32b06af343dd09`):
  - `rag`: 6 prompts, 766/1133/1212 tokens (min/median/max)
  - `short`: 6 prompts, 35/36/39 tokens (min/median/max)

Load: HF 60.4 s, TRT-LLM 213.8 s. GPU memory.used idle before load: HF 1656 MiB, TRT 2128 MiB; after load: HF 7483 MiB, TRT 13026 MiB.

Method: greedy decoding, exactly 128 new tokens per request on both backends (forced), median of 3 timed runs after one warm-up. TTFT = median time to generate 1 token for the whole batch. Decode tok/s = b*(128-1)/(T_128 - T_1), aggregate over the batch; per-sequence is that divided by b. A batch of size b is the scenario's six prompts cycled to length b. HF pads on the left to the longest prompt; TRT-LLM batches in-flight without padding, KV block reuse off. Peak MiB is the maximum nvidia-smi memory.used seen in the (scenario, b) window (includes the desktop).

## Scenario `rag`

| b | TTFT HF (ms) | TTFT TRT (ms) | TTFT speedup | decode HF (tok/s) | decode TRT (tok/s) | decode speedup | e2e HF (s) | e2e TRT (s) | e2e speedup | peak HF (MiB) | peak TRT (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 340.8 | 66.8 | 5.11x | 10.3 | 88.2 | 8.59x | 12.70 | 1.51 | 8.43x | 7970 | 13142 |
| 4 | 1154.9 | 290.7 | 3.97x | 44.8 | 274.0 | 6.12x | 12.50 | 2.14 | 5.83x | 8987 | 13894 |
| 8 | 2262.6 | 536.8 | 4.22x | 93.0 | 520.5 | 5.60x | 13.19 | 2.49 | 5.30x | 10439 | 14300 |

| b | per-seq HF (tok/s) | per-seq TRT (tok/s) | total HF (tok/s) | total TRT (tok/s) |
|---|---|---|---|---|
| 1 | 10.3 | 88.2 | 10.1 | 85.0 |
| 4 | 11.2 | 68.5 | 41.0 | 238.8 |
| 8 | 11.6 | 65.1 | 77.6 | 411.5 |

## Scenario `short`

| b | TTFT HF (ms) | TTFT TRT (ms) | TTFT speedup | decode HF (tok/s) | decode TRT (tok/s) | decode speedup | e2e HF (s) | e2e TRT (s) | e2e speedup | peak HF (MiB) | peak TRT (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 131.2 | 40.6 | 3.23x | 10.1 | 73.9 | 7.35x | 12.77 | 1.76 | 7.25x | 7780 | 14294 |
| 4 | 118.3 | 75.5 | 1.57x | 44.5 | 288.6 | 6.48x | 11.53 | 1.84 | 6.28x | 7870 | 14295 |
| 8 | 127.8 | 84.7 | 1.51x | 88.8 | 557.0 | 6.28x | 11.58 | 1.91 | 6.06x | 7955 | 14281 |

| b | per-seq HF (tok/s) | per-seq TRT (tok/s) | total HF (tok/s) | total TRT (tok/s) |
|---|---|---|---|---|
| 1 | 10.1 | 73.9 | 10.0 | 72.7 |
| 4 | 11.1 | 72.1 | 44.4 | 278.9 |
| 8 | 11.1 | 69.6 | 88.5 | 536.5 |

Speedups: TTFT and e2e are HF time / TRT time, decode is TRT rate / HF rate, so a value above 1 always means TensorRT-LLM is faster.

## Caveats

- The runtime and the weight format change together: NF4 (bitsandbytes, dequantise-then-matmul) vs FP8 (ModelOpt, FP8 tensor cores). bf16 weights (16 GB) do not fit the 16 GB card, so an NF4-vs-FP8 split inside one runtime was not possible here. The speedup is the speedup of the *pair*, not of the compiler alone.
- TRT-LLM preallocates its KV cache pool (a fixed fraction of the memory free after the weights), so its peak MiB is a reservation and is nearly constant across b; HF grows its cache on demand.
- The medians are within one run; between separate runs the decode rate moved more, because GPU boost clocks are not locked (locking needs admin rights); see docs/LIMITATIONS.md for the measured spread. Treat differences of 10-15% between cells as noise; the speedups are far larger than that.
- One GPU, one machine, one model, six prompts per scenario, 3 repetitions: the medians are stable, but they are not a population statistic. Greedy output is not guaranteed identical across the two quantisations; lengths are forced so that throughput does not depend on it.
