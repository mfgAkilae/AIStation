# AI Station — Model Catalog

AI Station includes **71 curated models** across **5 model families** plus automatic discovery of arbitrary **Local GGUFs**.

## 1. Qwen4 35B A3B (25 models · 1M Context)

| Model ID | Engine | Quant | Best For |
| :--- | :--- | :--- | :--- |
| `qwen4-basalt` | Basalt 0.8.0 | Calibrated NVFP4 pack (34.4 GB, DFlash-2 + MTP; zero-copy legacy 45.4 GB reuse) | **32 GB Blackwell Ideal Default** — 1M ctx, tensor-core batched NVFP4 KV, DFlash-2, auto RAM/SSD placement, unified Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-nvidia-nvfp4` | Basalt 0.8.0 | NVIDIA ModelOpt NVFP4 experts + BF16 PLE + INT8 dense/head + RadixArk DFlash-2 & MTP (63.8 GB, `ncls-p/Qwen4-35B-NVIDIA-NVFP4-Basalt`) | **32 GB Blackwell · Official NVIDIA ModelOpt NVFP4** — GPQA Diamond 86.70% / Terminal-Bench 2.1 85.67%, BF16 PLE (direct NVMe or >= 64 GB RAM), ~402–1,289 tok/s decode & ~34.6K tok/s prefill on RTX 5090 |
| `qwen4-basalt-mxfp8` | Basalt 0.8.0 | 8-bit MXFP8 experts + Q8_0 dense/PLE (61.9 GB, DFlash-2 + MTP) | **32 GB Blackwell Max Precision (>= 64 GB RAM)** — KLD 0.039 / 95.4% BF16 Top-1, 1M ctx, INT8/NVFP4 KV, adaptive GPU/RAM experts, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-ista-iq3xxs` | Basalt 0.8.0 | Native ISTA GSQ-RCO IQ3_XXS (3.25 bpw, bit-identical experts) + Q8_0 PLE + Dec-7 MTP (auto-converted from ISTA GGUF) | **16–32 GB Blackwell (RTX 5060 Ti 16 GB / 5070 Ti / 5080 / 5090)** — 544 conv / 1,007 struct / 493 prose tok/s & 17K pp16k on RTX 5090 (>2× llama.cpp CUDA), 1M ctx, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-ista-iq2s` | Basalt 0.8.0 | Native ISTA GSQ-RCO IQ2_S (2.75 bpw, bit-identical experts) + Q8_0 PLE + Dec-7 MTP (auto-converted from ISTA GGUF) | **12–32 GB Blackwell (RTX 5070 / 5060 Ti / 5090 + ComfyUI)** — 562 conv / 1,096 struct / 502 prose tok/s & 16.9K pp16k on RTX 5090 (~14.5 GiB VRAM total), 1M ctx, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-cyber-rezraf` | Basalt 0.8.0 | Calibrated IEEE-FP32 GPTQ NVFP4 + int8 dense + DFlash-2 & MTP (34.4 GB, `rezraf/Qwen4-35B-A3B-Cyber` v3) | **Cybersecurity · AppSec, CVE Remediation, YARA/Sigma, SOC & Fable-5 Coding** on 32 GB Blackwell (1M ctx, MIT) |
| `qwen4-basalt-cyber-sergiogmn` | Basalt 0.8.0 | Calibrated GPTQ NVFP4 + Multilingual Fix v3.2 + Cyber-Frost DFlash-2 & MTP (34.4 GB, `johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt`) | **Cybersecurity · Vulnerability Research, Red-Teaming & CTI** on 32 GB Blackwell (1M ctx, Apache-2.0) |
| `qwen4-basalt-cyber-rumiii` | Basalt 0.8.0 | Rumiii BF16 attention splice + Calibrated GPTQ NVFP4 experts + DFlash-2 & MTP (34.4 GB, `Rumiii/Qwen4-35B-A3B-CyberDefence`) | **Cybersecurity · Defensive Blue Team, SOC, MITRE ATT&CK, NIST & IR/DFIR** on 32 GB Blackwell (1M ctx, Apache-2.0) |
| `qwen4-basalt-ista-cyber-rezraf` | Basalt 0.8.0 | ISTA GSQ-RCO IQ3_XXS (3.25 bpw, AtomicChat 1.8 RCO experts) + rezraf Q8_0 dense + Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · rezraf Cyber v3 in 14 GB GPU** on 16–32 GB Blackwell (1M ctx, native Basalt IQ kernels) |
| `qwen4-basalt-ista-cyber-sergiogmn` | Basalt 0.8.0 | Official ISTA GSQ-RCO IQ3_XXS (3.25 bpw, `sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`) + shared Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · Official sergiogmn ISTA IQ3_XXS** on 16–32 GB Blackwell (>2× llama.cpp CUDA, 14 GB GPU, 1M ctx) |
| `qwen4-basalt-ista-cyber-rumiii` | Basalt 0.8.0 | ISTA GSQ-RCO IQ3_XXS (3.25 bpw) + Rumiii Q8_0 BF16 attention splice + Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · Rumiii CyberDefence in 14 GB GPU** on 16–32 GB Blackwell (1M ctx, bit-identical ISTA experts) |
| `qwen4-strata-compact` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | Compact pack (11.5 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **12–16 GB AMD Radeon (RX 6800 XT / 9070 / 9070 XT)** — main `strata` engine (automatic `strata-q4-lite` fallback on HIP for Loop T=2 / multi-slot / tight disk; RDNA4 `--ple-io mmap` in RAM page cache when RAM permits + 1280 MiB Windows / 1024 MiB Linux reserve) |
| `qwen4-strata-balanced` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | Balanced pack (22.6 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **24 GB GPUs (RX 7900 XTX / RTX 4090) & 16 GB hybrid (>= 32–48 GB RAM)** — 96.8% BF16 top-1 match |
| `qwen4-strata-ultra` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | Ultra pack (28.1 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **32 GB AMD (R9700) & non-Blackwell CUDA** — 97.6% BF16 top-1 match (KL 0.013) |
| `qwen4-strata-iq2s` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | ISTA GSQ-RCO IQ2_S GGUF (13.4 GB, 2.75 bpw, 95.3% BF16 recovery) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16 GB AMD RX 9070 / 9070 XT Allrounder** — native HIP/CUDA main engine with `STRATA_SPEC_COST=1`; reuses `Qwen4-35B-A3B-ISTA-GSQ-RCO` shard 1 + PLE (one-time local pack prep, 0 GB extra download) |
| `qwen4-strata-iq3xxs` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | ISTA GSQ-RCO IQ3_XXS GGUF (15.5 GB, 3.25 bpw, near-BF16 avg) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16–32 GB AMD RX 9070 / 9070 XT Max Precision** — native HIP/CUDA main engine with dynamic expert cache; reuses `Qwen4-35B-A3B-ISTA-GSQ-RCO` shard 1 + PLE |
| `qwen4-strata-q3kxxs` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | ISTA GSQ-RCO Q3_K_XXS GGUF (14.5 GB, 3.0 bpw, KL 0.098) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16 GB AMD RX 9070 / 9070 XT (>= 48–64 GB RAM)** — K-quant experts enabling Strata's MMQ K-quant prefill on RDNA 4 |
| `qwen4-strata-q3k` | Strata 0.2.33 (HIP 0.1.83 / CUDA 0.1.83) | ISTA GSQ-RCO Q3_K GGUF (16.6 GB, 3.5 bpw) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16–24 GB AMD RX 9070 / XT / RX 7900 XTX (>= 48–64 GB RAM)** — higher-precision 3.5-bit K-quant with MMQ K-quant prefill |
| `qwen4-ista-iq3xxs` | llama.cpp b13435 (CUDA / Vulkan / ROCm 10.0) | ISTA GSQ-RCO 3.25-bit (14.0 GB GPU) + Q8_0 PLE (RAM when host RAM fits, else lazy SSD) + `ngram-mod,draft-mtp` (16–32 GB CUDA) / `ngram-mod` (12 GB CUDA) / DFlash-2 (Vulkan) | **8–24 GB NVIDIA (RTX 5070 Ti / 4090 / 4070 Ti / 3080 Ti / 3060), AMD Radeon Vulkan/ROCm, & 100% VRAM-resident 1M on RTX 5090 (< 64 GB RAM) / R9700** — matches BF16 5-benchmark avg at 14 GB GPU |
| `qwen4-ista-iq2s` | llama.cpp b13435 (CUDA / Vulkan / ROCm 10.0) | ISTA GSQ-RCO 2.75-bit (11.9 GB GPU) + shared Q8_0 PLE + calibrated CUDA `ngram-mod` (12 GB) / DFlash-2 (Vulkan) | **8–12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070 / 4060) & tight 16 GB desktop-VRAM setups (RX 6800 XT)** — 95.3% BF16 recovery, ~60–72% GPU on 12 GB CUDA / 100% GPU resident on 16 GB |
| `qwen4-ista-cyber-sergiogmn` | llama.cpp b13435 (CUDA / Vulkan / ROCm 10.0) | Official `sergiogmn` ISTA GSQ-RCO 3.25-bit (14.0 GB GPU) + shared Q8_0 PLE + `ngram-mod,draft-mtp` | **Cybersecurity · Non-Blackwell CUDA & AMD Vulkan/ROCm** — runs sergiogmn Cyber ISTA IQ3_XXS with zero-copy shared Q8_0 PLE |
| `qwen4-nvfp4` | llama.cpp b13435-nvfp4kv | NVFP4 + PLE GGUF | llama.cpp 4-profile tuning (`coding`, `coding-ram`, `coding-agents`, `throughput`) |
| `qwen4-q4` | llama.cpp b13435-nvfp4kv | Q4_K_M + MTP | 1M context Qwen4 on 24–32 GB NVIDIA GPUs with dynamic `--n-cpu-moe` |
| `qwen4-q6` | llama.cpp b13435-nvfp4kv | Q6_K + Q8 MTP | High-precision 6-bit Qwen4 on 32 GB GPU + 64+ GB RAM |
| `qwen4-q8` | llama.cpp b13435-nvfp4kv | Q8_0 + Q8 MTP | Reference 8-bit Qwen4 on 32 GB GPU + 96+ GB RAM |

On single-GPU `qwen4-basalt`, Max Speed waits up to 30 seconds for enough free VRAM to fit all 10,240 experts before launch. If memory stays busy, Basalt starts with adaptive GPU/RAM placement. Check **Expert Cache (GPU)** after startup. If the count is low after another workload exits, restart the model when idle to resize the cache.

## 2. GLM-5.3 / Steam 320B (3 models · Basalt 0.8.0 / 0.9.0-loop2 `glm5next` · RTX 5090 + 96–256 GB RAM)

| Model ID | Engine | Quant | Best For |
| :--- | :--- | :--- | :--- |
| `glm-steam-320b-nvfp4` | Basalt 0.8.0 / 0.9.0 (`glm5next`) | Calibrated NVFP4 routed experts (159.5 GiB in RAM + copies-only VRAM cache) + Q5_K/Q6_K dense (~6.6 GiB VRAM) + CUDA-pinned NVFP4 `blk.45` MTP (`--spec 3`, `tools/convert_glm5next_nvfp4.py`) | **RTX 5090 + 192–256 GB RAM (Max Precision)** — TheDrummer GLM-Steam-320B-A18B-v2 (320B MoE / 18B active, KDA + Sparse MLA + mHC), KLD `0.107` (20c) / `0.124` (100c) vs BF16, zero-copy reuse from `TheDrummer/GLM-Steam-320B-A18B-v2-NVFP4.basalt` |
| `glm-steam-320b-exl3` | Basalt 0.9.0-loop1+ (`glm5next`) | EXL3 3.14bpw routed experts (107.6 GiB in RAM — fits under Windows WDDM 50% pin cap on 256 GB RAM; AVX2 CPU path) + Q5_K/Q6_K dense (~6.6 GiB) + blk.45 MTP (`--spec 3`) | **RTX 5090 + 128–256 GB RAM (solo or peer on 0.9.0-loop2+)** — MikeRoz `3.14bpw-h6-sc-exl3` spliced onto the NVFP4 base pack (`TheDrummer/GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.basalt`); ~33% smaller experts for faster RAM-bound decode |
| `glm-steam-320b-exl3-hybrid` | Basalt 0.9.0-loop2+ (`glm5next`) | EXL3 v8 per-expert hybrid (top 84/288 hottest experts/layer at 3–4 bpw, cold at 2.0 bpw; 81.9 GiB experts, 92.3 GiB total, avg 2.299 bpw; AVX2 CPU path) + Q5_K/Q6_K dense + blk.45 MTP (`--spec 3`) | **RTX 5090 + 96–256 GB RAM (Hybrid Speed / Dual-GPU Peer)** — locally spliced via `tools/convert/splice_glm5_exl3_v8.py` (`TheDrummer/GLM-Steam-320B-A18B-v2-EXL3-hybrid-3.14-2.0.basalt`); 25.7 GiB smaller than 3.14bpw with CUDA graphs, 512 MiB reserve & Ampere/Ada peer offload |

## 3. Qwen3.8 27B (6 models · 500+ tok/s · q27 0.12.0)

| Model ID | Category | Quant | Notes |
| :--- | :--- | :--- | :--- |
| `qwen38-gittensor` | Standard | NVFP4 + DSpine b16 | **32 GB Blackwell (< 32 GB RAM) Ideal Default** — 100% VRAM, 262K, 500+ tok/s |
| `qwen38-gdnfp4` | Standard | NVFP4 + FP8 Attn | Higher attention fidelity |
| `qwen38-whitehat` | Cybersecurity | NVFP4 | Quadux IT security / red-team fine-tune |
| `qwen38-huihui` | Uncensored | NVFP4 | Surgically abliterated middle layers (18–51) |
| `qwen38-fleetml` | Uncensored | NVFP4 | OrcaRouter direct uncensored build |
| `qwen38-aeon` | Uncensored | NVFP4 + FP8 Mixed | Highest-precision uncensored Qwen3.8 |

## 4. Gemma 4 (16 curated models · llama.cpp b13435 CUDA / Vulkan / ROCm)

- **Official 31B Dense:** `gemma4-31b-q4xl-32g` (**32 GB non-Blackwell Ideal Default**), `gemma4-31b-q5xl-32g`, `gemma4-31b-qat-24g` (Google QAT + QAT MTP)
- **Official 26B-A4B MoE:** `gemma4-26b-a4b-q6k-32g`, `gemma4-26b-a4b-q4xl-24g` (**24 GB Ideal Default**), `gemma4-26b-a4b-iq3-16g`
- **Official 12B & E4B:** `gemma4-12b-q8-16g`, `gemma4-12b-q4xl-12g` (**12 GB Ideal Default**), `gemma4-e4b-q8-12g` (**8–10 GB Ideal Default**)
- **Featured Fine-Tunes:** `artemis-v1.2-q5ks-32g`, `artemis-v1.2-q4km-24g`, `sprinkle-vanilla-q6k-32g`, `sprinkle-vanilla-iq4xs-24g`
- **Uncensored (Heretic):** `heretic-31b-q5km-32g`, `heretic-31b-q4km-24g`, `heretic-26b-a4b-q6k-32g`

## 5. Inkling 2 Mini (21 curated models · llama.cpp b13435 CUDA / Vulkan / ROCm)

- **32 GB / 24 GB Standard:** `nvfp4-dflash2-32g`, `q8xl-dflash2-32g`, `q4xl-dflash2-32g`, `q4xl-dspark-32g`, `iq4xs-dflash2-24g`, `iq4nl-dflash2-24g`
- **16 GB / 12 GB Standard:** `iq3-dflash2` (**16 GB Ideal Default** · **12 GB Max Precision via Prelude/Coda offload, 100% Loop Core GPU**), `iq3-dflash2-q8`, `iq3-dspark`, `q3xl-ngram`, `q2xl-dflash2-12g` (**12 GB Allrounder**), `iq2-128k-dflash2` (**12 GB Speed / 256K Long Context**)
- **Cybersecurity:** `cyber-iq4nl-32g`, `cyber-iq3-16g`, `cyber-q2xl-12g`
- **Uncensored / Unbound v3.1 (Prime anti-overthink):** `unbound-q4km-32g`, `uncensored-q4k-32g`, `unbound-q6k-32g`, `uncensored-iq3-16g`, `unbound-iq3m-16g`, `uncensored-iq2-12g`

## 5. Arbitrary Local GGUFs

Drop any `.gguf` into your models folder, add a folder to `scan_dirs`, or run `python run-station.py --model-file C:\path\to\model.gguf`. AI Station parses the GGUF v3 header directly in Python to compute exact VRAM/KV budgets and automatically pair compatible MTP/DFlash drafters and vision `mmproj` files.
