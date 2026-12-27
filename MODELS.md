# AI Station — Model Catalog

AI Station includes **119 curated models** across **7 model families** plus automatic discovery of arbitrary **Local GGUFs**.

## 1. Qwen4 35B A3B (25 models · 1M Context)

| Model ID | Engine | Quant | Best For |
| :--- | :--- | :--- | :--- |
| `qwen4-basalt` | Basalt | Calibrated NVFP4 pack (34.4 GB, DFlash-2 + MTP; zero-copy legacy 45.4 GB reuse) | **32 GB Blackwell Ideal Default** — 1M ctx, tensor-core batched NVFP4 KV, DFlash-2, auto RAM/SSD placement, unified Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-nvidia-nvfp4` | Basalt | NVIDIA ModelOpt NVFP4 experts + BF16 PLE + INT8 dense/head + RadixArk DFlash-2 & MTP (63.8 GB, `ncls-p/Qwen4-35B-NVIDIA-NVFP4-Basalt`) | **32 GB Blackwell · Official NVIDIA ModelOpt NVFP4** — GPQA Diamond 86.70% / Terminal-Bench 2.1 85.67%, BF16 PLE (direct NVMe or >= 64 GB RAM), ~402–1,289 tok/s decode & ~34.6K tok/s prefill on RTX 5090 |
| `qwen4-basalt-mxfp8` | Basalt | 8-bit MXFP8 experts + Q8_0 dense/PLE (61.9 GB, DFlash-2 + MTP) | **32 GB Blackwell Max Precision (>= 64 GB RAM)** — KLD 0.039 / 95.4% BF16 Top-1, 1M ctx, INT8/NVFP4 KV, adaptive GPU/RAM experts, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-ista-iq3xxs` | Basalt | Native ISTA GSQ-RCO IQ3_XXS (3.25 bpw, bit-identical experts) + Q8_0 PLE + Dec-7 MTP (auto-converted from ISTA GGUF) | **16–32 GB Blackwell (RTX 5060 Ti 16 GB / 5070 Ti / 5080 / 5090)** — 544 conv / 1,007 struct / 493 prose tok/s & 17K pp16k on RTX 5090 (>2× llama.cpp CUDA), 1M ctx, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-ista-iq2s` | Basalt | Native ISTA GSQ-RCO IQ2_S (2.75 bpw, bit-identical experts) + Q8_0 PLE + Dec-7 MTP (auto-converted from ISTA GGUF) | **12–32 GB Blackwell (RTX 5070 / 5060 Ti / 5090 + ComfyUI)** — 562 conv / 1,096 struct / 502 prose tok/s & 16.9K pp16k on RTX 5090 (~14.5 GiB VRAM total), 1M ctx, Looped-Qwen4 v2.2 T=2/T=3/LoopCD |
| `qwen4-basalt-cyber-rezraf` | Basalt | Calibrated IEEE-FP32 GPTQ NVFP4 + int8 dense + DFlash-2 & MTP (34.4 GB, `rezraf/Qwen4-35B-A3B-Cyber` v3) | **Cybersecurity · AppSec, CVE Remediation, YARA/Sigma, SOC & Fable-5 Coding** on 32 GB Blackwell (1M ctx, MIT) |
| `qwen4-basalt-cyber-sergiogmn` | Basalt | Calibrated GPTQ NVFP4 + Multilingual Fix v3.2 + Cyber-Frost DFlash-2 & MTP (34.4 GB, `johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt`) | **Cybersecurity · Vulnerability Research, Red-Teaming & CTI** on 32 GB Blackwell (1M ctx, Apache-2.0) |
| `qwen4-basalt-cyber-rumiii` | Basalt | Rumiii BF16 attention splice + Calibrated GPTQ NVFP4 experts + DFlash-2 & MTP (34.4 GB, `Rumiii/Qwen4-35B-A3B-CyberDefence`) | **Cybersecurity · Defensive Blue Team, SOC, MITRE ATT&CK, NIST & IR/DFIR** on 32 GB Blackwell (1M ctx, Apache-2.0) |
| `qwen4-basalt-ista-cyber-rezraf` | Basalt | ISTA GSQ-RCO IQ3_XXS (3.25 bpw, AtomicChat 1.8 RCO experts) + rezraf Q8_0 dense + Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · rezraf Cyber v3 in 14 GB GPU** on 16–32 GB Blackwell (1M ctx, native Basalt IQ kernels) |
| `qwen4-basalt-ista-cyber-sergiogmn` | Basalt | Official ISTA GSQ-RCO IQ3_XXS (3.25 bpw, `sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`) + shared Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · Official sergiogmn ISTA IQ3_XXS** on 16–32 GB Blackwell (>2× llama.cpp CUDA, 14 GB GPU, 1M ctx) |
| `qwen4-basalt-ista-cyber-rumiii` | Basalt | ISTA GSQ-RCO IQ3_XXS (3.25 bpw) + Rumiii Q8_0 BF16 attention splice + Q8_0 PLE + Dec-7 MTP & DFlash-2 | **Cybersecurity · Rumiii CyberDefence in 14 GB GPU** on 16–32 GB Blackwell (1M ctx, bit-identical ISTA experts) |
| `qwen4-strata-compact` | Strata 0.2.37 (engine 0.1.89) | Compact pack (11.5 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **12–16 GB AMD Radeon (RX 6800 XT / 9070 / 9070 XT)** — main `strata` engine, also with several slots and with Loop T=2 (RDNA4 `--ple-io mmap` in RAM page cache when RAM permits + 1280 MiB Windows / 1024 MiB Linux reserve) |
| `qwen4-strata-balanced` | Strata 0.2.37 (engine 0.1.89) | Balanced pack (22.6 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **24 GB GPUs (RX 7900 XTX / RTX 4090) & 16 GB hybrid (>= 32–48 GB RAM)** — 96.8% BF16 top-1 match |
| `qwen4-strata-ultra` | Strata 0.2.37 (engine 0.1.89) | Ultra pack (28.1 GB) + PLE Q8_0 (0 VRAM) + MTP (opt-in DFlash-2) | **32 GB AMD (R9700) & non-Blackwell CUDA** — 97.6% BF16 top-1 match (KL 0.013) |
| `qwen4-strata-iq2s` | Strata 0.2.37 (engine 0.1.89) | ISTA GSQ-RCO IQ2_S GGUF (13.4 GB, 2.75 bpw, 95.3% BF16 recovery) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16 GB AMD RX 9070 / 9070 XT Allrounder** — native HIP/CUDA main engine with `STRATA_SPEC_COST=1`; reuses `Qwen4-35B-A3B-ISTA-GSQ-RCO` shard 1 + PLE (one-time local pack prep, 0 GB extra download) |
| `qwen4-strata-iq3xxs` | Strata 0.2.37 (engine 0.1.89) | ISTA GSQ-RCO IQ3_XXS GGUF (15.5 GB, 3.25 bpw, near-BF16 avg) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16–32 GB AMD RX 9070 / 9070 XT Max Precision** — native HIP/CUDA main engine with dynamic expert cache; reuses `Qwen4-35B-A3B-ISTA-GSQ-RCO` shard 1 + PLE |
| `qwen4-strata-q3kxxs` | Strata 0.2.37 (engine 0.1.89) | ISTA GSQ-RCO Q3_K_XXS GGUF (14.5 GB, 3.0 bpw, KL 0.098) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16 GB AMD RX 9070 / 9070 XT (>= 48–64 GB RAM)** — K-quant experts enabling Strata's MMQ K-quant prefill on RDNA 4 |
| `qwen4-strata-q3k` | Strata 0.2.37 (engine 0.1.89) | ISTA GSQ-RCO Q3_K GGUF (16.6 GB, 3.5 bpw) + shared Q8_0 PLE + embedded MTP (opt-in DFlash-2) | **16–24 GB AMD RX 9070 / XT / RX 7900 XTX (>= 48–64 GB RAM)** — higher-precision 3.5-bit K-quant with MMQ K-quant prefill |
| `qwen4-ista-iq3xxs` | llama.cpp b13588 (CUDA / Vulkan / ROCm 10.0) | ISTA GSQ-RCO 3.25-bit (14.0 GB GPU) + Q8_0 PLE (RAM when host RAM fits, else lazy SSD) + `ngram-mod,draft-mtp` (16–32 GB CUDA) / `ngram-mod` (12 GB CUDA) / DFlash-2 (Vulkan) | **8–24 GB NVIDIA (RTX 5070 Ti / 4090 / 4070 Ti / 3080 Ti / 3060), AMD Radeon Vulkan/ROCm, & 100% VRAM-resident 1M on RTX 5090 (< 64 GB RAM) / R9700** — matches BF16 5-benchmark avg at 14 GB GPU |
| `qwen4-ista-iq2s` | llama.cpp b13588 (CUDA / Vulkan / ROCm 10.0) | ISTA GSQ-RCO 2.75-bit (11.9 GB GPU) + shared Q8_0 PLE + calibrated CUDA `ngram-mod` (12 GB) / DFlash-2 (Vulkan) | **8–12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070 / 4060) & tight 16 GB desktop-VRAM setups (RX 6800 XT)** — 95.3% BF16 recovery, ~60–72% GPU on 12 GB CUDA / 100% GPU resident on 16 GB |
| `qwen4-ista-cyber-sergiogmn` | llama.cpp b13588 (CUDA / Vulkan / ROCm 10.0) | Official `sergiogmn` ISTA GSQ-RCO 3.25-bit (14.0 GB GPU) + shared Q8_0 PLE + `ngram-mod,draft-mtp` | **Cybersecurity · Non-Blackwell CUDA & AMD Vulkan/ROCm** — runs sergiogmn Cyber ISTA IQ3_XXS with zero-copy shared Q8_0 PLE |
| `qwen4-nvfp4` | llama.cpp b13588-nvfp4kv | NVFP4 + PLE GGUF | llama.cpp 4-profile tuning (`coding`, `coding-ram`, `coding-agents`, `throughput`) |
| `qwen4-q4` | llama.cpp b13588-nvfp4kv | Q4_K_M + MTP | 1M context Qwen4 on 24–32 GB NVIDIA GPUs with dynamic `--n-cpu-moe` |
| `qwen4-q6` | llama.cpp b13588-nvfp4kv | Q6_K + Q8 MTP | High-precision 6-bit Qwen4 on 32 GB GPU + 64+ GB RAM |
| `qwen4-q8` | llama.cpp b13588-nvfp4kv | Q8_0 + Q8 MTP | Reference 8-bit Qwen4 on 32 GB GPU + 96+ GB RAM |

On single-GPU `qwen4-basalt`, Max Speed waits up to 30 seconds for enough free VRAM to fit all 10,240 experts before launch. If memory stays busy, Basalt starts with adaptive GPU/RAM placement. Check **Expert Cache (GPU)** after startup. If the count is low after another workload exits, restart the model when idle to resize the cache.

## 2. Mistral 5 Nano (14 curated models · Basalt 0.10.0 MXFP4 & llama.cpp b13525+ · 1M Context · Vision)

Mistral AI & NVIDIA Nemotron Coalition's 95.2B total / 6.7B active hybrid MoE architecture (`NemoChonk-Nano-95B-A7B-Preview`, 72 sublayers across 40 blocks: 32 DeltaProduct linear-attention + 8 sparse attention + 28 MoE layers of 512 experts top-10 + 4 dense MLPs, 1M context in 6.4 GiB FP8/INT8 KV, native Pixtral Vision & depth-3 MTP). Includes 4 hardware-adapted 1-click presets (**Speed**, **Official · 1M**, **Uncensored**, **Cybersecurity**).

| Model ID | Engine | Category | Quant | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `mistral5-nano-basalt` | Basalt 0.10.0+ (`mistral5`) | Official | Official `jesdga` bit-exact MXFP4 experts + MXFP8 dense + built-in MTP + Pixtral Vision (59.2 GB) | **12–32 GB Blackwell (>=64 GB RAM)** — ~283 conv / 447 struct tok/s & 11.6K pp16k on RTX 5090, 1M ctx in 6.4 GiB FP8/INT8 KV, dynamic Pixtral Vision (0 GiB idle), up to 6-GPU `--gpu-mode peer` |
| `mistral5-nano-basalt-uncensored` | Basalt 0.10.0+ (`mistral5`) | Uncensored | OpenUncensored directional ablation MXFP4 + MTP + Vision (59.2 GB, `samurai-hps`) | **12–32 GB Blackwell (>=64 GB RAM) · Uncensored** — instant 1-file Basalt pack removing default refusals at full Blackwell speed |
| `mistral5-nano-basalt-heretic` | Basalt 0.10.0+ (`mistral5`) | Uncensored | `synthetic0x` Heretic abliterated MXFP4 + MTP + Vision (59.2 GB, `L3Digital`, GPQA Diamond 90.4%) | **12–32 GB Blackwell (>=64 GB RAM) · Heretic Uncensored** — tested on Basalt 0.10.0 with 90.4% GPQA Diamond & built-in MTP |
| `mistral5-nano-basalt-derisked` | Basalt 0.10.0+ (`mistral5`) | Cybersecurity | Blackfrost Research DWM Cyber Derisked MXFP4 (68 weights edited, 1-click converted via Basalt 0.10.0) | **12–32 GB Blackwell (>=64 GB RAM) · Cybersecurity** — **Cyber-10 10/10 (0 refusals)**, **SecEval-150 94.67%**, **STEM-922 93.30% (+1.08 pp)** with byte-identical MXFP4 experts, MTP & Vision |
| `mistral5-nano-official-mxfp4` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Official | Official `ggml-org` native MXFP4 experts + Q8_0 trunk (53.4 GB) + L40 MTP + Q8_0 Pixtral Vision | **16–96 GB Non-Blackwell NVIDIA & AMD GPUs (>=64 GB RAM)** — zero expert re-quantization loss with dynamic 28-layer MoE CPU offload |
| `mistral5-nano-fast-gsq-iq3` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Standard | Xylolabs GSQ-RCO mixed-precision `IQ3_XXS` (40.6 GB, 3.41 bpw, 92.06% Top-1 / KL 0.054) | **24–32 GB Non-Blackwell GPUs (>=48 GB RAM)** — best GGUF speed-vs-accuracy balance |
| `mistral5-nano-gsq-iq2xs` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Standard | Xylolabs GSQ-RCO mixed-precision `IQ2_XS` (32.4 GB, 2.73 bpw, KL 0.118) | **16–32 GB GPUs (>=32–48 GB RAM)** — crisp precision-allocated 2.73-bit compression |
| `mistral5-nano-fast-iq2` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Standard | Unsloth Dynamic v3.1 `UD-IQ2_XXS` (26.8 GB) | **12–32 GB GPUs · Fastest GGUF** — fits **100% in VRAM on 32 GB GPUs** (0 CPU offload) and runs smoothly on 12–24 GB cards + 32 GB RAM |
| `mistral5-nano-concise-q2k` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Fine-Tune | `detectivevoke` Concise v2 (`Q2_K` experts + `Q8_0` trunk, 36.2 GB) | **Anti-Overthink Fast Replies** — trained to dramatically cut chain-of-thought verbosity while keeping answer accuracy |
| `mistral5-nano-uncensored-q3km` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `Q3_K_M` (47.6 GB) | **24–48 GB Non-Blackwell · #1 Uncensored GGUF** — high-precision 3-bit K-quant |
| `mistral5-nano-uncensored-iq2` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `IQ2_XXS` (28.9 GB) | **12–32 GB GPUs · Fast Uncensored GGUF** — near-100% VRAM on 32 GB, low 32 GB RAM requirement |
| `mistral5-nano-heretic-iq3` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Uncensored | `synthetic0x` Heretic imatrix `IQ3_XXS` (38.8 GB) | **24–32 GB Non-Blackwell (>=48 GB RAM) · Heretic imatrix** |
| `mistral5-nano-cyber-derisked-iq3` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Cybersecurity | Zapdev / Blackfrost Cyber Derisked `UD-IQ3_XXS` (40.0 GB, 68/68 DWM trunk pinned Q8_0) + L40 MTP + Vision | **24–32 GB Non-Blackwell · Cybersecurity** — **Cyber-10 0 refusals**, SecEval-150 94.67%, Pareto-verified DWM protection |
| `mistral5-nano-cyber-derisked-iq2` | llama.cpp b13525+ (CUDA / Vulkan / ROCm) | Cybersecurity | Zapdev / Blackfrost Cyber Derisked `UD-IQ2_XXS` (28.3 GB, 68/68 DWM trunk pinned Q8_0) + L40 MTP + Vision | **12–32 GB GPUs · Fast Cybersecurity GGUF** — **Cyber-10 0 refusals** verified, fits **100% in 32 GB VRAM** |

## 3. Muse Glimmer 1.5 (33 curated models · Basalt 0.10.0 NVFP4, Strata & llama.cpp · 1M Context · Vision + Video)

Meta Superintelligence Labs' 30B dense hybrid-attention architecture (52 layers: 39 SWA w=2048 + 13 global layers, 2 KV heads, 1M context, native vision + video, Meta DFlash-2 speculative drafter). Includes 4 hardware-adapted 1-click presets (**Speed**, **Official · 1M**, **Uncensored**, **Security / Red-Team**).

| Model ID | Engine | Category | Quant | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `amuse-glummer-30b-v1-basalt` | Basalt 0.10.0+ (`museglimmer`) | Fine-Tune | [TheDrummer Amuse Glummer 30B v1](https://huggingface.co/TheDrummer/Amuse-Glummer-30B-v1) calibrated ModelOpt NVFP4 + Meta DFlash-2 & Vision (19.3 GB direct `.basalt` pack, [`waldie/Amuse-Glummer-30B-v1-NVFP4-Basalt`](https://huggingface.co/waldie/Amuse-Glummer-30B-v1-NVFP4-Basalt)) | **16–32 GB Blackwell · Creative Writing Fine-Tune** — public release of the former `Betta 30B v1e` preview, direct single-file download with no local conversion, untouched Meta embeddings/vision/DFlash-2, and TheDrummer's `medium`-effort chat template (`betta` aliases redirect here) |
| `muse-glimmer-basalt` | Basalt 0.10.0+ (`museglimmer`) | Standard | Meta Official ModelOpt NVFP4 (17.4 GB) + DFlash-2 (1.87 GB), 1-click converted to `.basalt` | **16–32 GB Blackwell (RTX 5090 / 5080 / 5070 Ti)** — 100% VRAM 1M ctx on 32 GB (~292 conv / 999 struct tok/s, 10.3K pp16k), Meta hybrid NVFP4 KV (3.7 KiB/pos, ~3.9 GiB @ 1M, KLD 0.0538), near-lossless INT8 KV (6.9 KiB/pos, KLD 0.0493) or FP8 KV (6.5 KiB/pos), host-staged dynamic Vision + Video (`--vision dynamic`, 0 GiB VRAM idle); 16 GB offload via Basalt PR #3363 |
| `muse-glimmer-basalt-uncensored` | Basalt 0.10.0+ (`museglimmer`) | Uncensored | Bzzimmy Surgical Uncensored NVFP4 + shared DFlash-2 (zero-copy shard 5 + tokenizer reuse) | **16–32 GB Blackwell · Uncensored** — minimal refusal-direction edit preserving Meta 1.5 coding, reasoning & vision |
| `muse-glimmer-basalt-openuncensored` | Basalt 0.10.0+ (`museglimmer`) | Uncensored | melkorvp OpenUncensored NVFP4 + shared DFlash-2 | **16–32 GB Blackwell · Security / Red-Team & Uncensored** — removes false-positive security/red-team refusals while keeping full 1.5 Terminal-Bench & coding strength |
| `muse-glimmer-basalt-abliterated` | Basalt 0.10.0+ (`museglimmer`) | Uncensored | satellitedown Oblique-Abliterated NVFP4 + shared DFlash-2 (zero-copy shards 2–5 + tokenizer reuse; only 4.45 GB unique shard 1) | **16–32 GB Blackwell · Fast Uncensored Switch** — oblique projection abliteration with minimal extra download when Official NVFP4 is already present |
| `muse-glimmer-basalt-atomic` | Basalt 0.10.0+ (`museglimmer`) | Uncensored | [AtomicChat Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) on the official NVFP4 pack + DFlash-2 | **16–32 GB Blackwell · AtomicChat edit** — replaces only the 105 edited matrices, requantized from the pinned Q8_0 (29.6 GB). All other tensors stay bit-identical to Meta's pack. Allow 90 GB for a fresh setup or 50 GB with the base pack |
| `muse-glimmer-official-q4` | llama.cpp (CUDA / Vulkan / ROCm) | Official | Meta Official `INT4-Q4_K` (15.69 GB) + Meta DFlash-2 `INT4-Q4_K` + INT4 Vision/Video `mmproj` | **24–32 GB Non-Blackwell NVIDIA & AMD GPUs** — official Meta QAD 4-bit GGUF with full multimodal & DFlash-2 |
| `muse-glimmer-q6xl` | llama.cpp (CUDA / Vulkan / ROCm) | Standard | Unsloth `UD-Q6_K_XL` (26.25 GB) + Unsloth DFlash-2 Q8_0 + Q8_0 Vision/Video `mmproj` | **32 GB Max-Precision GGUF** — near-BF16 6-bit Dynamic XL GGUF for 32 GB cards |
| `muse-glimmer-fast-iq3` | llama.cpp (CUDA / Vulkan / ROCm) | Standard | Akahsizrr `KLDQ-v4-MCKP-IQ3_XXS` (11.19 GB) + ggml-org DFlash-2 Q4_0 | **16–32 GB Fast GGUF** — Hessian MCKP 3-bit for high tok/s and large context headroom on 16 GB+ GPUs |
| `muse-glimmer-fast-iq2` | llama.cpp (CUDA / Vulkan / ROCm) | Standard | Unsloth `UD-IQ2_XXS` (10.74 GB) + ggml-org DFlash-2 Q4_0 (auto-drops to `ngram-mod` if tight) | **12–16 GB Compact / Ultra-Fast GGUF** — fits 12 GB GPUs (RTX 3080 Ti / 4070 Ti / 5070) |
| `muse-glimmer-coder-q4` | llama.cpp (CUDA / Vulkan / ROCm) | Fine-Tune | Meta Official `INT4-Q4_K` + `verycoololiver` Fable-5.1 Coder Distill GGUF LoRA (210 MB) | **24–32 GB Coding Fine-Tune** — zero-copy base GGUF reuse with `--lora` (+4.2% HumanEval+) |
| `amuse-glummer-30b-v1-q6k` | llama.cpp (CUDA / Vulkan / ROCm) | Fine-Tune | `bartowski` imatrix `Q6_K` (23.41 GB, `TheDrummer/Amuse-Glummer-30B-v1`) + ggml-org DFlash-2 Q4_0 + INT4 Vision/Video `mmproj` | **32 GB Creative Writing Precision** — near-lossless 6-bit imatrix prose & storywriting fine-tune on non-Blackwell GPUs |
| `amuse-glummer-30b-v1-q4km` | llama.cpp (CUDA / Vulkan / ROCm) | Fine-Tune | `bartowski` imatrix `Q4_K_M` (17.31 GB, `TheDrummer/Amuse-Glummer-30B-v1`) + Meta DFlash-2 + INT4 Vision/Video `mmproj` | **24–32 GB Creative Writing Fine-Tune** — balanced 4-bit imatrix GGUF with zero-copy Meta DFlash-2 & vision reuse |
| `amuse-glummer-30b-v1-iq3` | llama.cpp (CUDA / Vulkan / ROCm) | Fine-Tune | `bartowski` imatrix `IQ3_XXS` (11.55 GB, `TheDrummer/Amuse-Glummer-30B-v1`) + ggml-org DFlash-2 Q4_0 + INT4 Vision/Video `mmproj` | **16 GB Creative Writing Fine-Tune** — fits 16 GB VRAM cleanly with long context and DFlash-2 Q4_0 |
| `amuse-glummer-30b-v1-iq2` | llama.cpp (CUDA / Vulkan / ROCm) | Fine-Tune | `bartowski` imatrix `IQ2_S` (10.04 GB, `TheDrummer/Amuse-Glummer-30B-v1`) + ggml-org DFlash-2 Q4_0 (auto-drops if tight) | **12 GB Creative Writing Fine-Tune** — compact 2-bit imatrix build for 12 GB GPUs (RTX 3080 Ti / 4070 / 5070) |
| `muse-glimmer-uncensored-q6k` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `Q6_K` (22.87 GB) + ggml-org DFlash-2 Q4_0 + Vision/Video `mmproj` | **32 GB Uncensored Precision** — 96.8% top-1 agreement with BF16 |
| `muse-glimmer-uncensored-q4` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `Q4_K_M` (16.94 GB) + Meta DFlash-2 + Vision/Video `mmproj` | **24–32 GB #1 Uncensored GGUF** |
| `muse-glimmer-uncensored-iq3` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `RCO-10650M-IQ3_S_RCO` (10.65 GB) + ggml-org DFlash-2 Q4_0 | **16 GB Uncensored GGUF** — 90.0% top-1, level with the former `IQ3_XXS` in a smaller file |
| `muse-glimmer-uncensored-iq2` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `RCO-9800M-IQ2_XXS_RL` (9.80 GB) + ggml-org DFlash-2 Q4_0 | **12 GB Uncensored GGUF** — 88.5% top-1, up to 128K context on 12 GB |
| `muse-glimmer-uncensored-gsq-iq2` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | AtomicChat Uncensored `GSQ-RCO-7950M-IQ2_XXS_S` (7.95 GB) + ggml-org DFlash-2 Q4_0 | **10–12 GB Uncensored GGUF** — 80.7% top-1, for cards the 9.8 GB file does not fit |
| `muse-glimmer-heretic-iq4` | llama.cpp (CUDA / Vulkan / ROCm) | Uncensored | `synthetic0x` Heretic imatrix `IQ4_NL` (16.04 GB) + Meta DFlash-2 + Vision/Video `mmproj` | **24–32 GB Heretic Uncensored GGUF** |
| `muse-glimmer-cyberdefend-q4` | llama.cpp (CUDA / Vulkan / ROCm) | Cybersecurity | `zapabobouj` CyberDefend Abliterated `Q4_K_M` (16.94 GB, **Muse Glimmer 1.0** · 34L pruned) | **24–32 GB Dedicated CyberDefend GGUF** — dedicated abliterated security/red-team fine-tune based on Muse Glimmer 1.0 (no dedicated Muse Glimmer 1.5 Cyber SFT exists on Hugging Face yet as of Dec 2026) |

### Strata Glimmer

AI Station pairs [Strata Control 0.1.96](https://github.com/Niko1221/Strata/releases/tag/v0.2.44) with
[the Glimmer 0.1.94 engine](https://github.com/Niko1221/Strata/releases/tag/v0.2.42) for CUDA and HIP.
It reads the original GGUF on one GPU and exports its tokenizer into station storage.
Existing matching files in the model and scan directories are reused. The Basalt NVFP4 pack is separate.
The default context is 131,072 tokens per slot. The engine can move KV cache and dense layers to RAM.
Vision uses a Q8_0 projector on the CPU when VRAM is tight. The optional DFlash-2 drafter uses Q4_K.
Use `--glimmer-kv` for the KV format and `--strata-drafting` for the drafter.

| Model ID | GGUF | Size | Suggested VRAM |
|---|---|---:|---:|
| `muse-glimmer-strata-iq2xs` | ISTA GSQ-RCO IQ2_XS | 10.99 GB | 12 GB |
| `muse-glimmer-strata-iq2s` | ISTA GSQ-RCO IQ2_S | 11.81 GB | 12 GB |
| `muse-glimmer-strata-iq3xxs` (`muse-strata`) | ISTA GSQ-RCO IQ3_XXS | 12.63 GB | 12 GB |
| `muse-glimmer-strata-iq3s` | ISTA GSQ-RCO IQ3_S | 13.44 GB | 16 GB |
| `muse-glimmer-strata-atomic-iq2xxs` | AtomicChat GSQ-RCO IQ2_XXS_S | 7.95 GB | 10 GB |
| `muse-glimmer-strata-atomic-iq2` | AtomicChat RCO IQ2_XXS_RL | 9.80 GB | 12 GB |
| `muse-glimmer-strata-atomic-iq3` (`muse-strata-atomic`) | AtomicChat RCO IQ3_S_RCO | 10.65 GB | 12 GB |
| `muse-glimmer-strata-atomic-iq3xxs` | AtomicChat IQ3_XXS | 11.14 GB | 12 GB |
| `muse-glimmer-strata-atomic-iq3s` | AtomicChat IQ3_S | 12.52 GB | 16 GB |
| `muse-glimmer-strata-atomic-iq4xs` | AtomicChat IQ4_XS | 15.22 GB | 16 GB |
| `muse-glimmer-strata-atomic-q4km` | AtomicChat Q4_K_M | 16.94 GB | 24 GB |

**RTX 3080 Ti 12 GB on Windows, CUDA 13.** For [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)
we measured streaming decode from the first output delta through completion, including reasoning tokens.
One slot, automatic KV, temperature 0, low effort, no DFlash-2 or Vision. After warm-up we used three short
prompts with up to 192 output tokens. Context below means configured capacity. The longer input was a
separate 14,513-token request.

| GGUF | Context | Short prompt decode | Longer input decode | Time to first token on longer input |
|---|---:|---:|---:|---:|
| IQ2_XXS_RL | 128K | 53.6 tok/s median | — | — |
| IQ3_S_RCO | 128K | 52.7 tok/s median | 48.8 tok/s | 20.0 s |
| IQ3_XXS | 128K | 55.6 tok/s median | 47.7 tok/s | 20.9 s |
| IQ3_S | 128K | 5.0 tok/s, one run | — | — |
| IQ4_XS | 128K | 2.4 tok/s, one run | — | — |
| Q4_K_M | 32K | 2.9 tok/s, one 64-token run | — | — |

The 12 GB NVIDIA Uncensored preset selects IQ3_S_RCO. After the longer request it left 678 MiB free
compared with 362 MiB for IQ3_XXS. Forcing DFlash-2 on IQ3_S_RCO at 32K yielded only 6.2 tok/s in a short
test. IQ3_S reached 9.3 tok/s with `--cpu-ffn 0 --prefill-chunk 128` at 32K, still well below both smaller files.

> **Basalt 0.10.0 Prerequisite:** Native Basalt `museglimmer` support is introduced in upstream `jesdga95/basalt` PR #3307 (`release/muse-glimmer`, Basalt 0.10.0) + PR #3363 (16 GB Blackwell offload). Place a Basalt 0.10.0+ build in `engine/basalt-0.10.0` (or update via Settings once released upstream); all llama.cpp GGUF variants work immediately on CUDA, Vulkan, and ROCm.

## 4. GLM-5.3 Flash / Steam 320B (4 models · Basalt 0.10.0-loop2 `glm5next` · RTX 5090 + 96–256 GB RAM)

| Model ID | Engine | Quant | Best For |
| :--- | :--- | :--- | :--- |
| `glm-5.3-flash-nvfp4` | Basalt 0.9.0+ (`glm5next`) | NVIDIA ModelOpt NVFP4 routed experts (159.5 GiB in RAM + VRAM cache) + Q8_0/F32 dense layers. MTP drafter off by default: it pins 4.4 GiB more RAM and kept most starts on a 256 GB Windows host from loading. Opt in with drafter `mtp` | **RTX 5090 + 192–256 GB RAM** — Z.ai's original GLM-5.3-Flash. Ready-made 182.6 GB download from `jabbatheduck/GLM-5.3-Flash-NVFP4-Basalt`, top-1 agreement with BF16 91.49% (KLD 0.107, 20 chunks). Text only |
| `glm-steam-320b-nvfp4` | Basalt 0.10.0-loop2 (`glm5next`) | Calibrated NVFP4 routed experts (159.5 GiB in RAM + copies-only VRAM cache) + Q5_K/Q6_K dense (~6.6 GiB VRAM) + optional `blk.45` MTP drafter (`tools/convert_glm5next_nvfp4.py`) | **RTX 5090 + 192–256 GB RAM (Max Precision)** — TheDrummer GLM-Steam-320B-A18B-v2 (320B MoE / 18B active, KDA + Sparse MLA + mHC), KLD `0.107` (20c) / `0.124` (100c) vs BF16, zero-copy reuse from `TheDrummer/GLM-Steam-320B-A18B-v2-NVFP4.basalt` |
| `glm-steam-320b-exl3` | Basalt 0.10.0-loop2 (`glm5next`) | EXL3 3.14bpw routed experts (107.6 GiB in RAM — fits under Windows WDDM 50% pin cap on 256 GB RAM; AVX2 CPU path) + Q5_K/Q6_K dense (~6.6 GiB) + blk.45 MTP (`--spec 3`) | **RTX 5090 + 128–256 GB RAM (solo or peer on 0.9.0-loop2+)** — MikeRoz `3.14bpw-h6-sc-exl3` spliced onto the NVFP4 base pack (`TheDrummer/GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.basalt`); ~33% smaller experts for faster RAM-bound decode |
| `glm-steam-320b-exl3-hybrid` | Basalt 0.10.0-loop2 (`glm5next`) | EXL3 v8 per-expert hybrid (top 84/288 hottest experts/layer at 3–4 bpw, cold at 2.0 bpw; 81.9 GiB experts, 92.3 GiB total, avg 2.299 bpw; AVX2 CPU path) + Q5_K/Q6_K dense + blk.45 MTP (`--spec 3`) | **RTX 5090 + 96–256 GB RAM (Hybrid Speed / Dual-GPU Peer)** — locally spliced via `tools/convert/splice_glm5_exl3_v8.py` (`TheDrummer/GLM-Steam-320B-A18B-v2-EXL3-hybrid-3.14-2.0.basalt`); 25.7 GiB smaller than 3.14bpw with CUDA graphs, 512 MiB reserve & Ampere/Ada peer offload |

## 5. Qwen3.8 27B (6 models · 500+ tok/s · q27 0.13.1)

| Model ID | Category | Quant | Notes |
| :--- | :--- | :--- | :--- |
| `qwen38-gittensor` | Standard | NVFP4 + DSpine b16 | **32 GB Blackwell (< 32 GB RAM) Ideal Default** — 100% VRAM, 262K, 500+ tok/s |
| `qwen38-gdnfp4` | Standard | NVFP4 + FP8 Attn | Higher attention fidelity |
| `qwen38-whitehat` | Cybersecurity | NVFP4 | Quadux IT security / red-team fine-tune |
| `qwen38-huihui` | Uncensored | NVFP4 | Surgically abliterated middle layers (18–51) |
| `qwen38-fleetml` | Uncensored | NVFP4 | OrcaRouter direct uncensored build |
| `qwen38-aeon` | Uncensored | NVFP4 + FP8 Mixed | Highest-precision uncensored Qwen3.8 |

## 6. Gemma 4 (16 curated models · llama.cpp b13588 CUDA / Vulkan / ROCm)

- **Official 31B Dense:** `gemma4-31b-q4xl-32g` (**32 GB non-Blackwell Ideal Default**), `gemma4-31b-q5xl-32g`, `gemma4-31b-qat-24g` (Google QAT + QAT MTP)
- **Official 26B-A4B MoE:** `gemma4-26b-a4b-q6k-32g`, `gemma4-26b-a4b-q4xl-24g` (**24 GB Ideal Default**), `gemma4-26b-a4b-iq3-16g`
- **Official 12B & E4B:** `gemma4-12b-q8-16g`, `gemma4-12b-q4xl-12g` (**12 GB Ideal Default**), `gemma4-e4b-q8-12g` (**8–10 GB Ideal Default**)
- **Featured Fine-Tunes:** `artemis-v1.2-q5ks-32g`, `artemis-v1.2-q4km-24g`, `sprinkle-vanilla-q6k-32g`, `sprinkle-vanilla-iq4xs-24g`
- **Uncensored (Heretic):** `heretic-31b-q5km-32g`, `heretic-31b-q4km-24g`, `heretic-26b-a4b-q6k-32g`

## 7. Inkling 2 Mini (21 curated models · llama.cpp b13588 CUDA / Vulkan / ROCm)

- **32 GB / 24 GB Standard:** `nvfp4-dflash2-32g`, `q8xl-dflash2-32g`, `q4xl-dflash2-32g`, `q4xl-dspark-32g`, `iq4xs-dflash2-24g`, `iq4nl-dflash2-24g`
- **16 GB / 12 GB Standard:** `iq3-dflash2` (**16 GB Ideal Default** · **12 GB Max Precision via Prelude/Coda offload, 100% Loop Core GPU**), `iq3-dflash2-q8`, `iq3-dspark`, `q3xl-ngram`, `q2xl-dflash2-12g` (**12 GB Allrounder**), `iq2-128k-dflash2` (**12 GB Speed / 256K Long Context**)
- **Cybersecurity:** `cyber-iq4nl-32g`, `cyber-iq3-16g`, `cyber-q2xl-12g`
- **Uncensored / Unbound v3.1 (Prime anti-overthink):** `unbound-q4km-32g`, `uncensored-q4k-32g`, `unbound-q6k-32g`, `uncensored-iq3-16g`, `unbound-iq3m-16g`, `uncensored-iq2-12g`

## 8. Arbitrary Local GGUFs

Drop any `.gguf` into your models folder, add a folder to `scan_dirs`, or run `python run-station.py --model-file C:\path\to\model.gguf`. AI Station parses the GGUF v3 header directly in Python to compute exact VRAM/KV budgets and automatically pair compatible MTP/DFlash drafters and vision `mmproj` files.

### GGUF converter

In **Models**, select the installed source and open **GGUF converter**. The preview checks the GGUF and estimates downloads and additional disk usage. Leave at least 1 GB of headroom. The selected model continues running during conversion. After setup, the new entry has its own model ID, tuning settings and **Load Model** action.

Setup can hardlink checkpoint files on the same volume. The preview includes space for copies from other volumes. If a different-sized file already occupies a checkpoint destination, setup stops and leaves it intact. Move it aside before retrying. Strata writes newly prepared packs to AI Station's models folder or its data folder when the preferred location is read-only.

| Source | Basalt | Strata |
|---|---|---|
| Single-file Muse Glimmer 1.5 30B GGUF v3, including compatible fine-tunes | Requantize text weights to NVFP4, about 19.3 GB per pack | Run the same GGUF in place on CUDA or HIP |
| Curated Qwen4 ISTA IQ2_S and IQ3_XXS | Repack the native weights and shared Q8_0 PLE | Prepare a native trunk and expert pack |
| Curated Qwen4 ISTA Cyber sergiogmn | Repack with the matching Cyber profile | Unavailable |

Muse requires the original 52-layer layout, standard Q/K normalization and a complete set of text tensors. Mixed quantizations such as Q6_K with Q8_0 projections are supported. Standalone LoRA adapters, incomplete splits and other model architectures cannot be converted through this dialog.

For Basalt, AI Station checks the tokenizer against the official Muse pack, preserves the GGUF chat template when present and reuses the official scales, DFlash-2 and vision weights. If the base is missing, setup downloads its missing checkpoint files and builds the base once (another 19.3 GB in addition to the downloads). The converter uses Basalt's bundled Python tools. Requantization can lose accuracy and cannot restore detail lost to earlier quantization. Prefer a higher-precision source or a calibrated release of the same fine-tune when available. Running Muse NVFP4 requires a supported Blackwell GPU.

AI Station verifies the new Basalt pack before publishing it under `models/converted/<model-id>/`. The pack works without its source. Strata Glimmer stores a small profile there and still needs the original GGUF. After moving or replacing the GGUF, rescan and prepare a new profile.
