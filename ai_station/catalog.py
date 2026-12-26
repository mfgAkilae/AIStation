"""Unified model & artifact catalog across Qwen4, Mistral 5 Nano, Muse Glimmer 1.5, GLM-5, Qwen3.8, Gemma 4, Inkling 2 Mini, and local GGUFs."""

from __future__ import annotations

from pathlib import Path

from .engines import basalt as basalt_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines import strata as strata_engine
from .gguf_meta import KNOWN_GEOMETRIES, LocalLibrary, ModelGeometry

# ---- Family metadata ----
FAMILIES: dict[str, dict] = {
    "qwen4": {
        "id": "qwen4",
        "label": "Qwen4 35B A3B",
        "short": "Qwen4",
        "engine_label": "Basalt 0.10.0 / Strata 0.2.37 / llama.cpp b13588",
        "tagline": "1M context hybrid MoE (35B / 3B active) on Basalt, Strata (AMD/NVIDIA), or llama.cpp (ISTA GSQ-RCO & Q4–Q8).",
        "tone": "accent",
    },
    "mistral5": {
        "id": "mistral5",
        "label": "Mistral 5 Nano",
        "short": "Mistral 5",
        "engine_label": "Basalt 0.10.0 (Blackwell MXFP4 + MTP) / llama.cpp b13525+",
        "tagline": "Mistral + NVIDIA Nemotron Coalition 95B-A7B hybrid MoE (1M ctx, Pixtral vision, MTP): Official, Fast, Concise, Uncensored & Cybersecurity.",
        "tone": "accent",
    },
    "muse": {
        "id": "muse",
        "label": "Muse Glimmer 1.5",
        "short": "Muse 1.5",
        "engine_label": "Basalt 0.10.0 (Blackwell NVFP4 + DFlash-2) / Strata Glimmer / llama.cpp",
        "tagline": "Meta's 30B dense multimodal coder & agent (1M ctx, vision + video, DFlash-2): Official, Fast, Uncensored, Coder & Security.",
        "tone": "accent",
    },
    "glm5": {
        "id": "glm5",
        "label": "GLM-5.3 Flash / Steam 320B",
        "short": "GLM-5",
        "engine_label": "Basalt 0.10.0 (Blackwell NVFP4 + RAM Expert Tier)",
        "tagline": "320B MoE (18B active, KDA + Sparse MLA + mHC) running on RTX 5090 + 192+ GB RAM via native Basalt.",
        "tone": "good",
    },
    "qwen38": {
        "id": "qwen38",
        "label": "Qwen3.8 27B",
        "short": "Qwen3.8",
        "engine_label": f"q27 {q27_engine.Q27_VERSION}",
        "tagline": "500+ tok/s native Blackwell NVFP4 + DSpine / DFlash2, host-streamed vision, up to 8 slots.",
        "tone": "good",
    },
    "gemma4": {
        "id": "gemma4",
        "label": "Gemma 4",
        "short": "Gemma 4",
        "engine_label": "llama.cpp b13588 (CUDA / Vulkan / ROCm)",
        "tagline": "Chat & prose specialist (31B, 26B-A4B, 12B, E4B — official, Artemis v1.2, Sprinkle Vanilla & Heretic + MTP).",
        "tone": "sub",
    },
    "inkling": {
        "id": "inkling",
        "label": "Inkling 2 Mini",
        "short": "Inkling 2",
        "engine_label": "llama.cpp b13588 (CUDA / Vulkan / ROCm)",
        "tagline": "26.4B Looped MoE (5.4B eff.) with DFlash2 / DSpark up to 1M ctx — Standard, Cyber & Unbound.",
        "tone": "warn",
    },
    "local": {
        "id": "local",
        "label": "Local GGUFs",
        "short": "Local",
        "engine_label": "llama.cpp b13588 (CUDA / Vulkan / ROCm)",
        "tagline": "Any GGUF file on disk with automatic header inspection, drafter & vision pairing.",
        "tone": "accent",
    },
}
FAMILY_ORDER: tuple[str, ...] = ("qwen4", "mistral5", "muse", "glm5", "qwen38", "inkling", "gemma4", "local")

CATEGORY_LABELS: dict[str, str] = {
    "standard": "Standard",
    "official": "Official",
    "finetune": "Fine-tune",
    "cybersecurity": "Cybersecurity",
    "uncensored": "Uncensored",
    "local": "Local GGUF",
}

# ---- Verified Hugging Face repositories & pinned revisions ----
# Gemma 4
UNSLOTH_31B_REPO = "unsloth/gemma-4-31B-it-GGUF"
UNSLOTH_31B_REV = "c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
GOOGLE_31B_QAT_REPO = "google/gemma-4-31B-it-qat-q4_0-gguf"
GOOGLE_31B_QAT_REV = "59dde24573e7e61570dba08b18a2e1fe246955ed"
UNSLOTH_31B_QAT_REPO = "unsloth/gemma-4-31B-it-qat-GGUF"
UNSLOTH_31B_QAT_REV = "43cc1aeb31adf47ec06a854507ce552cd9862e6f"
UNSLOTH_26B_QAT_REPO = "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
UNSLOTH_26B_QAT_REV = "7b92b5b28818151e8669af2e45e88d6086f490dd"
UNSLOTH_12B_QAT_REPO = "unsloth/gemma-4-12B-it-qat-GGUF"
UNSLOTH_12B_QAT_REV = "980b060c40a8539ac159e0501a3e0f66a6365af3"
UNSLOTH_E4B_QAT_REPO = "unsloth/gemma-4-E4B-it-qat-GGUF"
UNSLOTH_E4B_QAT_REV = "8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265"
GGML_31B_REPO = "ggml-org/gemma-4-31B-it-GGUF"
GGML_31B_REV = "f39d380138390ea246513ff0f087352f3cfc3a1b"
UNSLOTH_26B_REPO = "unsloth/gemma-4-26B-A4B-it-GGUF"
UNSLOTH_26B_REV = "c099eb48e663fd284577b04978a94ffccb261841"
UNSLOTH_12B_REPO = "unsloth/gemma-4-12B-it-GGUF"
UNSLOTH_12B_REV = "fc034cfff751157913579611efad8462ac1be606"
UNSLOTH_E4B_REPO = "unsloth/gemma-4-E4B-it-GGUF"
UNSLOTH_E4B_REV = "bfc15c382204943c3a8fff0c750b94ae2364d7a3"
ARTEMIS_REPO = "bartowski/TheDrummer_Artemis-31B-v1.2-GGUF"
ARTEMIS_REV = "72c9a54c1b6080093616d4d510a46b20c76b8a24"
ARTEMIS_MTP_REPO = "TheDrummer/Artemis-31B-v1.2-MTP"
ARTEMIS_MTP_REV = "66a75947cce6848045d7b15597057185cd649f2e"
SPRINKLE_REPO = "mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF"
SPRINKLE_REV = "2aaf9a9d475ddd5e541235b8b4bdcd527f50c7ee"
HERETIC_31B_REPO = "llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF"
HERETIC_31B_REV = "c9533c240de74bac2004700c2cade04a858549d8"
HERETIC_26B_REPO = "llmfan46/gemma-4-26B-A4B-it-uncensored-heretic-GGUF"
HERETIC_26B_REV = "6deba0b524e5629767f04d15faa2f4fcfa05b8b9"

# Inkling 2 Mini
INK_GGML_REPO = "ggml-org/Inkling-2-Mini-GGUF"
INK_GGML_REV = "0bdc580634ceac4c4d921f452777bf44228de9af"
INK_UNSLOTH_REPO = "unsloth/Inkling-2-Mini-GGUF"
INK_UNSLOTH_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
INK_DFLASH2_REPO = "maternion/Inkling-2-Mini-DFlash2-GGUF"
INK_DFLASH2_REV = "99bde2f1a9da85b636037de946040c4c98623f08"
INK_CYBER_REPO = "sergiogmn/Inkling-2-Mini-Cyber-GGUF"
INK_CYBER_REV = "927509d8d084d9fd5db8fea347e66c67635c8ce5"
INK_CYBER_SAIKO_REPO = "Saiko016/Inkling-2-Mini-Cyber-GGUF"
INK_CYBER_SAIKO_REV = "58d09292184760210236ac121fa324e0f698f1b7"
INK_UNBOUND_REPO = "nokeepai/Inkling-2-Mini-Unbound-GGUF"
INK_UNBOUND_REV = "6b0dba38f61bee699689542ec2a9a82750f04341"
INK_UNCENSORED_REPO = "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
INK_UNCENSORED_REV = "08c8d66f208fc48bb0d801cd5374e38fc691cfd3"

# Muse Glimmer 1.5 30B (GGUF + DFlash-2 + Vision + LoRA + CyberDefend 1.0)
MUSE_META_GGUF_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
MUSE_META_GGUF_REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
MUSE_UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
MUSE_UNSLOTH_REV = "2f2d818a542e31d00203291df69713c8fbbf11bf"
MUSE_GGML_REPO = "ggml-org/Muse-Glimmer-1.5-30B-GGUF"
MUSE_GGML_REV = "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa"
MUSE_KLDQ_REPO = "Akahsizrr/Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF"
MUSE_KLDQ_REV = "ceddba8cf73e74c76dae1dfb22422260ef6536ac"
MUSE_ATOMIC_UNC_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
MUSE_ATOMIC_UNC_REV = "e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2"
MUSE_HERETIC_REPO = "synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF"
MUSE_HERETIC_REV = "80365b3aefedb605a56026973f8fdb8c0263517e"
MUSE_FABLE_LORA_REPO = "verycoololiver/Muse-Glimmer-1.5-30B-Fable-5.1-Coder-Distill-LoRA-GGUF"
MUSE_FABLE_LORA_REV = "fbd537c5d818ee1c4ebd9750cee488c497e315c6"
MUSE_AMUSE_GGUF_REPO = "bartowski/TheDrummer_Amuse-Glummer-30B-v1-GGUF"
MUSE_AMUSE_GGUF_REV = "c20906cdf15b622f80157344c99a38199dd31364"
MUSE_CYBERDEFEND_REPO = "zapabobouj/Muse-Glimmer-30B-Abliterated-CyberDefend-GGUF"
MUSE_CYBERDEFEND_REV = "7fc3dfea8fb3879b90e630dd6ef8d82f6d7cd1c7"

# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, GGUF + MTP + Pixtral Vision + Concise + Uncensored + Cyber Derisked)
MISTRAL5_GGML_REPO = "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
MISTRAL5_GGML_REV = "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b"
MISTRAL5_UNSLOTH_REPO = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
MISTRAL5_UNSLOTH_REV = "230bd63684ec5070de38c6feecec8ce2767de429"
MISTRAL5_XYLOLABS_REPO = "Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
MISTRAL5_XYLOLABS_REV = "86213ed91d5ffa6d5f0968286fbf70b683d6a879"
MISTRAL5_CONCISE_REPO = "detectivevoke/Mistral-5-Nano-Concise-GGUF"
MISTRAL5_CONCISE_REV = "818bfdbd400589072e14399a4ad783f265e6fe3f"
MISTRAL5_ATOMIC_UNC_REPO = "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF"
MISTRAL5_ATOMIC_UNC_REV = "2d97c7fa3125be8cd9be881d815518bfcdbe8d71"
MISTRAL5_HERETIC_REPO = "synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF"
MISTRAL5_HERETIC_REV = "94088afb2daffec819dabacb361a96c1e4bbcb08"
MISTRAL5_DERISKED_REPO = "Zapdev-Labs/NemoChonk-Nano-95B-A7B-Preview-Derisked-GGUF"
MISTRAL5_DERISKED_REV = "4fa3b1f6a47b6fc28325769fc6d5a8e34cf8f221"

# ---- Byte-exact GGUF Artifact Catalog (Gemma 4 + Inkling 2 Mini) ----
GEMMA_ARTIFACTS: dict[str, dict] = {
    "target_31b_q4_k_xl": {
        "repo": UNSLOTH_31B_REPO, "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-UD-Q4_K_XL.gguf", "local": "gemma-4-31B-it-UD-Q4_K_XL.gguf",
        "bytes": 18_822_970_304,
        "sha256": "9e92cb6236044c6a9870af406029c74a76e0571c157a6f95df724dcc8c7a1575",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_31b_q5_k_xl": {
        "repo": UNSLOTH_31B_REPO, "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-UD-Q5_K_XL.gguf", "local": "gemma-4-31B-it-UD-Q5_K_XL.gguf",
        "bytes": 21_890_429_888,
        "sha256": "abd37a1692ed4a6e7387a886cce871a8d4205359ce098de43f144146cf6455a3",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_31b_q6_k": {
        "repo": UNSLOTH_31B_REPO, "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-Q6_K.gguf", "local": "gemma-4-31B-it-Q6_K.gguf",
        "bytes": 25_201_486_784,
        "sha256": "4660692bca96f1d9d19c550641088789c8c0c25bb07965a1e2798e3cb16885fb",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_31b_qat_q4_0": {
        "repo": GOOGLE_31B_QAT_REPO, "rev": GOOGLE_31B_QAT_REV,
        "remote": "gemma-4-31B_q4_0-it.gguf", "local": "gemma-4-31B_q4_0-it.gguf",
        "bytes": 17_651_001_568,
        "sha256": "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_26b_q6_k_xl": {
        "repo": UNSLOTH_26B_REPO, "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf", "local": "gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf",
        "bytes": 23_295_391_456,
        "sha256": "b01ee10a1423c17f9c4384f1fc569726b8782c5403557ff138ceb9468ca49d6b",
        "role": "target", "geom": "26b-a4b", "family": "gemma4",
    },
    "target_26b_q4_k_xl": {
        "repo": UNSLOTH_26B_REPO, "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "local": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "bytes": 17_010_980_576,
        "sha256": "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c",
        "role": "target", "geom": "26b-a4b", "family": "gemma4",
    },
    "target_26b_iq3_xxs": {
        "repo": UNSLOTH_26B_REPO, "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf", "local": "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
        "bytes": 11_416_548_832,
        "sha256": "3b7aec683e176e1d957d007e0fb590611d82aec4db358d99b7f9714b6bc7bfc2",
        "role": "target", "geom": "26b-a4b", "family": "gemma4",
    },
    "target_12b_q8_0": {
        "repo": UNSLOTH_12B_REPO, "rev": UNSLOTH_12B_REV,
        "remote": "gemma-4-12b-it-Q8_0.gguf", "local": "gemma-4-12b-it-Q8_0.gguf",
        "bytes": 12_669_647_680,
        "sha256": "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72",
        "role": "target", "geom": "12b", "family": "gemma4",
    },
    "target_12b_q4_k_xl": {
        "repo": UNSLOTH_12B_REPO, "rev": UNSLOTH_12B_REV,
        "remote": "gemma-4-12b-it-UD-Q4_K_XL.gguf", "local": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        "bytes": 7_366_423_360,
        "sha256": "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e",
        "role": "target", "geom": "12b", "family": "gemma4",
    },
    "target_e4b_q8_0": {
        "repo": UNSLOTH_E4B_REPO, "rev": UNSLOTH_E4B_REV,
        "remote": "gemma-4-E4B-it-Q8_0.gguf", "local": "gemma-4-E4B-it-Q8_0.gguf",
        "bytes": 8_192_953_472,
        "sha256": "f8854aa4480df62585a279e7ca0a881554fc18a41c59c4f62642d16a2ae47012",
        "role": "target", "geom": "e4b", "family": "gemma4",
    },
    "target_artemis_v12_q5_k_s": {
        "repo": ARTEMIS_REPO, "rev": ARTEMIS_REV,
        "remote": "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf", "local": "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf",
        "bytes": 21_988_401_600,
        "sha256": "48abd2b301b8d6d7feac7d47ba8afeb0a859132bcea6f7a5734ef860dea59ce2",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_artemis_v12_q4_k_m": {
        "repo": ARTEMIS_REPO, "rev": ARTEMIS_REV,
        "remote": "TheDrummer_Artemis-31B-v1.2-Q4_K_M.gguf", "local": "TheDrummer_Artemis-31B-v1.2-Q4_K_M.gguf",
        "bytes": 19_517_721_024,
        "sha256": "fb47af4c9b7262e99378b9e1808bdcc15dd124790019b9bd36c0ce1774d36a1f",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_sprinkle_q6_k": {
        "repo": SPRINKLE_REPO, "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.Q6_K.gguf", "local": "Sprinkle-Vanilla-Gemma-4-31B.Q6_K.gguf",
        "bytes": 25_201_484_672,
        "sha256": "217cda0a664add6d23fc8677f8bbc5e9769cab51645ef9a1ab99b2137d962fd2",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_sprinkle_iq4_xs": {
        "repo": SPRINKLE_REPO, "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.IQ4_XS.gguf", "local": "Sprinkle-Vanilla-Gemma-4-31B.IQ4_XS.gguf",
        "bytes": 16_862_233_472,
        "sha256": "5e2249c8a8d3cfa16080a8b620c1280d753db991bd71a44fd38478974dbd1b5e",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_heretic_31b_q5_k_m": {
        "repo": HERETIC_31B_REPO, "rev": HERETIC_31B_REV,
        "remote": "gemma-4-31B-it-uncensored-heretic-Q5_K_M.gguf", "local": "gemma-4-31B-it-uncensored-heretic-Q5_K_M.gguf",
        "bytes": 21_845_570_688,
        "sha256": "c46aa8fe6a55e0d86fd50b1ec13d8412bcd8990468505f0c3e1b4c2c188430f8",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_heretic_31b_q4_k_m": {
        "repo": HERETIC_31B_REPO, "rev": HERETIC_31B_REV,
        "remote": "gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf", "local": "gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf",
        "bytes": 18_687_063_168,
        "sha256": "7c65a35e7c4e53cba6c5e02cc9eeb850eb4251f4d9ad120c2caa6de23c5a6395",
        "role": "target", "geom": "31b", "family": "gemma4",
    },
    "target_heretic_26b_q6_k": {
        "repo": HERETIC_26B_REPO, "rev": HERETIC_26B_REV,
        "remote": "gemma-4-26B-A4B-it-uncensored-heretic-Q6_K.gguf", "local": "gemma-4-26B-A4B-it-uncensored-heretic-Q6_K.gguf",
        "bytes": 22_638_398_464,
        "sha256": "7e1a5c13e6c9cfe6498bc989b25b7302209084f7637809eec17f1366a0f8e3a5",
        "role": "target", "geom": "26b-a4b", "family": "gemma4",
    },
    # Gemma 4 Drafters
    "mtp_artemis_v12_q8": {
        "repo": ARTEMIS_MTP_REPO, "rev": ARTEMIS_MTP_REV,
        "remote": "mtp-Artemis-31B-v1.2-Q8_0.gguf", "local": "mtp-Artemis-31B-v1.2-Q8_0.gguf",
        "bytes": 514_686_880,
        "sha256": "c4dfda5f28b1214fe8ab7d177ce7ce9097ad7df836e551f730cb8c06f03f335a",
        "role": "drafter", "width": 5376, "spec_type": "draft-mtp", "family": "gemma4",
    },
    "mtp_31b_q8": {
        "repo": UNSLOTH_31B_REPO, "rev": UNSLOTH_31B_REV,
        "remote": "MTP/mtp-gemma-4-31B-it-Q8_0.gguf", "local": "mtp-gemma-4-31B-it-Q8_0.gguf",
        "bytes": 514_687_104,
        "sha256": "5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de",
        "role": "drafter", "width": 5376, "spec_type": "draft-mtp", "family": "gemma4",
    },
    "dflash_31b_q8": {
        "repo": GGML_31B_REPO, "rev": GGML_31B_REV,
        "remote": "dflash-gemma-4-31B-it-Q8_0.gguf", "local": "dflash-gemma-4-31B-it-Q8_0.gguf",
        "bytes": 1_647_944_864,
        "sha256": "c0786f1df56ddcdfa3be1b5b9ef85fe2a84e4728f0fc764c82e84fd73f9dd777",
        "role": "drafter", "width": 5376, "spec_type": "draft-dflash", "family": "gemma4",
    },
    "mtp_26b_q8": {
        "repo": UNSLOTH_26B_REPO, "rev": UNSLOTH_26B_REV,
        "remote": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", "local": "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "bytes": 461_766_816,
        "sha256": "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",
        "role": "drafter", "width": 2816, "spec_type": "draft-mtp", "family": "gemma4",
    },
    "mtp_12b_q8": {
        "repo": UNSLOTH_12B_REPO, "rev": UNSLOTH_12B_REV,
        "remote": "MTP/mtp-gemma-4-12b-it-Q8_0.gguf", "local": "mtp-gemma-4-12b-it-Q8_0.gguf",
        "bytes": 465_109_248,
        "sha256": "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b",
        "role": "drafter", "width": 3840, "spec_type": "draft-mtp", "family": "gemma4",
    },
    "mtp_e4b_q8": {
        "repo": UNSLOTH_E4B_REPO, "rev": UNSLOTH_E4B_REV,
        "remote": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf", "local": "mtp-gemma-4-E4B-it-Q8_0.gguf",
        "bytes": 98_653_248,
        "sha256": "b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376",
        "role": "drafter", "width": 2560, "spec_type": "draft-mtp", "family": "gemma4",
    },
    "mtp_31b_qat_q8": {
        "repo": UNSLOTH_31B_QAT_REPO, "rev": UNSLOTH_31B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-31B-it-Q8_0.gguf", "local": "mtp-gemma-4-31B-it-qat-Q8_0.gguf",
        "bytes": 514_705_920,
        "sha256": "e6e88dea4fcf79a0a71cd7732e61632355126dbbda9b72a08d6301fa06fbaf22",
        "role": "drafter", "width": 5376, "spec_type": "draft-mtp", "qat": True, "family": "gemma4",
    },
    "mtp_26b_qat_q8": {
        "repo": UNSLOTH_26B_QAT_REPO, "rev": UNSLOTH_26B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", "local": "mtp-gemma-4-26B-A4B-it-qat-Q8_0.gguf",
        "bytes": 461_785_600,
        "sha256": "75f58e20c32281d1adc086c0569d53f147e8d81a7b8493cf4a73a028415f67af",
        "role": "drafter", "width": 2816, "spec_type": "draft-mtp", "qat": True, "family": "gemma4",
    },
    "mtp_12b_qat_q8": {
        "repo": UNSLOTH_12B_QAT_REPO, "rev": UNSLOTH_12B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf", "local": "mtp-gemma-4-12B-it-qat-Q8_0.gguf",
        "bytes": 465_127_936,
        "sha256": "f58dff98ecf17079c364b1205954ba85763a00ad076c5595040db0a828eaec1b",
        "role": "drafter", "width": 3840, "spec_type": "draft-mtp", "qat": True, "family": "gemma4",
    },
    "mtp_e4b_qat_q8": {
        "repo": UNSLOTH_E4B_QAT_REPO, "rev": UNSLOTH_E4B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf", "local": "mtp-gemma-4-E4B-it-qat-Q8_0.gguf",
        "bytes": 98_671_936,
        "sha256": "c566f6885963c83a0d868f9656287ed5d4f12a2b8f0c86a20524f89a96169ed2",
        "role": "drafter", "width": 2560, "spec_type": "draft-mtp", "qat": True, "family": "gemma4",
    },
    # Gemma 4 Vision Projectors
    "mmproj_artemis_v12_f16": {
        "repo": ARTEMIS_REPO, "rev": ARTEMIS_REV,
        "remote": "mmproj-TheDrummer_Artemis-31B-v1.2-f16.gguf", "local": "mmproj-TheDrummer_Artemis-31B-v1.2-f16.gguf",
        "bytes": 1_198_956_832,
        "sha256": "83e25a30c1d377fcb40cedd0c3dc0a3a6dba48ca3d09b2136ea2d86727b14792",
        "role": "mmproj", "family": "gemma4",
    },
    "mmproj_sprinkle_f16": {
        "repo": SPRINKLE_REPO, "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.mmproj-f16.gguf", "local": "Sprinkle-Vanilla-Gemma-4-31B.mmproj-f16.gguf",
        "bytes": 1_198_956_832,
        "sha256": "8c735df43d3eeae987054d3fd6f005a1c7b4f4302b655a72a9030844b9deafde",
        "role": "mmproj", "family": "gemma4",
    },
    "mmproj_31b_bf16": {
        "repo": UNSLOTH_31B_REPO, "rev": UNSLOTH_31B_REV,
        "remote": "mmproj-BF16.gguf", "local": "mmproj-gemma-4-31B-it-BF16.gguf",
        "bytes": 1_200_726_496,
        "sha256": "7a4601b12ec680f706a7e0c7e1f78f579b1db64d485a9e352ee87d4b9daa45e4",
        "role": "mmproj", "family": "gemma4",
    },
    "mmproj_26b_bf16": {
        "repo": UNSLOTH_26B_REPO, "rev": UNSLOTH_26B_REV,
        "remote": "mmproj-BF16.gguf", "local": "mmproj-gemma-4-26B-A4B-it-BF16.gguf",
        "bytes": 1_194_828_256,
        "sha256": "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d",
        "role": "mmproj", "family": "gemma4",
    },
    "mmproj_12b_bf16": {
        "repo": UNSLOTH_12B_REPO, "rev": UNSLOTH_12B_REV,
        "remote": "mmproj-BF16.gguf", "local": "mmproj-gemma-4-12b-it-BF16.gguf",
        "bytes": 175_115_840,
        "sha256": "2e269f906eb15169ee9ce880ea649bd6d42d4964c21f8ede10d0d0efc738bcbb",
        "role": "mmproj", "family": "gemma4",
    },
    "mmproj_e4b_bf16": {
        "repo": UNSLOTH_E4B_REPO, "rev": UNSLOTH_E4B_REV,
        "remote": "mmproj-BF16.gguf", "local": "mmproj-gemma-4-E4B-it-BF16.gguf",
        "bytes": 991_552_320,
        "sha256": "ee01cba03fd9c71ea2ea722225d24a84f72e7197714367e550ef705ef8851bc6",
        "role": "mmproj", "family": "gemma4",
    },
}

INKLING_ARTIFACTS: dict[str, dict] = {
    "ink_target_nvfp4": {
        "repo": INK_GGML_REPO, "rev": INK_GGML_REV,
        "remote": "Inkling-2-Mini-NVFP4.gguf", "local": "Inkling-2-Mini-NVFP4.gguf",
        "bytes": 17_627_963_488, "role": "target", "family": "inkling",
    },
    "ink_target_iq4_nl": {
        "repo": INK_GGML_REPO, "rev": INK_GGML_REV,
        "remote": "Inkling-2-Mini-IQ4_NL.gguf", "local": "Inkling-2-Mini-IQ4_NL.gguf",
        "bytes": 17_627_940_768, "role": "target", "family": "inkling",
    },
    "ink_target_q8_k_xl": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file", "local": "Inkling-2-Mini-UD-Q8_K_XL.gguf",
        "bytes": 22_867_452_896, "role": "target", "family": "inkling",
    },
    "ink_target_q4_k_xl": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file", "local": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "bytes": 17_629_760_736, "role": "target", "family": "inkling",
    },
    "ink_target_iq4_xs": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file", "local": "Inkling-2-Mini-UD-IQ4_XS.gguf",
        "bytes": 15_733_756_512, "role": "target", "family": "inkling",
    },
    "ink_target_q3_k_xl": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file", "local": "Inkling-2-Mini-UD-Q3_K_XL.gguf",
        "bytes": 13_631_779_296, "role": "target", "family": "inkling",
    },
    "ink_target_iq3_xxs": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file", "local": "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "bytes": 11_663_310_784, "role": "target", "family": "inkling",
    },
    "ink_target_q2_k_xl": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file", "local": "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "bytes": 9_138_716_608, "role": "target", "family": "inkling",
    },
    "ink_target_iq2_xxs": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file", "local": "Inkling-2-Mini-UD-IQ2_XXS.gguf",
        "bytes": 8_486_237_632, "role": "target", "family": "inkling",
    },
    "ink_target_cyber_iq4_nl": {
        "repo": INK_CYBER_REPO, "rev": INK_CYBER_REV,
        "remote": "Inkling-2-Mini-Cyber-IQ4_NL.gguf", "local": "Inkling-2-Mini-Cyber-IQ4_NL.gguf",
        "bytes": 17_627_940_768, "role": "target", "family": "inkling",
    },
    "ink_target_cyber_iq3_xxs": {
        "repo": INK_CYBER_SAIKO_REPO, "rev": INK_CYBER_SAIKO_REV,
        "remote": "inkling-cyber-UD-IQ3_XXS.gguf", "local": "inkling-cyber-UD-IQ3_XXS.gguf",
        "bytes": 11_608_157_728, "role": "target", "family": "inkling",
    },
    "ink_target_cyber_q2_k_xl": {
        "repo": INK_CYBER_SAIKO_REPO, "rev": INK_CYBER_SAIKO_REV,
        "remote": "inkling-cyber-UD-Q2_K_XL.gguf", "local": "inkling-cyber-UD-Q2_K_XL.gguf",
        "bytes": 9_068_744_224, "role": "target", "family": "inkling",
    },
    "ink_target_unbound_q4_k_m": {
        "repo": INK_UNBOUND_REPO, "rev": INK_UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf", "local": "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
        "bytes": 17_782_517_280, "role": "target", "family": "inkling",
    },
    "ink_target_unbound_q6_k": {
        "repo": INK_UNBOUND_REPO, "rev": INK_UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf", "local": "Inkling-2-Mini-Unbound-v3.1-Q6_K.gguf",
        "bytes": 23_640_831_648, "role": "target", "family": "inkling",
    },
    "ink_target_unbound_iq3_m": {
        "repo": INK_UNBOUND_REPO, "rev": INK_UNBOUND_REV,
        "remote": "Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf", "local": "Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf",
        "bytes": 13_258_938_528, "role": "target", "family": "inkling",
    },
    "ink_target_uncensored_q4_k": {
        "repo": INK_UNCENSORED_REPO, "rev": INK_UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf", "local": "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
        "bytes": 16_525_559_776, "role": "target", "family": "inkling",
    },
    "ink_target_uncensored_iq3_xxs": {
        "repo": INK_UNCENSORED_REPO, "rev": INK_UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf", "local": "Inkling-2-Mini-Uncensored-AD-IQ3_XXS.gguf",
        "bytes": 12_659_263_456, "role": "target", "family": "inkling",
    },
    "ink_target_uncensored_iq2_m": {
        "repo": INK_UNCENSORED_REPO, "rev": INK_UNCENSORED_REV,
        "remote": "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf", "local": "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
        "bytes": 8_665_091_680, "role": "target", "family": "inkling",
    },
    # Inkling Drafters & Vision
    "ink_dflash2_bf16": {
        "repo": INK_DFLASH2_REPO, "rev": INK_DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-BF16.gguf", "local": "Inkling-2-Mini-DFlash2-Draft-BF16.gguf",
        "bytes": 1_001_164_896, "role": "drafter", "spec_type": "draft-dflash2", "family": "inkling",
    },
    "ink_dflash2_q8": {
        "repo": INK_DFLASH2_REPO, "rev": INK_DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf", "local": "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf",
        "bytes": 537_695_136, "role": "drafter", "spec_type": "draft-dflash2", "family": "inkling",
    },
    "ink_dflash2_q4": {
        "repo": INK_DFLASH2_REPO, "rev": INK_DFLASH2_REV,
        "remote": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf", "local": "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
        "bytes": 299_939_232, "role": "drafter", "spec_type": "draft-dflash2", "family": "inkling",
    },
    "ink_dspark_q8": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file", "local": "dspark-Inkling-2-Mini-Q8_0.gguf",
        "bytes": 503_889_952, "role": "drafter", "spec_type": "draft-dspark", "family": "inkling",
    },
    "ink_mmproj_f16": {
        "repo": INK_UNSLOTH_REPO, "rev": INK_UNSLOTH_REV,
        "remote": "mmproj-F16.gguf", "local": "mmproj-F16.gguf",
        "bytes": 639_348_160, "role": "mmproj", "family": "inkling",
    },
}

MUSE_ARTIFACTS: dict[str, dict] = {
    "muse_target_official_q4": {
        "repo": MUSE_META_GGUF_REPO, "rev": MUSE_META_GGUF_REV,
        "remote": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "local": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "bytes": 15_686_273_440,
        "sha256": "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_q6_k_xl": {
        "repo": MUSE_UNSLOTH_REPO, "rev": MUSE_UNSLOTH_REV,
        "remote": "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf", "local": "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf",
        "bytes": 26_245_435_936,
        "sha256": "0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_kldq_iq3": {
        "repo": MUSE_KLDQ_REPO, "rev": MUSE_KLDQ_REV,
        "remote": "Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf", "local": "Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf",
        "bytes": 11_186_016_352,
        "sha256": "ad11b36f21d71c143a9e9c0218fb5a2995e86bd280401b77c9d21c34a30af2e7",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_iq2_xxs": {
        "repo": MUSE_UNSLOTH_REPO, "rev": MUSE_UNSLOTH_REV,
        "remote": "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", "local": "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
        "bytes": 10_740_580_128,
        "sha256": "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_unc_q6k": {
        "repo": MUSE_ATOMIC_UNC_REPO, "rev": MUSE_ATOMIC_UNC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf", "local": "Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf",
        "bytes": 22_867_239_904,
        "sha256": "090ef24490baf0a13ce916e9e9f0144fe0bd451981b9f0e3cb3a27e76b498ef4",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_unc_q4km": {
        "repo": MUSE_ATOMIC_UNC_REPO, "rev": MUSE_ATOMIC_UNC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "local": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
        "bytes": 16_935_316_192,
        "sha256": "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_unc_iq3": {
        "repo": MUSE_ATOMIC_UNC_REPO, "rev": MUSE_ATOMIC_UNC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf", "local": "Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf",
        "bytes": 10_649_952_448,
        "sha256": "4f6695bf45e374ca2115ba8c8c2989314474f6d72f16bd2af273a53f2ddf69f8",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_unc_rco_iq2": {
        "repo": MUSE_ATOMIC_UNC_REPO, "rev": MUSE_ATOMIC_UNC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Uncensored-RCO-9800M-IQ2_XXS_RL.gguf", "local": "Muse-Glimmer-1.5-30B-Uncensored-RCO-9800M-IQ2_XXS_RL.gguf",
        "bytes": 9_799_984_576,
        "sha256": "3a54d089720938448777a44ae8a9dd546b64bc7d2b90558e26facf34ca613b86",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_unc_gsq_iq2": {
        "repo": MUSE_ATOMIC_UNC_REPO, "rev": MUSE_ATOMIC_UNC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-7950M-IQ2_XXS_S.gguf", "local": "Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-7950M-IQ2_XXS_S.gguf",
        "bytes": 7_949_829_568,
        "sha256": "0caea143a0a77ed5ddce4221e2de6d09802fe788ec6647052108eae297cc15e6",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_heretic_iq4": {
        "repo": MUSE_HERETIC_REPO, "rev": MUSE_HERETIC_REV,
        "remote": "Muse-Glimmer-1.5-30B-Heretic-IQ4_NL.gguf", "local": "Muse-Glimmer-1.5-30B-Heretic-IQ4_NL.gguf",
        "bytes": 16_044_078_016,
        "sha256": "c632aee9701ca2747c03d5adf8399a41cd58defa0de5429fa54085a132f7e1d4",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_amuse_q6k": {
        "repo": MUSE_AMUSE_GGUF_REPO, "rev": MUSE_AMUSE_GGUF_REV,
        "remote": "TheDrummer_Amuse-Glummer-30B-v1-Q6_K.gguf", "local": "TheDrummer_Amuse-Glummer-30B-v1-Q6_K.gguf",
        "bytes": 23_414_443_104,
        "sha256": "965b1248f77878acb3635f573fd63d1f5e3f7f2a913d5d7cd0905dc6b86d37cd",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_amuse_q4km": {
        "repo": MUSE_AMUSE_GGUF_REPO, "rev": MUSE_AMUSE_GGUF_REV,
        "remote": "TheDrummer_Amuse-Glummer-30B-v1-Q4_K_M.gguf", "local": "TheDrummer_Amuse-Glummer-30B-v1-Q4_K_M.gguf",
        "bytes": 17_306_348_384,
        "sha256": "8e2a20643cd9e0c183fa8084b0f97650daeea2a335069fbbe80ea507bfb46f37",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_amuse_iq3": {
        "repo": MUSE_AMUSE_GGUF_REPO, "rev": MUSE_AMUSE_GGUF_REV,
        "remote": "TheDrummer_Amuse-Glummer-30B-v1-IQ3_XXS.gguf", "local": "TheDrummer_Amuse-Glummer-30B-v1-IQ3_XXS.gguf",
        "bytes": 11_546_665_312,
        "sha256": "b474226a64a7fab752e81f53b544dee279645e384e59ed52e435f96ed309e79b",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_amuse_iq2": {
        "repo": MUSE_AMUSE_GGUF_REPO, "rev": MUSE_AMUSE_GGUF_REV,
        "remote": "TheDrummer_Amuse-Glummer-30B-v1-IQ2_S.gguf", "local": "TheDrummer_Amuse-Glummer-30B-v1-IQ2_S.gguf",
        "bytes": 10_040_039_776,
        "sha256": "c0135fb9fe60df454ded2c338ed1c9395dbab6c8bf83b33c74a9b2cac031acb3",
        "role": "target", "geom": "muse-glimmer-1.5", "family": "muse",
    },
    "muse_target_cyberdefend_q4": {
        "repo": MUSE_CYBERDEFEND_REPO, "rev": MUSE_CYBERDEFEND_REV,
        "remote": "Muse-Glimmer-30B-Abliterated-Q4_K_M.gguf", "local": "Muse-Glimmer-30B-Abliterated-CyberDefend-Q4_K_M.gguf",
        "bytes": 16_935_292_352,
        "sha256": "b2fa06cde2db5660bd4520c249b0bdcd9fd8e154182452453944081e08c25341",
        "role": "target", "geom": "muse-glimmer-1.0-cyberdefend", "family": "muse",
    },
    # Muse Glimmer 1.5 LoRAs, Drafters & Vision Projectors
    "muse_lora_fable_coder": {
        "repo": MUSE_FABLE_LORA_REPO, "rev": MUSE_FABLE_LORA_REV,
        "remote": "muse-glimmer-1.5-30b-fable-5.1-coder-distill-lora-f16.gguf",
        "local": "muse-glimmer-1.5-30b-fable-5.1-coder-distill-lora-f16.gguf",
        "bytes": 209_641_696,
        "sha256": "4d61109bfbca3f579d8e96f0a9da9e89a00424ab92bf3f5bf05dd5e2e7727102",
        "role": "lora", "family": "muse",
    },
    "muse_dflash_q4k": {
        "repo": MUSE_META_GGUF_REPO, "rev": MUSE_META_GGUF_REV,
        "remote": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "local": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "bytes": 1_883_980_192,
        "sha256": "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
        "role": "drafter", "width": 6656, "spec_type": "draft-dflash2", "family": "muse",
    },
    "muse_dflash_q4_0": {
        "repo": MUSE_GGML_REPO, "rev": MUSE_GGML_REV,
        "remote": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "local": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
        "bytes": 1_573_620_736,
        "sha256": "ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a",
        "role": "drafter", "width": 6656, "spec_type": "draft-dflash2", "family": "muse",
    },
    "muse_dflash_q8": {
        "repo": MUSE_UNSLOTH_REPO, "rev": MUSE_UNSLOTH_REV,
        "remote": "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "local": "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "bytes": 2_959_526_912,
        "sha256": "39f9f578c3a57b6280387c65c9f7092ec25d9c72239a3656506bd666c2d2e164",
        "role": "drafter", "width": 6656, "spec_type": "draft-dflash2", "family": "muse",
    },
    "muse_mmproj_int4": {
        "repo": MUSE_META_GGUF_REPO, "rev": MUSE_META_GGUF_REV,
        "remote": "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "local": "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "bytes": 1_664_293_760,
        "sha256": "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
        "role": "mmproj", "family": "muse",
    },
    "muse_mmproj_q8": {
        "repo": MUSE_UNSLOTH_REPO, "rev": MUSE_UNSLOTH_REV,
        "remote": "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "local": "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "bytes": 2_055_298_080,
        "sha256": "c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48",
        "role": "mmproj", "family": "muse",
    },
}

MISTRAL5_ARTIFACTS: dict[str, dict] = {
    "m5_target_official_mxfp4": {
        "repo": MISTRAL5_GGML_REPO, "rev": MISTRAL5_GGML_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "bytes": 53_382_640_032,
        "sha256": "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_gsq_iq3": {
        "repo": MISTRAL5_XYLOLABS_REPO, "rev": MISTRAL5_XYLOLABS_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
        "bytes": 40_566_768_128,
        "sha256": "fb97e4e1202f76b8298cafca844b33c932499b0982d97ebcd35f4c67a14236ca",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_gsq_iq2xs": {
        "repo": MISTRAL5_XYLOLABS_REPO, "rev": MISTRAL5_XYLOLABS_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
        "bytes": 32_437_297_664,
        "sha256": "0a1876e508ebd4f14991d022bc9de944501cc90c40d26a7c095d989029e0e0cd",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_fast_iq2": {
        "repo": MISTRAL5_UNSLOTH_REPO, "rev": MISTRAL5_UNSLOTH_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        "bytes": 26_760_020_512,
        "sha256": "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_concise_q2k": {
        "repo": MISTRAL5_CONCISE_REPO, "rev": MISTRAL5_CONCISE_REV,
        "remote": "Q2_K/Mistral-5-Nano-Concise-v2-Q2_K-00001-of-00001.gguf",
        "local": "Mistral-5-Nano-Concise-v2-Q2_K.gguf",
        "bytes": 36_207_508_352,
        "sha256": "4493acae6a62fa00ab59aae884670ac58a38eb55c83dbf8a51b083fdc04917ba",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_unc_q3km": {
        "repo": MISTRAL5_ATOMIC_UNC_REPO, "rev": MISTRAL5_ATOMIC_UNC_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M/NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M.gguf",
        "bytes": 47_567_111_936,
        "sha256": "944f7dd8e0616d08b72fa7cca6713c8e7872d635db50ed809fb0e8bc8147df49",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_unc_iq2": {
        "repo": MISTRAL5_ATOMIC_UNC_REPO, "rev": MISTRAL5_ATOMIC_UNC_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf",
        "bytes": 28_946_523_744,
        "sha256": "d1bcabf719aac75f2a6b6c5fe3a034ef9d1a925d4415ac73fd12ba594c8dd986",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_heretic_iq3": {
        "repo": MISTRAL5_HERETIC_REPO, "rev": MISTRAL5_HERETIC_REV,
        "remote": "NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf",
        "local": "NemoChonk-Nano-95B-A7B-Heretic-IQ3_XXS.gguf",
        "bytes": 38_759_071_200,
        "sha256": "d452d03562f624aa9f477f79e9b08a0da898cb0d9795b37921bed31c471c207c",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_derisked_iq3": {
        "repo": MISTRAL5_DERISKED_REPO, "rev": MISTRAL5_DERISKED_REV,
        "remote": "UD-IQ3_XXS/Nano-95B-A7B-DERISKED-UD-IQ3_XXS.gguf",
        "local": "Nano-95B-A7B-DERISKED-UD-IQ3_XXS.gguf",
        "bytes": 39_994_423_488,
        "sha256": "0d279d070173339c810ec60679c743e0d5296a58ead7fee9c0f85a7a0ccd7bd0",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    "m5_target_derisked_iq2": {
        "repo": MISTRAL5_DERISKED_REPO, "rev": MISTRAL5_DERISKED_REV,
        "remote": "UD-IQ2_XXS/Nano-95B-A7B-DERISKED-UD-IQ2_XXS.gguf",
        "local": "Nano-95B-A7B-DERISKED-UD-IQ2_XXS.gguf",
        "bytes": 28_330_064_064,
        "sha256": "826507b99dd599d1920b35458398bb4c8a44972b3869d22154b8368d94ee488d",
        "role": "target", "geom": "mistral-5-nano", "family": "mistral5",
    },
    # Mistral 5 Nano MTP Drafters & Pixtral Vision Projectors
    "m5_mtp_mxfp4": {
        "repo": MISTRAL5_GGML_REPO, "rev": MISTRAL5_GGML_REV,
        "remote": "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "local": "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "bytes": 3_530_462_432,
        "sha256": "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
        "role": "drafter", "width": 3072, "spec_type": "draft-mtp", "family": "mistral5",
    },
    "m5_mtp_derisked": {
        "repo": MISTRAL5_DERISKED_REPO, "rev": MISTRAL5_DERISKED_REV,
        "remote": "MTP/mtp-Nano-95B-A7B-DERISKED-MXFP4-Q8_0.gguf",
        "local": "mtp-Nano-95B-A7B-DERISKED-MXFP4-Q8_0.gguf",
        "bytes": 3_530_450_208,
        "sha256": "7bd6abf88c419ebe9cf149f7153d5e2845345828ec04c4fc4924101c5709ccb9",
        "role": "drafter", "width": 3072, "spec_type": "draft-mtp", "family": "mistral5",
    },
    "m5_mmproj_q8": {
        "repo": MISTRAL5_GGML_REPO, "rev": MISTRAL5_GGML_REV,
        "remote": "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "local": "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "bytes": 1_827_190_752,
        "sha256": "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345",
        "role": "mmproj", "family": "mistral5",
    },
    "m5_mmproj_derisked_bf16": {
        "repo": MISTRAL5_DERISKED_REPO, "rev": MISTRAL5_DERISKED_REV,
        "remote": "mmproj-Nano-95B-A7B-DERISKED-BF16.gguf",
        "local": "mmproj-Nano-95B-A7B-DERISKED-BF16.gguf",
        "bytes": 3_375_478_048,
        "sha256": "1e991d73d32a85f90fadd28ece129e5a86eaa9cf0964d9538e2b8d55582eefbf",
        "role": "mmproj", "family": "mistral5",
    },
}

# Glimmer uses the original ISTA sidecars pinned by Strata Control. The Q4_K drafter changed
# size on the repository's main branch, so keep its revision and digest together.
_GLIMMER_FILES = {
    "iq2xs": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", 10_989_277_440,
              "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"),
    "iq2s": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf", 11_805_729_024,
             "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"),
    "iq3xxs": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 12_627_774_976,
               "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"),
    "iq3s": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", 13_442_362_880,
             "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5"),
    "drafter": ("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", 1_645_665_280,
                "c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076"),
    "mmproj": ("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", 2_055_298_080,
               "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107"),
    "atomic_iq3xxs": ("Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf", 11_142_406_592,
                      "ea4ebcef8c4090f1680733495f98aff51dd2eb3728f2d6b9b34c7a1b1d3e81d9"),
    "atomic_iq3s": ("Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf", 12_524_102_336,
                    "941fd0ab6ac8eb3ba01f5be1a962608163010f981213f29bc9c7e9c0c834f388"),
    "atomic_iq4xs": ("Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", 15_218_454_464,
                     "be1dfc821e7e89b16e372dff19dd22302385d3dde77ecf9c0e4290695734f9c7"),
}
for _key, (_file, _size, _digest) in _GLIMMER_FILES.items():
    _atomic = _key.startswith("atomic_")
    MUSE_ARTIFACTS["glimmer_" + _key] = {
        "repo": MUSE_ATOMIC_UNC_REPO if _atomic else "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
        "rev": MUSE_ATOMIC_UNC_REV if _atomic else "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1",
        "local": _file, "remote": _file, "bytes": _size, "sha256": _digest,
        "role": _key if _key in ("drafter", "mmproj") else "target", "geom": "muse-glimmer-1.5", "family": "muse",
    }

ALL_ARTIFACTS: dict[str, dict] = {**GEMMA_ARTIFACTS, **INKLING_ARTIFACTS, **MUSE_ARTIFACTS, **MISTRAL5_ARTIFACTS}


def artifact_filenames(art: dict) -> tuple[str, ...]:
    remote = Path(art["remote"]).name
    return (art["local"],) if remote == art["local"] else (art["local"], remote)


def _qwen4_models() -> dict[str, dict]:
    out: dict[str, dict] = {
        "qwen4-basalt": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "standard",
            "tone": "accent",
            "short": "Qwen4 Basalt NVFP4",
            "title": "Qwen4 35B A3B · Basalt NVFP4",
            "quant_badge": "BASALT NVFP4",
            "badge": "RTX 5090 Flagship · 1M",
            "label": "[32 GB Blackwell] Qwen4 35B A3B Basalt NVFP4 (1M ctx, DFlash-2, 4 slots)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 48,
            "api_model_id": "qwen4-35b-a3b-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.PACK_SIZE,
            "vram_gib": 26.5,
            "variant": "Qwen4 35B A3B Basalt NVFP4",
            "quality_label": "Calibrated NVFP4 + int8 dense + DFlash-2 · Basalt",
            "tagline": (
                "Flagship Qwen4 35B A3B on native Basalt NVFP4: calibrated GPTQ experts, int8 dense "
                "projections, built-in DFlash-2 & Dec-7 MTP, tensor-core batched NVFP4 KV, 1M context, and optional Looped-Qwen4."
            ),
            "why_choose": (
                "Delivers 430–1,180+ tok/s decode and 22–32K tok/s prefill on RTX 5090 with 100% GPU-resident "
                "NVFP4 experts, tensor-core batched NVFP4/INT8 KV cache, and zero-copy reuse of existing Basalt packs."
            ),
            "best_for": "RTX 5090 (32 GB Blackwell) flagship agentic coding, 1M-context repo analysis, and fast multi-slot serving.",
            "tradeoff": "Requires an RTX 50-series Blackwell GPU (32 GB) and a 34.4 GB pack (48+ GB RAM recommended for RAM PLE).",
        },
        "qwen4-basalt-nvidia-nvfp4": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "standard",
            "tone": "accent",
            "short": "Qwen4 NVIDIA NVFP4",
            "title": "Qwen4 35B A3B · NVIDIA NVFP4 (BF16 PLE)",
            "quant_badge": "NVIDIA NVFP4",
            "badge": "NVIDIA ModelOpt · 1M",
            "label": "[32 GB Blackwell] Qwen4 35B A3B NVIDIA ModelOpt NVFP4 (BF16 PLE, DFlash-2, 1M)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "qwen4-35b-a3b-nvidia-nvfp4",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.NVIDIA_PACK_SIZE,
            "vram_gib": 26.5,
            "variant": "Qwen4 35B A3B NVIDIA NVFP4 (BF16 PLE)",
            "quality_label": "NVIDIA ModelOpt NVFP4 (GPQA 86.7% · TB2.1 85.7%) + BF16 PLE + DFlash-2 · Basalt",
            "tagline": (
                "NVIDIA's official Model Optimizer Qwen4-35B-A3B-NVFP4 checkpoint packaged for Basalt: "
                "original NVFP4 routed experts, BF16 PLE (0.15% L2 vs FP8 source), INT8 dense/head, RadixArk DFlash-2 & MTP, vision, and 1M context."
            ),
            "why_choose": (
                "Preserves NVIDIA's calibrated ModelOpt NVFP4 expert weights (matching or edging BF16 on GPQA Diamond 86.70% & "
                "Terminal-Bench 2.1 85.67%) with BF16 PLE streamed from NVMe or RAM — hitting ~402–1,289 tok/s decode and ~34.6K tok/s prefill on RTX 5090."
            ),
            "best_for": "RTX 5090 (32 GB Blackwell) users wanting NVIDIA's official ModelOpt NVFP4 quantization with BF16 PLE fidelity and full Basalt DFlash-2 speed.",
            "tradeoff": "63.8 GB pack (41 GiB BF16 PLE streams from NVMe with ~6 GiB RAM or stays RAM-resident on >= 64 GB RAM); requires Blackwell GPU.",
        },
        "qwen4-basalt-mxfp8": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "standard",
            "tone": "good",
            "short": "Qwen4 Basalt MXFP8",
            "title": "Qwen4 35B A3B · Basalt MXFP8 (8-Bit)",
            "quant_badge": "BASALT MXFP8",
            "badge": "8-Bit Max Precision · 1M",
            "label": "[32 GB Blackwell] Qwen4 35B A3B Basalt MXFP8 (8-Bit, 1M ctx, DFlash-2)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "qwen4-35b-a3b-basalt-mxfp8",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MXFP8_PACK_SIZE,
            "vram_gib": 29.0,
            "variant": "Qwen4 35B A3B Basalt MXFP8",
            "quality_label": "8-Bit MXFP8 + Q8_0 dense/PLE (KLD 0.039 · 95.4% Top-1) · Basalt",
            "tagline": (
                "True 8-bit Qwen4 35B A3B on Basalt: MXFP8 tensor-core experts, Q8_0 dense projections & PLE, "
                "built-in DFlash-2 & Dec-7 MTP, adaptive GPU/RAM expert cache, and full 1M context."
            ),
            "why_choose": (
                "Matches near-BF16 8-bit fidelity (KLD 0.0390, 95.37% Top-1) while decoding ~400–860+ tok/s and "
                "prefilling ~21K tok/s on RTX 5090 — ~2× faster than llama.cpp IQ3_XXS at more than double the weight precision."
            ),
            "best_for": "RTX 5090 workstations (>= 64 GB RAM) demanding maximum 8-bit precision without sacrificing Blackwell speed.",
            "tradeoff": "61.9 GB pack; keeps ~86% of experts in 32 GB VRAM with ~14% adaptively cached in host RAM (supports Looped-Qwen4 v2.2 on Basalt).",
        },
        "qwen4-basalt-ista-iq3xxs": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "standard",
            "tone": "good",
            "short": "Qwen4 Basalt ISTA IQ3",
            "title": "Qwen4 35B A3B · Basalt ISTA IQ3_XXS",
            "quant_badge": "BASALT ISTA 3.25-BIT",
            "badge": "16–32 GB Blackwell · 1M",
            "label": "[16-32 GB Blackwell] Qwen4 35B A3B Basalt ISTA IQ3_XXS (1M ctx, MTP, >2× llama.cpp)",
            "tier": "16gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 36,
            "api_model_id": "qwen4-35b-a3b-basalt-ista-iq3xxs",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.ISTA_IQ3_EST_SIZE,
            "vram_gib": 18.5,
            "variant": "Qwen4 35B A3B Basalt ISTA IQ3_XXS",
            "quality_label": "ISTA GSQ-RCO IQ3_XXS (3.25 bpw · 100% avg) + Q8_0 PLE · Basalt",
            "tagline": (
                "ISTA-DASLab 3.25-bit GSQ-RCO routed experts + Q8_0 PLE running natively on Basalt: "
                "bit-identical ISTA weights, built-in Dec-7 MTP (and grafted DFlash-2 when available), 1M NVFP4/INT8 KV, Looped-Qwen4 v2.2 (T=2/T=3/LoopCD), and 1-click local conversion."
            ),
            "why_choose": (
                "Combines ISTA GSQ-RCO's near-BF16 14 GB GPU footprint with Basalt's CUDA graphs, native IQ kernels, and Dec-7 MTP "
                "(544 conv / 1,007 struct / 493 prose tok/s & 17K pp16k on RTX 5090 — >2× faster than llama.cpp CUDA!) while fitting 16 GB+ Blackwell GPUs."
            ),
            "best_for": "16–32 GB Blackwell GPUs (RTX 5060 Ti 16 GB / 5070 Ti / 5080 / 5090) wanting ISTA IQ3_XXS precision at Basalt speed.",
            "tradeoff": "One-time ~2 min local conversion from ISTA GGUFs (0 GB download if ISTA GGUFs are already on disk); requires Blackwell GPU.",
        },
        "qwen4-basalt-ista-iq2s": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "standard",
            "tone": "accent",
            "short": "Qwen4 Basalt ISTA IQ2",
            "title": "Qwen4 35B A3B · Basalt ISTA IQ2_S",
            "quant_badge": "BASALT ISTA 2.75-BIT",
            "badge": "12–32 GB Blackwell · 1M",
            "label": "[12-32 GB Blackwell] Qwen4 35B A3B Basalt ISTA IQ2_S (1M ctx, MTP, Compact)",
            "tier": "12gb",
            "min_vram_gib": 11,
            "blackwell_required": True,
            "recommended_ram_gib": 36,
            "api_model_id": "qwen4-35b-a3b-basalt-ista-iq2s",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.ISTA_IQ2_EST_SIZE,
            "vram_gib": 16.0,
            "variant": "Qwen4 35B A3B Basalt ISTA IQ2_S",
            "quality_label": "ISTA GSQ-RCO IQ2_S (2.75 bpw · 95.3% avg) + Q8_0 PLE · Basalt",
            "tagline": (
                "Compact ISTA-DASLab 2.75-bit GSQ-RCO routed experts (11.9 GB GPU) + Q8_0 PLE running natively on Basalt: "
                "built-in Dec-7 MTP, 1M elastic NVFP4/INT8 KV, Looped-Qwen4 v2.2 (T=2/T=3/LoopCD), and 1-click zero-dependency local conversion."
            ),
            "why_choose": (
                "Smallest native Basalt Qwen4 pack (~11.9 GB weights): hits 562 conv / 1,096 struct / 502 prose tok/s & 16.9K pp16k on RTX 5090 "
                "(17.6 GiB VRAM still free alongside ComfyUI) and brings Basalt speed + 1M context down to 12–16 GB Blackwell GPUs (RTX 5070 / 5060 Ti 16 GB)."
            ),
            "best_for": "12–16 GB Blackwell GPUs (RTX 5070 / 5060 Ti / 5070 Ti) or RTX 5090 systems sharing VRAM with image/video models.",
            "tradeoff": "One-time ~2 min local conversion from ISTA GGUFs (0 GB download if ISTA GGUFs are already on disk); trades ~4.7% avg vs IQ3_XXS.",
        },
        # ---- Qwen4 35B A3B Cybersecurity (Basalt NVFP4 + ISTA GSQ-RCO IQ3_XXS) ----
        "qwen4-basalt-cyber-rezraf": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "rezraf Cyber NVFP4",
            "title": "Qwen4 35B A3B · rezraf Cyber v3 (Basalt NVFP4)",
            "quant_badge": "CYBER NVFP4",
            "badge": "AppSec & Blue Team · 1M",
            "label": "[32 GB Blackwell] Qwen4 rezraf Cyber v3 Basalt NVFP4 (YARA/Sigma/CVE, DFlash-2, 1M)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 48,
            "api_model_id": "qwen4-35b-a3b-cyber-rezraf-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.CYBER_REZRAF_SIZE,
            "vram_gib": 26.5,
            "variant": "rezraf Qwen4 35B A3B Cyber v3 Basalt NVFP4",
            "quality_label": "Calibrated IEEE-FP32 GPTQ NVFP4 + int8 dense + DFlash-2 & MTP · Basalt",
            "tagline": (
                "rezraf's Qwen4-35B-A3B-Cyber v3 on native Basalt NVFP4: calibrated 1,200-conv GPTQ experts, "
                "int8 dense projections, built-in RadixArk DFlash-2 & Dec-7 MTP, vision, and 1M context (MIT)."
            ),
            "why_choose": (
                "Specializes in AppSec, secure coding, CVE remediation, YARA/Sigma rules, SOC/IR triage, and agentic "
                "security engineering (Fable-5 coding) at full RTX 5090 Blackwell NVFP4 speed (~430–1,180+ tok/s)."
            ),
            "best_for": "Defensive AppSec, code audit, CVE patching, YARA/Sigma rule writing, and agentic security workflows on RTX 5090.",
            "tradeoff": "Requires a 32 GB Blackwell GPU and a 34.4 GB pack (48+ GB RAM recommended for RAM PLE).",
        },
        "qwen4-basalt-cyber-sergiogmn": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "sergiogmn Cyber NVFP4",
            "title": "Qwen4 35B A3B · sergiogmn Cyber (Basalt NVFP4)",
            "quant_badge": "CYBER NVFP4",
            "badge": "Sec Research & Red Team · 1M",
            "label": "[32 GB Blackwell] Qwen4 sergiogmn Cyber Basalt NVFP4 (Calibrated + Cyber-Frost DFlash-2)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 48,
            "api_model_id": "qwen4-35b-a3b-cyber-sergiogmn-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.CYBER_SERGIOGMN_SIZE,
            "vram_gib": 26.5,
            "variant": "sergiogmn Qwen4 35B A3B Cyber Basalt NVFP4",
            "quality_label": "Calibrated GPTQ NVFP4 + Multilingual Fix v3.2 + Cyber-Frost DFlash-2 & MTP · Basalt",
            "tagline": (
                "sergiogmn's Qwen4-35B-A3B-Cyber on calibrated Basalt NVFP4 (johnlockejrr build): calibrated GPTQ "
                "experts, Multilingual-Fix v3.2 lm_head, Cyber-Frost DFlash-2, Dec-7 MTP, vision, and 1M context (Apache-2.0)."
            ),
            "why_choose": (
                "Trained for deep cybersecurity research, vulnerability analysis, exploit/defense mechanics, red-teaming, "
                "and CTI with surgical abliteration and clean German/English output at full Blackwell NVFP4 speed."
            ),
            "best_for": "Vulnerability research, authorized pentesting/red-teaming, exploit analysis, and CTI on RTX 5090.",
            "tradeoff": "Requires a 32 GB Blackwell GPU and a 34.4 GB pack (48+ GB RAM recommended for RAM PLE).",
        },
        "qwen4-basalt-cyber-rumiii": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "Rumiii CyberDefence NVFP4",
            "title": "Qwen4 35B A3B · Rumiii CyberDefence (Basalt NVFP4)",
            "quant_badge": "CYBER NVFP4",
            "badge": "Blue Team & SOC · 1M",
            "label": "[32 GB Blackwell] Qwen4 Rumiii CyberDefence Basalt NVFP4 (MITRE/NIST/SOC, DFlash-2, 1M)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 48,
            "api_model_id": "qwen4-35b-a3b-cyberdefence-rumiii-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.PACK_SIZE,
            "vram_gib": 26.5,
            "variant": "Rumiii Qwen4 35B A3B CyberDefence Basalt NVFP4",
            "quality_label": "Rumiii BF16 attention splice + Calibrated GPTQ NVFP4 experts + DFlash-2 & MTP · Basalt",
            "tagline": (
                "Rumiii's Qwen4-35B-A3B-CyberDefence on native Basalt NVFP4: splices Rumiii's 16-bit attention-only "
                "fine-tune onto calibrated GPTQ NVFP4 routed experts, preserving DFlash-2, Dec-7 MTP, and vision (Apache-2.0)."
            ),
            "why_choose": (
                "Purpose-built defensive security specialist (SOC triage, incident response, DFIR, MITRE ATT&CK, NIST/ISO "
                "compliance, detection engineering) keeping 100% calibrated GPTQ NVFP4 expert accuracy at RTX 5090 speed."
            ),
            "best_for": "Blue-team defense, SOC playbooks, incident response, DFIR, threat hunting, and compliance analysis on RTX 5090.",
            "tradeoff": "Downloads only the 6 modified BF16 shards (19.5 GB) and splices locally (~1 min) onto your calibrated Qwen4 NVFP4 pack.",
        },
        "qwen4-basalt-ista-cyber-rezraf": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "rezraf Cyber ISTA IQ3",
            "title": "Qwen4 35B A3B · rezraf Cyber v3 (Basalt ISTA IQ3_XXS)",
            "quant_badge": "CYBER ISTA 3.25-BIT",
            "badge": "16–32 GB Blackwell · RCO",
            "label": "[16-32 GB Blackwell] Qwen4 rezraf Cyber v3 Basalt ISTA IQ3_XXS (14 GB GPU, MTP, 1M)",
            "tier": "16gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 36,
            "api_model_id": "qwen4-35b-a3b-cyber-rezraf-basalt-ista",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.ISTA_IQ3_EST_SIZE,
            "vram_gib": 18.5,
            "variant": "rezraf Qwen4 35B A3B Cyber v3 Basalt ISTA IQ3_XXS",
            "quality_label": "ISTA GSQ-RCO IQ3_XXS (3.25 bpw) + rezraf Q8_0 dense + Q8_0 PLE · Basalt",
            "tagline": (
                "rezraf Cyber v3 running natively on Basalt with ISTA GSQ-RCO 3.25-bit non-uniform routed experts "
                "(14 GB GPU), rezraf Q8_0 dense projections, Q8_0 PLE, Dec-7 MTP, DFlash-2, and 1M context."
            ),
            "why_choose": (
                "Pairs AtomicChat 1.8's gradient-allocated ISTA RCO IQ3_XXS experts with rezraf's exact 8-bit Cyber v3 "
                "dense weights and Q8_0 PLE for ~14 GB GPU footprint (~540+ tok/s on RTX 5090, fits 16 GB+ Blackwell)."
            ),
            "best_for": "16–32 GB Blackwell GPUs wanting rezraf Cyber v3 with compact ~14 GB VRAM footprint and ISTA RCO precision.",
            "tradeoff": "One-time local conversion from AtomicChat 1.8 RCO IQ3_XXS + rezraf dense weights + shared Q8_0 PLE; requires Blackwell.",
        },
        "qwen4-basalt-ista-cyber-sergiogmn": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "sergiogmn Cyber ISTA IQ3",
            "title": "Qwen4 35B A3B · sergiogmn Cyber (Basalt ISTA IQ3_XXS)",
            "quant_badge": "CYBER ISTA 3.25-BIT",
            "badge": "16–32 GB Blackwell · Official ISTA",
            "label": "[16-32 GB Blackwell] Qwen4 sergiogmn Cyber Basalt ISTA IQ3_XXS (Official ISTA, 14 GB GPU, 1M)",
            "tier": "16gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 36,
            "api_model_id": "qwen4-35b-a3b-cyber-sergiogmn-basalt-ista",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.ISTA_IQ3_EST_SIZE,
            "vram_gib": 18.5,
            "variant": "sergiogmn Qwen4 35B A3B Cyber Basalt ISTA IQ3_XXS",
            "quality_label": "Official ISTA GSQ-RCO IQ3_XXS (3.25 bpw) + Q8_0 PLE + Dec-7 MTP · Basalt",
            "tagline": (
                "sergiogmn's official ISTA GSQ-RCO 3.25-bit IQ3_XXS Cybersecurity weights converted bit-identically to "
                "native Basalt with shared Q8_0 PLE, Dec-7 MTP, grafted DFlash-2 & vision, and 1M context."
            ),
            "why_choose": (
                "Bit-identical official sergiogmn ISTA GSQ-RCO IQ3_XXS tensors running on Basalt's CUDA-graph IQ "
                "kernels (>2× faster than llama.cpp CUDA) with only ~14 GB GPU weight footprint and zero PLE re-download."
            ),
            "best_for": "16–32 GB Blackwell GPUs wanting sergiogmn's official ISTA GSQ-RCO IQ3_XXS precision at native Basalt speed.",
            "tradeoff": "One-time ~2 min local conversion from sergiogmn's 15.5 GB ISTA shard + shared local Q8_0 PLE; requires Blackwell.",
        },
        "qwen4-basalt-ista-cyber-rumiii": {
            "family": "qwen4",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "Rumiii CyberDefence ISTA IQ3",
            "title": "Qwen4 35B A3B · Rumiii CyberDefence (Basalt ISTA IQ3_XXS)",
            "quant_badge": "CYBER ISTA 3.25-BIT",
            "badge": "16–32 GB Blackwell · RCO",
            "label": "[16-32 GB Blackwell] Qwen4 Rumiii CyberDefence Basalt ISTA IQ3_XXS (14 GB GPU, MTP, 1M)",
            "tier": "16gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 36,
            "api_model_id": "qwen4-35b-a3b-cyberdefence-rumiii-basalt-ista",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.ISTA_IQ3_EST_SIZE,
            "vram_gib": 18.5,
            "variant": "Rumiii Qwen4 35B A3B CyberDefence Basalt ISTA IQ3_XXS",
            "quality_label": "ISTA GSQ-RCO IQ3_XXS (3.25 bpw) + Rumiii Q8_0 attn splice + Q8_0 PLE · Basalt",
            "tagline": (
                "Rumiii CyberDefence running natively on Basalt with bit-identical ISTA GSQ-RCO IQ3_XXS routed "
                "experts, Q8_0 Rumiii BF16 attention weights, Q8_0 PLE, Dec-7 MTP, grafted DFlash-2, and 1M context."
            ),
            "why_choose": (
                "Because Rumiii CyberDefence only modifies attention layers, splicing its BF16 attention weights onto "
                "official ISTA GSQ-RCO IQ3_XXS experts yields full ISTA precision at ~14 GB GPU footprint and >2× llama.cpp speed."
            ),
            "best_for": "16–32 GB Blackwell GPUs wanting Rumiii CyberDefence Blue-Team security with compact 14 GB VRAM and ISTA precision.",
            "tradeoff": "One-time ~2 min local build from stock ISTA IQ3_XXS + 6 Rumiii BF16 shards (19.5 GB); requires Blackwell.",
        },
    }
    for key, sb in strata_engine.BUILDS.items():
        if sb.get("top1_pct") is not None and sb.get("kl") is not None:
            match_short = f"{sb['top1_pct']:.1f}% match, 1M ctx"
            qual = f"Strata {sb['build']} ({sb['top1_pct']:.1f}% BF16 match · KL {sb['kl']:.3f}) · {strata_engine.ENGINE_LABEL}"
        elif sb.get("recovery_pct") is not None:
            match_short = f"{sb['bpw']:.2f}-bit · {sb['recovery_pct']:.1f}% BF16 avg, 1M ctx"
            qual = f"Strata {sb['build']} ({sb['bpw']:.2f}-bit · {sb['recovery_pct']:.1f}% BF16 avg) · {strata_engine.ENGINE_LABEL}"
        elif sb.get("kl") is not None:
            match_short = f"{sb['bpw']:.1f}-bit K-quant · KL {sb['kl']:.3f}, 1M ctx"
            qual = f"Strata {sb['build']} ({sb['bpw']:.1f}-bit · KL {sb['kl']:.3f}) · {strata_engine.ENGINE_LABEL}"
        else:
            match_short = f"{sb['bpw']:.1f}-bit K-quant, 1M ctx"
            qual = f"Strata {sb['build']} ({sb['bpw']:.1f}-bit K-quant) · {strata_engine.ENGINE_LABEL}"
        out[key] = {
            "family": "qwen4",
            "engine": "strata",
            "strata_build": sb["build"],
            "category": "standard",
            "tone": "good" if key in ("qwen4-strata-compact", "qwen4-strata-iq2s", "qwen4-strata-iq3xxs") else "accent",
            "short": sb["short"],
            "title": sb["title"],
            "quant_badge": sb["quant_badge"],
            "badge": sb["badge"],
            "label": f"[AMD/NVIDIA] {sb['title']} ({match_short})",
            "tier": sb["tier"],
            "min_vram_gib": sb["min_vram_gib"],
            "recommended_ram_gib": sb["recommended_ram_gib"],
            "api_model_id": sb["api_model_id"],
            "context": strata_engine.NATIVE_CONTEXT,
            "max_slots": 4,
            "bytes": sb["bytes"],
            "vram_gib": round(sb["bytes"] / (1024 ** 3), 1),
            "variant": f"Qwen4 35B A3B Strata {sb['build']}",
            "quality_label": qual,
            "tagline": sb["tagline"],
            "why_choose": sb["why_choose"],
            "best_for": sb["best_for"],
            "tradeoff": sb["tradeoff"],
        }
    q4_meta = {
        "qwen4-ista-iq3xxs": (
            "Qwen4 ISTA IQ3_XXS", "Qwen4 35B A3B · ISTA GSQ-RCO IQ3_XXS", "ISTA 3.25-BIT", "14 GB GPU · 100% Avg",
            "ISTA-DASLab non-uniform 3.25-bit GSQ-RCO GGUF (14.0 GB on GPU) + Q8_0 lazy PLE, embedded Dec 7 MTP (CUDA) & DFlash-2 parallel drafter (Vulkan) on llama.cpp b13588.",
            "Allocates per-tensor precision via gradient search (Q4_K–Q6_K attention, IQ2–IQ3_S experts) to match BF16 benchmark average at 14 GB GPU — fits 100% on-GPU with 1M context on RTX 5090 / R9700 / 24 GB cards and runs down to 8–16 GB GPUs via dynamic --n-cpu-moe.",
            "8–16 GB NVIDIA GPUs (RTX 5070 Ti / 4070 Ti / 3080 Ti / 3060), AMD Radeon Vulkan alternative to Strata, or RTX 5090 / 24–32 GB GPUs wanting 100% VRAM-resident 1M Qwen4 with zero expert streaming.",
            "38.2 GB total disk (15.5 GB weights + 21.8 GB Q8_0 n-gram table + 0.9 GB vision; table uses 0 GiB VRAM via SSD mmap).",
        ),
        "qwen4-ista-iq2s": (
            "Qwen4 ISTA IQ2_S", "Qwen4 35B A3B · ISTA GSQ-RCO IQ2_S", "ISTA 2.75-BIT", "11.9 GB GPU · Compact",
            "ISTA-DASLab compact 2.75-bit GSQ-RCO GGUF (11.9 GB on GPU, 95.3% BF16 recovery) + shared Q8_0 lazy PLE & DFlash-2 parallel drafter (Vulkan) on llama.cpp b13588.",
            "Smallest high-accuracy Qwen4 GGUF: calibrated CUDA/Vulkan placement keeps ~60–72% of experts in VRAM on 12 GB cards (RTX 4070 Ti / 3080 Ti / 4070 / 5070) and 85–100% on 16 GB cards, with smooth 128K–256K context down to 8 GB GPUs.",
            "8–12 GB NVIDIA & AMD Radeon GPUs or tight 16 GB desktop-VRAM systems wanting fast Qwen4 GGUF decode with minimal CPU MoE offload.",
            "Trades ~4.7% task average vs IQ3_XXS for 2.1 GB less VRAM; shares the same 21.8 GB Q8_0 n-gram table on disk.",
        ),
        "qwen4-ista-cyber-sergiogmn": (
            "sergiogmn Cyber ISTA", "Qwen4 35B A3B · sergiogmn Cyber ISTA IQ3_XXS", "CYBER ISTA 3.25-BIT", "14 GB GPU · CUDA/Vulkan",
            "sergiogmn's official Qwen4-35B-A3B-Cyber ISTA GSQ-RCO 3.25-bit GGUF (14.0 GB on GPU) + shared Q8_0 lazy PLE & Dec-7 MTP on llama.cpp b13588.",
            "Runs sergiogmn's official ISTA GSQ-RCO Cybersecurity GGUF across non-Blackwell NVIDIA CUDA and AMD Vulkan GPUs while sharing the exact same 21.8 GB Q8_0 PLE table zero-copy.",
            "Non-Blackwell NVIDIA (RTX 4090 / 3090 / 4070 Ti) & AMD Radeon Vulkan GPUs wanting Qwen4 Cybersecurity research in 14 GB GPU.",
            "15.5 GB download if Q8_0 PLE is already on disk; on RTX 50-series Blackwell prefer qwen4-basalt-ista-cyber-sergiogmn (>2× faster).",
        ),
        "qwen4-nvfp4": (
            "NVFP4 GGUF", "Qwen4 35B A3B · NVFP4 GGUF", "QWEN4 NVFP4", "1M · llama.cpp",
            "Qwen4 35B A3B in NVFP4 GGUF + separate PLE on llama.cpp b13588-nvfp4kv (1M context, auto CPU/GPU MoE).",
            "Splits routed MoE experts dynamically between GPU VRAM and host RAM to preserve full 1M NVFP4 KV context.",
            "RTX 5090 / 24-32 GB NVIDIA GPUs wanting llama.cpp's 4 tuning profiles (coding, coding-ram, coding-agents, throughput).",
            "Needs ~43.5 GB disk (NVFP4 + PLE) and >= 28 GB free VRAM in coding mode (~16-24 GB with CPU expert offload).",
        ),
        "qwen4-q4": (
            "Qwen4 Q4_K_M", "Qwen4 35B A3B · Q4_K_M GGUF", "QWEN4 Q4", "1M · Universal",
            "Official ggml-org Qwen4 35B A3B Q4_K_M + MTP drafter on llama.cpp b13588-nvfp4kv.",
            "Dynamic --n-cpu-moe placement adjusts expert layers automatically as free VRAM shifts, supporting 1M context.",
            "High-accuracy 1M-context Qwen4 coding via llama.cpp on 24–32 GB NVIDIA GPUs with 48+ GB RAM.",
            "38.2 GB download; CPU-offloaded expert layers depend on host DDR5 memory bandwidth.",
        ),
        "qwen4-q6": (
            "Qwen4 Q6_K", "Qwen4 35B A3B · Q6_K GGUF", "QWEN4 Q6", "High Precision",
            "High-precision 6-bit Qwen4 35B A3B + Q8_0 MTP drafter on llama.cpp b13588-nvfp4kv.",
            "Near-lossless 6-bit weights for maximum Qwen4 reasoning fidelity with 1M NVFP4 KV cache.",
            "Deep architecture refactors on 32 GB NVIDIA GPUs with 64+ GB host RAM.",
            "53.9 GB download and more CPU-offloaded expert layers than Q4_K_M.",
        ),
        "qwen4-q8": (
            "Qwen4 Q8_0", "Qwen4 35B A3B · Q8_0 GGUF", "QWEN4 Q8", "Reference 8-Bit",
            "Reference 8-bit Qwen4 35B A3B + Q8_0 MTP drafter on llama.cpp b13588-nvfp4kv.",
            "Full 8-bit weight fidelity across all 35B parameters with 1M context via hybrid GPU+RAM MoE placement.",
            "Workstations with 32 GB NVIDIA GPU and 96+ GB host RAM demanding maximum weight fidelity.",
            "62.3 GB download and 31/40 expert layers offloaded to CPU in 1M coding mode.",
        ),
    }
    for key, prof in qwen4_engine.GGUF_PROFILES.items():
        short, title, qbadge, badge, tagline, why, best_for, tradeoff = q4_meta[key]
        is_ista = bool(prof.get("ista"))
        is_cyber = "cyber" in key
        out[key] = {
            "family": "qwen4",
            "engine": "llama_qwen4",
            "category": "cybersecurity" if is_cyber else "standard",
            "tone": "warn" if is_cyber else ("good" if key in ("qwen4-ista-iq3xxs", "qwen4-nvfp4") else "accent"),
            "short": short,
            "title": title,
            "quant_badge": qbadge,
            "badge": badge,
            "label": (
                f"[8-32 GB CUDA/Vulkan] {title} ({prof['gpu_gib']:.1f} GiB GPU, 1M ctx)"
                if is_ista
                else f"[24-32 GB] {title} (1M ctx)"
            ),
            "tier": ("12gb" if key == "qwen4-ista-iq2s" else "16gb") if is_ista else "32gb",
            "min_vram_gib": 6 if is_ista else 16,
            "cuda_required": not is_ista,
            "blackwell_required": key == "qwen4-nvfp4",
            "recommended_ram_gib": (
                16 if key == "qwen4-ista-iq2s"
                else (24 if is_ista else (64 if key in ("qwen4-q6", "qwen4-q8") else 48))
            ),
            "api_model_id": prof["model_id"],
            "context": qwen4_engine.NATIVE_CONTEXT,
            "max_slots": 4,
            "bytes": prof["bytes"],
            "vram_gib": prof["vram_gib"],
            "variant": prof["label"],
            "quality_label": (
                f"ISTA {prof['quant']} ({prof['bpw']:.2f} bpw · {prof['recovery_pct']:.1f}% avg) · {qwen4_engine.ISTA_ENGINE}"
                if is_ista
                else f"{prof['quant']} · {qwen4_engine.ENGINE}"
            ),
            "tagline": tagline,
            "why_choose": why,
            "best_for": best_for,
            "tradeoff": tradeoff,
        }
    return out


def _qwen38_models() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for key, wp in q27_engine.WEIGHT_PROFILES.items():
        out[key] = {
            "family": "qwen38",
            "engine": "q27",
            "category": wp.get("category", "standard"),
            "tone": wp.get("tone", "good"),
            "short": wp["short"],
            "title": wp["label"],
            "quant_badge": wp["quant"],
            "badge": wp.get("badge", "q27 NVFP4"),
            "label": f"[32 GB Blackwell] {wp['label']} (262K, 500+ tok/s)",
            "tier": "32gb",
            "min_vram_gib": 26,
            "blackwell_required": True,
            "api_model_id": q27_engine.MODEL_ID,
            "context": q27_engine.NATIVE_CONTEXT,
            "max_slots": 8,
            "bytes": wp["bytes"],
            "vram_gib": wp["vram_gib"],
            "reserve_gib": wp["reserve_gib"],
            "variant": wp["label"],
            "quality_label": f"{wp['quant']} · {q27_engine.ENGINE_LABEL}",
            "tagline": wp["tagline"],
            "why_choose": wp["why_choose"],
            "best_for": wp["best_for"],
            "tradeoff": wp["tradeoff"],
        }
    return out


def _gemma4_models() -> dict[str, dict]:
    raw: dict[str, dict] = {
        "gemma4-31b-q4xl-32g": {
            "category": "official", "tone": "accent", "short": "Gemma 4 31B Q4_K_XL",
            "title": "Gemma 4 31B · UD-Q4_K_XL", "quant_badge": "31B Q4_K_XL", "badge": "32 GB Best Gemma",
            "label": "[32 GB] Gemma 4 31B UD-Q4_K_XL + MTP Q8", "tier": "32gb", "min_vram_gib": 24, "geom": "31b",
            "target": "target_31b_q4_k_xl", "drafter": "mtp_31b_q8", "mmproj": "mmproj_31b_bf16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 31B UD-Q4_K_XL",
            "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
            "tagline": "Google's flagship Gemma 4 31B dense model in unsloth Dynamic Q4_K_XL with MTP drafter.",
            "why_choose": "Selective per-tensor quantization (17.5 GiB) leaves generous room for long context, vision, or multiple slots on 32 GB GPUs.",
            "best_for": "Coding, tool calling, and general reasoning on 32 GB GPUs (especially non-Blackwell 32 GB).",
            "tradeoff": "UD-Q5_K_XL keeps more weight precision at the cost of less KV headroom.",
        },
        "gemma4-31b-q5xl-32g": {
            "category": "official", "tone": "good", "short": "Gemma 4 31B Q5_K_XL",
            "title": "Gemma 4 31B · UD-Q5_K_XL", "quant_badge": "31B Q5_K_XL", "badge": "High Precision",
            "label": "[32 GB] Gemma 4 31B UD-Q5_K_XL + MTP Q8", "tier": "32gb", "min_vram_gib": 28, "geom": "31b",
            "target": "target_31b_q5_k_xl", "drafter": "mtp_31b_q8", "mmproj": "mmproj_31b_bf16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 31B UD-Q5_K_XL",
            "quality_label": "Dynamic Q5_K_XL, quantized by unsloth",
            "tagline": "5-bit Dynamic Gemma 4 31B with official MTP drafter for extra precision on 32 GB cards.",
            "why_choose": "20.4 GiB of weights (+2.9 GiB vs UD-Q4_K_XL) for sharper recall when maximum weight fidelity matters.",
            "best_for": "Precision-sensitive coding and analysis on 32 GB cards.",
            "tradeoff": "Leaves less VRAM headroom for very long contexts than UD-Q4_K_XL.",
        },
        "gemma4-31b-qat-24g": {
            "category": "official", "tone": "accent", "short": "Gemma 4 31B QAT",
            "title": "Gemma 4 31B · Google QAT Q4_0", "quant_badge": "31B QAT Q4", "badge": "24 GB Dense",
            "label": "[24-32 GB] Gemma 4 31B Google QAT Q4_0 + QAT MTP", "tier": "24gb", "min_vram_gib": 22, "geom": "31b",
            "target": "target_31b_qat_q4_0", "drafter": "mtp_31b_qat_q8", "mmproj": "mmproj_31b_bf16",
            "drafter_label": "Gemma 4 31B QAT MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 31B QAT Q4_0",
            "quality_label": "Q4_0 quantization-aware trained by Google",
            "tagline": "Google's quantization-aware-trained Q4_0 31B dense build with matching QAT MTP drafter.",
            "why_choose": "Smallest 31B build (16.4 GiB), paired with the dedicated QAT MTP head so speculative acceptance stays high.",
            "best_for": "24 GB GPUs wanting the full dense 31B model, or 32 GB cards needing maximum context headroom.",
            "tradeoff": "Dense 31B uses ~4x more KV per token than 26B-A4B MoE on 24 GB cards.",
        },
        "gemma4-26b-a4b-q6k-32g": {
            "category": "official", "tone": "good", "short": "Gemma 4 26B-A4B Q6",
            "title": "Gemma 4 26B-A4B · UD-Q6_K_XL", "quant_badge": "26B MoE Q6", "badge": "Fast 32 GB MoE",
            "label": "[32 GB] Gemma 4 26B-A4B (MoE) UD-Q6_K_XL + MTP Q8", "tier": "32gb", "min_vram_gib": 26, "geom": "26b-a4b",
            "target": "target_26b_q6_k_xl", "drafter": "mtp_26b_q8", "mmproj": "mmproj_26b_bf16",
            "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "f16", "kv_v": "f16", "batch_size": 4096, "ubatch_size": 1024,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 26B-A4B UD-Q6_K_XL",
            "quality_label": "Dynamic Q6_K_XL, quantized by unsloth",
            "tagline": "Fast Gemma 4 26B-A4B MoE (4B active) in 6-bit with exact F16 KV and official MTP drafter.",
            "why_choose": "Only 5 global KV layers x 2 heads -> 4x smaller KV cache than 31B, letting full 256K run in exact F16 KV.",
            "best_for": "Fast multi-slot agent loops and very long contexts on 32 GB GPUs.",
            "tradeoff": "MoE architecture differs from dense 31B; compare quality on your exact workload.",
        },
        "gemma4-26b-a4b-q4xl-24g": {
            "category": "official", "tone": "good", "short": "Gemma 4 26B-A4B Q4",
            "title": "Gemma 4 26B-A4B · UD-Q4_K_XL", "quant_badge": "26B MoE Q4", "badge": "24 GB Ideal Default",
            "label": "[24 GB] Gemma 4 26B-A4B (MoE) UD-Q4_K_XL + MTP Q8", "tier": "24gb", "min_vram_gib": 20, "geom": "26b-a4b",
            "target": "target_26b_q4_k_xl", "drafter": "mtp_26b_q8", "mmproj": "mmproj_26b_bf16",
            "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "f16", "kv_v": "f16", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 26B-A4B UD-Q4_K_XL",
            "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
            "tagline": "Ideal 24 GB model: Gemma 4 26B-A4B MoE (4B active) in Dynamic 4-bit + MTP Q8 with full 256K context.",
            "why_choose": "Fits comfortably in 24 GB (RTX 4090 / 3090 / RX 7900 XTX) with tiny KV footprint, fast MoE decode, and high MTP acceptance.",
            "best_for": "Primary daily coding, chat, and long-context agents on 24 GB GPUs.",
            "tradeoff": "4-bit weights are slightly less precise than UD-Q6_K_XL.",
        },
        "gemma4-26b-a4b-iq3-16g": {
            "category": "official", "tone": "good", "short": "Gemma 4 26B-A4B IQ3",
            "title": "Gemma 4 26B-A4B · UD-IQ3_XXS", "quant_badge": "26B MoE IQ3", "badge": "16 GB MoE",
            "label": "[16 GB] Gemma 4 26B-A4B (MoE) UD-IQ3_XXS + MTP Q8", "tier": "16gb", "min_vram_gib": 14, "geom": "26b-a4b",
            "target": "target_26b_iq3_xxs", "drafter": "mtp_26b_q8", "mmproj": "mmproj_26b_bf16",
            "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 131072, "kv_k": "f16", "kv_v": "f16", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-coding", "variant": "Gemma 4 26B-A4B UD-IQ3_XXS",
            "quality_label": "Dynamic IQ3_XXS, quantized by unsloth",
            "tagline": "Compact 3-bit Gemma 4 26B-A4B MoE + MTP Q8 sized for 16 GB GPUs with long context.",
            "why_choose": "Brings the 26B MoE + tiny KV cache down to 10.6 GiB weights for 16 GB cards.",
            "best_for": "16 GB GPUs wanting the 26B Gemma 4 MoE with 128K context.",
            "tradeoff": "3-bit weights trade precision compared to 12B Q8_0.",
        },
        "gemma4-12b-q8-16g": {
            "category": "official", "tone": "accent", "short": "Gemma 4 12B Q8_0",
            "title": "Gemma 4 12B · Q8_0", "quant_badge": "12B Q8_0", "badge": "16 GB Precision",
            "label": "[16 GB] Gemma 4 12B Q8_0 + MTP Q8", "tier": "16gb", "min_vram_gib": 14, "geom": "12b",
            "target": "target_12b_q8_0", "drafter": "mtp_12b_q8", "mmproj": "mmproj_12b_bf16",
            "drafter_label": "Gemma 4 12B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 131072, "kv_k": "f16", "kv_v": "f16", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-balanced", "variant": "Gemma 4 12B Q8_0",
            "quality_label": "Q8_0, quantized by unsloth",
            "tagline": "Near-lossless 8-bit Gemma 4 12B + MTP Q8 with tiny KV footprint for 16 GB cards.",
            "why_choose": "Single global KV head gives tiny KV cost per token, fitting full 8-bit weights + 128K F16 KV cleanly in 16 GB.",
            "best_for": "High-precision general chat & writing on 16 GB GPUs.",
            "tradeoff": "Smaller model capacity than 26B-A4B or 31B.",
        },
        "gemma4-12b-q4xl-12g": {
            "category": "official", "tone": "accent", "short": "Gemma 4 12B Q4_K_XL",
            "title": "Gemma 4 12B · UD-Q4_K_XL", "quant_badge": "12B Q4_K_XL", "badge": "12 GB Ideal Default",
            "label": "[12 GB] Gemma 4 12B UD-Q4_K_XL + MTP Q8", "tier": "12gb", "min_vram_gib": 10, "geom": "12b",
            "target": "target_12b_q4_k_xl", "drafter": "mtp_12b_q8", "mmproj": "mmproj_12b_bf16",
            "drafter_label": "Gemma 4 12B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 131072, "kv_k": "f16", "kv_v": "f16", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-balanced", "variant": "Gemma 4 12B UD-Q4_K_XL",
            "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
            "tagline": "Ideal 12 GB model: 6.9 GiB weights + MTP Q8 with 128K+ F16 context on RTX 3080 Ti / 4070 / RX 6700 XT.",
            "why_choose": "Leaves generous VRAM headroom on 12 GB GPUs (and secondary GPUs) while keeping MTP speculative speed.",
            "best_for": "12 GB GPUs (RTX 3080 Ti, RTX 4070, RX 6700 XT) or a secondary GPU.",
            "tradeoff": "4-bit weights and 12B parameter budget.",
        },
        "gemma4-e4b-q8-12g": {
            "category": "official", "tone": "good", "short": "Gemma 4 E4B Q8_0",
            "title": "Gemma 4 E4B · Q8_0", "quant_badge": "E4B Q8_0", "badge": "8-10 GB Ideal Default",
            "label": "[8-12 GB] Gemma 4 E4B Q8_0 + MTP Q8", "tier": "8gb", "min_vram_gib": 7, "geom": "e4b",
            "target": "target_e4b_q8_0", "drafter": "mtp_e4b_q8", "mmproj": "mmproj_e4b_bf16",
            "drafter_label": "Gemma 4 E4B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 131072, "kv_k": "f16", "kv_v": "f16", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-fast", "variant": "Gemma 4 E4B Q8_0",
            "quality_label": "Q8_0, quantized by unsloth",
            "tagline": "Ideal 8–10 GB model: Gemma 4 E4B in 8-bit (~4.8 GiB VRAM because 2.8 GiB PLE stays in host RAM).",
            "why_choose": "Per-layer embeddings stay in system RAM, fitting 8-bit weights + MTP head + 131K context even on 8 GB GPUs.",
            "best_for": "8–10 GB GPUs, fast chat, and ultra-low-VRAM co-running.",
            "tradeoff": "Smallest Gemma 4 model; caps at 131K context.",
        },
        "artemis-v1.2-q5ks-32g": {
            "category": "finetune", "tone": "accent", "short": "Artemis v1.2 Q5_K_S",
            "title": "Artemis 31B v1.2 · Q5_K_S", "quant_badge": "ARTEMIS Q5", "badge": "Creative Fine-tune",
            "label": "[32 GB] Artemis 31B v1.2 Q5_K_S + Artemis MTP", "tier": "32gb", "min_vram_gib": 26, "geom": "31b",
            "target": "target_artemis_v12_q5_k_s", "drafter": "mtp_artemis_v12_q8", "mmproj": "mmproj_artemis_v12_f16",
            "drafter_label": "Artemis v1.2 MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Artemis 31B v1.2 Q5_K_S",
            "quality_label": "Q5_K_S with imatrix, quantized by bartowski",
            "tagline": "TheDrummer's Artemis v1.2 creative writing fine-tune of Gemma 4 31B with its dedicated MTP drafter.",
            "why_choose": "bartowski imatrix Q5_K_S paired with TheDrummer's custom-trained Artemis v1.2 MTP head.",
            "best_for": "Creative writing, role-play, and long prose sessions on 32 GB GPUs.",
            "tradeoff": "20.5 GiB weights; use Q4_K_M on 24 GB GPUs.",
        },
        "artemis-v1.2-q4km-24g": {
            "category": "finetune", "tone": "accent", "short": "Artemis v1.2 Q4_K_M",
            "title": "Artemis 31B v1.2 · Q4_K_M", "quant_badge": "ARTEMIS Q4", "badge": "24 GB Creative",
            "label": "[24-32 GB] Artemis 31B v1.2 Q4_K_M + Artemis MTP", "tier": "24gb", "min_vram_gib": 22, "geom": "31b",
            "target": "target_artemis_v12_q4_k_m", "drafter": "mtp_artemis_v12_q8", "mmproj": "mmproj_artemis_v12_f16",
            "drafter_label": "Artemis v1.2 MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Artemis 31B v1.2 Q4_K_M",
            "quality_label": "Q4_K_M with imatrix, quantized by bartowski",
            "tagline": "Artemis v1.2 in Q4_K_M with its MTP drafter, sized for 24 GB cards or ultra-long 32 GB sessions.",
            "why_choose": "2.3 GiB smaller than Q5_K_S while keeping the dedicated Artemis v1.2 MTP drafter.",
            "best_for": "Creative writing on 24 GB GPUs or 32 GB cards needing maximum context.",
            "tradeoff": "4-bit weights vs Q5_K_S.",
        },
        "sprinkle-vanilla-q6k-32g": {
            "category": "finetune", "tone": "good", "short": "Sprinkle Vanilla Q6_K",
            "title": "Sprinkle Vanilla 31B · Q6_K", "quant_badge": "SPRINKLE Q6", "badge": "Prose 6-Bit",
            "label": "[32 GB] Sprinkle Vanilla 31B Q6_K + MTP Q8", "tier": "32gb", "min_vram_gib": 28, "geom": "31b",
            "target": "target_sprinkle_q6_k", "drafter": "mtp_31b_q8", "mmproj": "mmproj_sprinkle_f16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 163840, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Sprinkle Vanilla 31B Q6_K",
            "quality_label": "Q6_K, quantized by mradermacher",
            "tagline": "Sprinkle Vanilla 31B prose & dialogue fine-tune in 6-bit with the official MTP drafter.",
            "why_choose": "High-precision 6-bit prose fine-tune; drafts cleanly with the official 31B MTP head.",
            "best_for": "Prose, editing, and natural dialogue on 32 GB cards.",
            "tradeoff": "23.5 GiB weights leave moderate KV headroom (IQ4_XS is 7.8 GiB smaller).",
        },
        "sprinkle-vanilla-iq4xs-24g": {
            "category": "finetune", "tone": "good", "short": "Sprinkle Vanilla IQ4",
            "title": "Sprinkle Vanilla 31B · IQ4_XS", "quant_badge": "SPRINKLE IQ4", "badge": "24 GB Prose",
            "label": "[24-32 GB] Sprinkle Vanilla 31B IQ4_XS + MTP Q8", "tier": "24gb", "min_vram_gib": 20, "geom": "31b",
            "target": "target_sprinkle_iq4_xs", "drafter": "mtp_31b_q8", "mmproj": "mmproj_sprinkle_f16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Sprinkle Vanilla 31B IQ4_XS",
            "quality_label": "IQ4_XS, quantized by mradermacher",
            "tagline": "Compact 15.7 GiB Sprinkle Vanilla 31B fine-tune with official MTP drafter for 24–32 GB GPUs.",
            "why_choose": "Fits comfortably on 24 GB cards and gives huge context room on 32 GB cards.",
            "best_for": "24 GB prose sessions or long-context 32 GB writing.",
            "tradeoff": "4-bit weights vs Q6_K.",
        },
        "heretic-31b-q5km-32g": {
            "category": "uncensored", "tone": "sub", "short": "Heretic 31B Q5_K_M",
            "title": "Gemma 4 31B Heretic · Q5_K_M", "quant_badge": "HERETIC 31B Q5", "badge": "Uncensored 31B",
            "label": "[32 GB] Gemma 4 31B Heretic Q5_K_M + MTP Q8", "tier": "32gb", "min_vram_gib": 26, "geom": "31b",
            "target": "target_heretic_31b_q5_k_m", "drafter": "mtp_31b_q8", "mmproj": "mmproj_31b_bf16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Gemma 4 31B Heretic Q5_K_M",
            "quality_label": "Q5_K_M, published by llmfan46",
            "tagline": "Abliterated Gemma 4 31B (llmfan46 Heretic) in Q5_K_M with official MTP drafter.",
            "why_choose": "Removes refusal directions without full retraining so official 31B MTP stays fast.",
            "best_for": "Unrestricted research and creative work on 32 GB GPUs.",
            "tradeoff": "20.3 GiB weights; use Q4_K_M on 24 GB cards.",
        },
        "heretic-31b-q4km-24g": {
            "category": "uncensored", "tone": "sub", "short": "Heretic 31B Q4_K_M",
            "title": "Gemma 4 31B Heretic · Q4_K_M", "quant_badge": "HERETIC 31B Q4", "badge": "24 GB Uncensored",
            "label": "[24-32 GB] Gemma 4 31B Heretic Q4_K_M + MTP Q8", "tier": "24gb", "min_vram_gib": 22, "geom": "31b",
            "target": "target_heretic_31b_q4_k_m", "drafter": "mtp_31b_q8", "mmproj": "mmproj_31b_bf16",
            "drafter_label": "Gemma 4 31B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "q8_0", "kv_v": "nvfp4", "batch_size": 2048, "ubatch_size": 512,
            "default_profile": "gemma4-creative", "variant": "Gemma 4 31B Heretic Q4_K_M",
            "quality_label": "Q4_K_M, published by llmfan46",
            "tagline": "Heretic 31B in Q4_K_M with official MTP drafter, sized for 24 GB GPUs.",
            "why_choose": "~3 GiB smaller than Q5_K_M with the same abliterated behavior.",
            "best_for": "24 GB cards or 32 GB cards needing very long context.",
            "tradeoff": "4-bit weights vs Q5_K_M.",
        },
        "heretic-26b-a4b-q6k-32g": {
            "category": "uncensored", "tone": "sub", "short": "Heretic 26B MoE Q6",
            "title": "Gemma 4 26B-A4B Heretic · Q6_K", "quant_badge": "HERETIC MoE Q6", "badge": "Uncensored MoE",
            "label": "[32 GB] Gemma 4 26B-A4B (MoE) Heretic Q6_K + MTP Q8", "tier": "32gb", "min_vram_gib": 26, "geom": "26b-a4b",
            "target": "target_heretic_26b_q6_k", "drafter": "mtp_26b_q8", "mmproj": "mmproj_26b_bf16",
            "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)", "spec_type": "ngram-mod,draft-mtp",
            "context": 262144, "kv_k": "f16", "kv_v": "f16", "batch_size": 4096, "ubatch_size": 1024,
            "default_profile": "gemma4-creative", "variant": "Gemma 4 26B-A4B Heretic Q6_K",
            "quality_label": "Q6_K, published by llmfan46",
            "tagline": "Abliterated Gemma 4 26B-A4B MoE in Q6_K with exact F16 KV and official MTP drafter.",
            "why_choose": "Fast 4B-active MoE with tiny KV cache and fewer refusals.",
            "best_for": "Fast unrestricted sessions with long context on 32 GB cards.",
            "tradeoff": "MoE architecture differs from dense 31B.",
        },
    }
    for k, entry in raw.items():
        entry["family"] = "gemma4"
        entry["engine"] = "llama_gemma"
        entry["api_model_id"] = "gemma-4"
        entry["max_slots"] = 4
        entry["bytes"] = GEMMA_ARTIFACTS[entry["target"]]["bytes"]
    return raw


def _inkling_models() -> dict[str, dict]:
    raw: dict[str, dict] = {
        "nvfp4-dflash2-32g": {
            "category": "standard", "tone": "accent", "short": "Inkling NVFP4",
            "title": "Inkling 2 Mini · NVFP4 Official", "quant_badge": "NVFP4", "badge": "32 GB Best Inkling",
            "label": "[32 GB] Inkling 2 Mini NVFP4 + DFlash2 Q8 (262K-1M)", "tier": "32gb", "min_vram_gib": 24,
            "blackwell_preferred": True, "target": "ink_target_nvfp4", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 (7 draft tokens · FP16 draft KV)", "spec_type": "draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "nvfp4", "kv_v": "nvfp4",
            "batch_size": 4096, "ubatch_size": 1024, "variant": "NVFP4 + DFlash2 Q8",
            "quality_label": "Near-Lossless (KLD 0.0029 · 97.6% BF16 match)",
            "tagline": "Official ggml-org NVFP4 experts + Q8_0 attention with DFlash2 Q8 — 270+ tok/s on RTX 5090.",
            "why_choose": "Preserves Thinking Machines' native NVFP4 routed experts with zero re-quantization loss and up to 524K–1M context.",
            "best_for": "Ultra-fast Inkling 2 Mini agentic coding on RTX 5090 (Blackwell).",
            "tradeoff": "Native FP4 targets Blackwell GPUs; non-Blackwell cards use UD-Q4_K_XL or IQ4_NL.",
        },
        "q8xl-dflash2-32g": {
            "category": "standard", "tone": "good", "short": "Inkling Q8_K_XL",
            "title": "Inkling 2 Mini · UD-Q8_K_XL", "quant_badge": "Q8_K_XL", "badge": "Max Precision",
            "label": "[32 GB] Inkling 2 Mini Q8_K_XL + DFlash2 BF16 (262K)", "tier": "32gb", "min_vram_gib": 28,
            "target": "ink_target_q8_k_xl", "drafter": "ink_dflash2_bf16",
            "drafter_label": "DFlash2 BF16 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-Q8_K_XL + DFlash2 BF16",
            "quality_label": "Reference 8-Bit + Unquantized BF16 Drafter",
            "tagline": "Full 8-bit dynamic weights paired with the unquantized BF16 DFlash2 reference drafter.",
            "why_choose": "Works identically on any 32 GB GPU with maximum numerical fidelity.",
            "best_for": "Hard refactors and comparing 4-bit against 8-bit reference on 32 GB GPUs.",
            "tradeoff": "~28.5 GiB VRAM at 262K; reads ~30% more weight bytes per token than 4-bit.",
        },
        "q4xl-dflash2-32g": {
            "category": "standard", "tone": "accent", "short": "Inkling Q4_K_XL",
            "title": "Inkling 2 Mini · UD-Q4_K_XL", "quant_badge": "Q4_K_XL", "badge": "Universal 4-Bit",
            "label": "[24-32 GB] Inkling 2 Mini Q4_K_XL + DFlash2 Q8 (262K)", "tier": "32gb", "min_vram_gib": 22,
            "target": "ink_target_q4_k_xl", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-Q4_K_XL + DFlash2 Q8",
            "quality_label": "High 4-Bit Dynamic (Unsloth selective precision)",
            "tagline": "Unsloth Dynamic 4-bit XL + DFlash2 Q8 + ngram-mod — proven fast across all 24–32 GB GPUs.",
            "why_choose": "Keeps sensitive attention & router layers at higher precision while compressing MoE experts to fast K-quant.",
            "best_for": "Universal high-speed Inkling coding on any 24–32 GB NVIDIA or AMD GPU.",
            "tradeoff": "Slightly higher KL divergence than native NVFP4 on Blackwell.",
        },
        "q4xl-dspark-32g": {
            "category": "standard", "tone": "accent", "short": "Inkling Q4 · DSpark",
            "title": "Inkling 2 Mini · Q4_K_XL + DSpark", "quant_badge": "DSpark", "badge": "Drafter A/B",
            "label": "[24-32 GB] Inkling 2 Mini Q4_K_XL + DSpark Q8 (262K)", "tier": "32gb", "min_vram_gib": 22,
            "target": "ink_target_q4_k_xl", "drafter": "ink_dspark_q8",
            "drafter_label": "DSpark Q8 + ngram-mod (5 draft tokens)", "spec_type": "ngram-mod,draft-dspark",
            "draft_n_max": 5, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-Q4_K_XL + DSpark Q8",
            "quality_label": "High 4-Bit Dynamic + Markov Drafter",
            "tagline": "Same UD-Q4_K_XL weights paired with the mainline DSpark Markov drafter for A/B speed testing.",
            "why_choose": "Tiny 504 MB Markov head with lower per-step latency; reuses UD-Q4_K_XL weights.",
            "best_for": "A/B benchmarking DSpark vs DFlash2 on 24–32 GB GPUs.",
            "tradeoff": "Usually accepts fewer tokens per round than DFlash2 on fresh code.",
        },
        "iq4xs-dflash2-24g": {
            "category": "standard", "tone": "good", "short": "Inkling IQ4_XS",
            "title": "Inkling 2 Mini · UD-IQ4_XS", "quant_badge": "IQ4_XS", "badge": "24 GB Inkling Best",
            "label": "[24 GB] Inkling 2 Mini IQ4_XS + DFlash2 Q8 (262K)", "tier": "24gb", "min_vram_gib": 20,
            "target": "ink_target_iq4_xs", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-IQ4_XS + DFlash2 Q8",
            "quality_label": "Strong 4-Bit Dynamic (compact experts)",
            "tagline": "Compact 15.7 GB 4-bit target so 24 GB GPUs keep full 262K context + DFlash2 Q8 without paging.",
            "why_choose": "Saves ~2 GB vs Q4_K_XL so 24 GB cards (RTX 4090/3090, RX 7900 XTX) keep full 262K in VRAM.",
            "best_for": "24 GB GPUs wanting Inkling 2 Mini 4-bit coding + full 262K repo context.",
            "tradeoff": "Slightly more compressed than Q4_K_XL / IQ4_NL.",
        },
        "iq4nl-dflash2-24g": {
            "category": "standard", "tone": "good", "short": "Inkling IQ4_NL",
            "title": "Inkling 2 Mini · IQ4_NL Official", "quant_badge": "IQ4_NL", "badge": "Official imatrix",
            "label": "[24 GB] Inkling 2 Mini IQ4_NL + DFlash2 Q8 (192K)", "tier": "24gb", "min_vram_gib": 22,
            "target": "ink_target_iq4_nl", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 196608, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "IQ4_NL + DFlash2 Q8",
            "quality_label": "Official imatrix (KLD 0.0095 · 95.5% match)",
            "tagline": "Official ggml-org imatrix-calibrated 4-bit experts with Q8_0 attention for non-Blackwell 24–32 GB GPUs.",
            "why_choose": "Calibrated by ggml-org with Q8_0 non-expert layers and F32 loop controllers.",
            "best_for": "RTX 4090 / 3090 / RX 7900 XTX users preferring official ggml-org imatrix weights.",
            "tradeoff": "Caps around ~192K on 24 GB (full 262K on 32 GB).",
        },
        "iq3-dflash2": {
            "category": "standard", "tone": "good", "short": "Inkling IQ3_XXS",
            "title": "Inkling 2 Mini · UD-IQ3_XXS", "quant_badge": "IQ3_XXS", "badge": "16 GB Ideal Default",
            "label": "[16 GB] Inkling 2 Mini IQ3_XXS + DFlash2 Q4 (64K)", "tier": "16gb", "min_vram_gib": 14,
            "target": "ink_target_iq3_xxs", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 65536, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-IQ3_XXS + DFlash2 Q4",
            "quality_label": "Balanced 3-Bit Dynamic (sensitive layers higher)",
            "tagline": "3-bit Inkling (11.7 GB) + 300 MB DFlash2 Q4: 100% VRAM on 16 GB cards, or 64K on 12 GB (RTX 4070 Ti) with 100% Loop Core on GPU.",
            "why_choose": "100% on-GPU on 16 GB cards (RX 6800 XT / RTX 4080 / 5080); on 12 GB cards (RTX 4070 Ti / 3080 Ti / 4070), looped-aware Prelude/Coda offload keeps all 12 Loop Core blocks (75% compute) 100% in VRAM.",
            "best_for": "Primary daily coding on 16 GB GPUs, or Max Precision 3-bit Inkling on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070).",
            "tradeoff": "3-bit expert compression vs 4-bit builds.",
        },
        "iq3-dflash2-q8": {
            "category": "standard", "tone": "good", "short": "Inkling IQ3 + Q8",
            "title": "Inkling 2 Mini · IQ3_XXS + Q8 Draft", "quant_badge": "IQ3 + Q8", "badge": "Higher Acceptance",
            "label": "[16 GB] Inkling 2 Mini IQ3_XXS + DFlash2 Q8 (48K)", "tier": "16gb", "min_vram_gib": 14,
            "target": "ink_target_iq3_xxs", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 49152, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-IQ3_XXS + DFlash2 Q8",
            "quality_label": "Balanced 3-Bit + Near-Lossless Q8 Drafter",
            "tagline": "Upgrades the 16 GB drafter to Q8_0 (+238 MB) for higher draft acceptance under 48K context.",
            "why_choose": "Better token prediction alignment on 16 GB GPUs when sessions stay under 48K.",
            "best_for": "Peak decode speed on 16 GB GPUs for 8K–48K sessions.",
            "tradeoff": "48K target context instead of 64K on 16 GB.",
        },
        "iq3-dspark": {
            "category": "standard", "tone": "accent", "short": "Inkling IQ3 · DSpark",
            "title": "Inkling 2 Mini · IQ3_XXS + DSpark", "quant_badge": "IQ3 + DSpark", "badge": "16 GB A/B",
            "label": "[16 GB] Inkling 2 Mini IQ3_XXS + DSpark Q8 (48K)", "tier": "16gb", "min_vram_gib": 14,
            "target": "ink_target_iq3_xxs", "drafter": "ink_dspark_q8",
            "drafter_label": "DSpark Q8 + ngram-mod (5 draft tokens)", "spec_type": "ngram-mod,draft-dspark",
            "draft_n_max": 5, "context": 49152, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-IQ3_XXS + DSpark",
            "quality_label": "Balanced 3-Bit + Markov Drafter",
            "tagline": "Swaps DFlash2 for mainline DSpark on 16 GB GPUs for Vulkan / ROCm A/B benchmarking.",
            "why_choose": "Reuses UD-IQ3_XXS if installed; tests low-overhead Markov drafting on Vulkan drivers.",
            "best_for": "Benchmarking DSpark vs DFlash2 on 16 GB AMD/NVIDIA cards.",
            "tradeoff": "Shorter max draft length (5 vs 7).",
        },
        "q3xl-ngram": {
            "category": "standard", "tone": "accent", "short": "Inkling Q3_K_XL",
            "title": "Inkling 2 Mini · UD-Q3_K_XL", "quant_badge": "Q3_K_XL", "badge": "Max 16 GB Quality",
            "label": "[16 GB] Inkling 2 Mini Q3_K_XL + ngram-mod (32K)", "tier": "16gb", "min_vram_gib": 15,
            "target": "ink_target_q3_k_xl", "drafter": None,
            "drafter_label": "ngram-mod only (0 MB extra VRAM)", "spec_type": "ngram-mod",
            "draft_n_max": 16, "context": 32768, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-Q3_K_XL + ngram",
            "quality_label": "Best 3-Bit Precision (13.6 GB XL quant)",
            "tagline": "Spends the 16 GB budget on highest-precision 3-bit XL weights + zero-VRAM ngram-mod.",
            "why_choose": "+2 GB weight precision vs IQ3_XXS while keeping fast edit drafting via ngram-mod.",
            "best_for": "16 GB users prioritizing maximum Inkling coding accuracy over greenfield speed.",
            "tradeoff": "32K context on 16 GB; no neural drafter.",
        },
        "q2xl-dflash2-12g": {
            "category": "standard", "tone": "good", "short": "Inkling Q2_K_XL",
            "title": "Inkling 2 Mini · UD-Q2_K_XL", "quant_badge": "Q2_K_XL", "badge": "12 GB Inkling",
            "label": "[12-16 GB] Inkling 2 Mini Q2_K_XL + DFlash2 Q4 (64-128K)", "tier": "12gb", "min_vram_gib": 11,
            "target": "ink_target_q2_k_xl", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 131072, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-Q2_K_XL + DFlash2 Q4",
            "quality_label": "Best 2-Bit Dynamic XL (attention kept higher)",
            "tagline": "9.1 GB 2-bit XL quant: 64K Allrounder on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070) with ~83–92% GPU & 100% Loop Core in VRAM, or 128K + Vision on 16 GB.",
            "why_choose": "Keeps attention above 2-bit while looped-aware Prelude offload preserves 100% of the 3× Loop Core + DFlash2 Q4 on GPU even with Windows desktop VRAM in use.",
            "best_for": "Allrounder Inkling 2 Mini on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070) or 128K + Vision on 16 GB GPUs.",
            "tradeoff": "2-bit MoE is weaker than 3-bit / 4-bit on complex reasoning.",
        },
        "iq2-128k-dflash2": {
            "category": "standard", "tone": "good", "short": "Inkling IQ2_XXS",
            "title": "Inkling 2 Mini · UD-IQ2_XXS", "quant_badge": "IQ2_XXS", "badge": "Smallest Inkling",
            "label": "[12-16 GB] Inkling 2 Mini IQ2_XXS + DFlash2 Q8 (128K)", "tier": "12gb", "min_vram_gib": 10,
            "target": "ink_target_iq2_xxs", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 131072, "kv_k": "q8_0", "kv_v": "q8_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "UD-IQ2_XXS + DFlash2 Q8",
            "quality_label": "Ultra-Compact 2-Bit (8.5 GB target)",
            "tagline": "Smallest verified Inkling checkpoint (8.5 GB): up to 100% VRAM at 64K or 256K Long Context on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070).",
            "why_choose": "Saves another 650 MB vs Q2_K_XL while keeping DFlash2 Q8 acceleration and 100% Loop Core residency on 12 GB GPUs.",
            "best_for": "Peak speed (64K) or Long Context (256K) Inkling on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070).",
            "tradeoff": "Most aggressive quantization in the Inkling catalog.",
        },
        # Cybersecurity
        "cyber-iq4nl-32g": {
            "category": "cybersecurity", "tone": "warn", "short": "Inkling Cyber IQ4",
            "title": "Inkling Cyber · IQ4_NL", "quant_badge": "CYBER IQ4", "badge": "Cybersecurity",
            "label": "[24-32 GB] Inkling Cyber IQ4_NL + DFlash2 Q8 (262K)", "tier": "32gb", "min_vram_gib": 22,
            "target": "ink_target_cyber_iq4_nl", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Cyber IQ4_NL + DFlash2 Q8",
            "quality_label": "4-Bit imatrix (99.9935% base weights intact)",
            "tagline": "Surgical 0.0065% weight edit for authorized security research, pentesting, and detection engineering.",
            "why_choose": "Modifies only 20/704 tensors so base coding sharpness and DFlash2 Q8 acceptance remain near stock.",
            "best_for": "Authorized pentesting, CTF, CVE analysis, and detection rules on 24–32 GB GPUs.",
            "tradeoff": "17.6 GB weights (~160–192K on 24 GB, full 262K on 32 GB).",
        },
        "cyber-iq3-16g": {
            "category": "cybersecurity", "tone": "warn", "short": "Inkling Cyber IQ3",
            "title": "Inkling Cyber · UD-IQ3_XXS", "quant_badge": "CYBER IQ3", "badge": "16 GB Cyber",
            "label": "[16 GB] Inkling Cyber IQ3_XXS + DFlash2 Q4 (64K)", "tier": "16gb", "min_vram_gib": 14,
            "target": "ink_target_cyber_iq3_xxs", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 65536, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Cyber UD-IQ3_XXS + DFlash2 Q4",
            "quality_label": "Balanced 3-Bit Dynamic (Cybersecurity)",
            "tagline": "11.6 GB 3-bit Cybersecurity Inkling + DFlash2 Q4 fitting 64K cleanly on 16 GB GPUs.",
            "why_choose": "Dynamic 3-bit Cybersecurity build staying 100% in VRAM on RX 6800 XT / RTX 4080.",
            "best_for": "Security auditing, CTF solving, and triage on 16 GB GPUs.",
            "tradeoff": "3-bit compression vs Cyber IQ4_NL.",
        },
        "cyber-q2xl-12g": {
            "category": "cybersecurity", "tone": "warn", "short": "Inkling Cyber Q2",
            "title": "Inkling Cyber · UD-Q2_K_XL", "quant_badge": "CYBER Q2", "badge": "12 GB Cyber",
            "label": "[12-16 GB] Inkling Cyber Q2_K_XL + DFlash2 Q4 (64-128K)", "tier": "12gb", "min_vram_gib": 11,
            "target": "ink_target_cyber_q2_k_xl", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 131072, "kv_k": "q4_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Cyber UD-Q2_K_XL + DFlash2 Q4",
            "quality_label": "Compact 2-Bit Dynamic XL (Cybersecurity)",
            "tagline": "Compact 9.1 GB Cybersecurity build for 12 GB GPUs or 128K log triage on 16 GB GPUs.",
            "why_choose": "Keeps attention layers high-precision while fitting DFlash2 Q4 inside 12 GB VRAM.",
            "best_for": "Security research on 12 GB GPUs or 128K log triage on 16 GB GPUs.",
            "tradeoff": "2-bit MoE compression.",
        },
        # Uncensored & Anti-Overthink
        "unbound-q4km-32g": {
            "category": "uncensored", "tone": "accent", "short": "Unbound v3.1 Q4",
            "title": "Inkling Unbound v3.1 · Q4_K_M", "quant_badge": "UNBOUND Q4", "badge": "Uncensored · Prime",
            "label": "[24-32 GB] Inkling Unbound v3.1 Q4_K_M + DFlash2 Q8 (262K)", "tier": "32gb", "min_vram_gib": 22,
            "target": "ink_target_unbound_q4_k_m", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Unbound v3.1 Q4_K_M + DFlash2 Q8",
            "quality_label": "Strong 4-Bit (Abliterated + Prime anti-overthink)",
            "tagline": "Uncensored Inkling v3.1 with the Prime add-on that curbs runaway thinking loops and acts faster.",
            "why_choose": "Combines conversation-aware abliteration with shorter reasoning traces + full DFlash2 Q8 speed.",
            "best_for": "Uncensored coding & research on 24–32 GB GPUs with snappier thinking.",
            "tradeoff": "17.8 GB weights (~160K on 24 GB, full 262K on 32 GB).",
        },
        "uncensored-q4k-32g": {
            "category": "uncensored", "tone": "sub", "short": "Uncensored AD-Q4",
            "title": "Inkling Uncensored · AD-Q4_K", "quant_badge": "UNCENS Q4", "badge": "Compact Uncensored",
            "label": "[24-32 GB] Inkling Uncensored AD-Q4_K + DFlash2 Q8 (262K)", "tier": "24gb", "min_vram_gib": 20,
            "target": "ink_target_uncensored_q4_k", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Uncensored AD-Q4_K + DFlash2 Q8",
            "quality_label": "High 4-Bit Adaptive Dynamic (AtomicChat)",
            "tagline": "Compact 16.5 GB Adaptive-Dynamic 4-bit uncensored Inkling — extra room for 262K–512K.",
            "why_choose": "Saves ~1.2 GB vs Q4_K_M while keeping full DFlash2 Q8 acceleration.",
            "best_for": "Uncensored daily coding on 24–32 GB GPUs with maximum 4-bit context.",
            "tradeoff": "Retains base Inkling thinking length (choose Unbound v3.1 for Prime anti-overthink).",
        },
        "unbound-q6k-32g": {
            "category": "uncensored", "tone": "good", "short": "Unbound v3.1 Q6",
            "title": "Inkling Unbound v3.1 · Q6_K", "quant_badge": "UNBOUND Q6", "badge": "Uncensored 6-Bit",
            "label": "[32 GB] Inkling Unbound v3.1 Q6_K + DFlash2 Q8 (262K)", "tier": "32gb", "min_vram_gib": 28,
            "target": "ink_target_unbound_q6_k", "drafter": "ink_dflash2_q8",
            "drafter_label": "DFlash2 Q8 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 262144, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Unbound v3.1 Q6_K + DFlash2 Q8",
            "quality_label": "Near-Lossless 6-Bit + Prime anti-overthink",
            "tagline": "Highest-precision uncensored Inkling build on 32 GB GPUs with Prime anti-overthink.",
            "why_choose": "Upgrades experts and attention to 6-bit (23.6 GB) with shorter reasoning chains.",
            "best_for": "Complex refactors and writing on 32 GB GPUs needing max uncensored precision.",
            "tradeoff": "~28.7 GiB total VRAM at 262K.",
        },
        "uncensored-iq3-16g": {
            "category": "uncensored", "tone": "sub", "short": "Uncensored IQ3",
            "title": "Inkling Uncensored · AD-IQ3_XXS", "quant_badge": "UNCENS IQ3", "badge": "16 GB Uncensored",
            "label": "[16 GB] Inkling Uncensored IQ3_XXS + DFlash2 Q4 (48K)", "tier": "16gb", "min_vram_gib": 14,
            "target": "ink_target_uncensored_iq3_xxs", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 49152, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Uncensored AD-IQ3_XXS + DFlash2 Q4",
            "quality_label": "Balanced 3-Bit Adaptive Dynamic (Uncensored)",
            "tagline": "12.7 GB uncensored 3-bit Inkling + DFlash2 Q4 staying 100% in VRAM on 16 GB GPUs.",
            "why_choose": "Full DFlash2 acceleration on 16 GB GPUs with ~40–48K context.",
            "best_for": "16 GB GPUs wanting uncensored Inkling with DFlash2 speed.",
            "tradeoff": "+1.0 GB vs stock IQ3_XXS.",
        },
        "unbound-iq3m-16g": {
            "category": "uncensored", "tone": "accent", "short": "Unbound v3.1 IQ3",
            "title": "Inkling Unbound v3.1 · IQ3_M", "quant_badge": "UNBOUND IQ3", "badge": "16 GB Prime",
            "label": "[16 GB] Inkling Unbound v3.1 IQ3_M + ngram-mod (48K)", "tier": "16gb", "min_vram_gib": 15,
            "target": "ink_target_unbound_iq3_m", "drafter": None,
            "drafter_label": "ngram-mod only (0 MB extra VRAM)", "spec_type": "ngram-mod",
            "draft_n_max": 16, "context": 49152, "kv_k": "q8_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Unbound v3.1 IQ3_M + ngram",
            "quality_label": "Higher 3-Bit IQ3_M + Prime anti-overthink",
            "tagline": "Higher-precision 13.3 GB Unbound v3.1 for 16 GB GPUs with zero-VRAM ngram-mod.",
            "why_choose": "Better 3-bit precision plus shorter Prime thinking traces in 16 GB VRAM.",
            "best_for": "16 GB GPUs wanting max 3-bit uncensored precision and concise reasoning.",
            "tradeoff": "Uses ngram-mod instead of DFlash2 to stay in 16 GB.",
        },
        "uncensored-iq2-12g": {
            "category": "uncensored", "tone": "sub", "short": "Uncensored IQ2",
            "title": "Inkling Uncensored · AD-IQ2_M", "quant_badge": "UNCENS IQ2", "badge": "12 GB Uncensored",
            "label": "[12-16 GB] Inkling Uncensored AD-IQ2_M + DFlash2 Q4 (64-128K)", "tier": "12gb", "min_vram_gib": 10,
            "target": "ink_target_uncensored_iq2_m", "drafter": "ink_dflash2_q4",
            "drafter_label": "DFlash2 Q4 + ngram-mod (7 draft tokens)", "spec_type": "ngram-mod,draft-dflash2",
            "draft_n_max": 7, "context": 131072, "kv_k": "q4_0", "kv_v": "q4_0",
            "batch_size": 2048, "ubatch_size": 512, "variant": "Uncensored AD-IQ2_M + DFlash2 Q4",
            "quality_label": "Compact 2-Bit Adaptive Dynamic (Uncensored)",
            "tagline": "Compact 8.7 GB uncensored Inkling + DFlash2 Q4 for 12 GB GPUs or 128K on 16 GB.",
            "why_choose": "Leaves ample VRAM on 12 GB cards for DFlash2 Q4 + 48–64K context.",
            "best_for": "Uncensored local inference on 12 GB GPUs.",
            "tradeoff": "2-bit quantization loses sharpness vs 3/4-bit.",
        },
    }
    for k, entry in raw.items():
        entry["family"] = "inkling"
        entry["engine"] = "llama_inkling"
        entry["api_model_id"] = "inkling-2-mini"
        entry["mmproj"] = "ink_mmproj_f16"
        entry["max_slots"] = 4
        entry["bytes"] = INKLING_ARTIFACTS[entry["target"]]["bytes"]
    return raw


def _glm5_models() -> dict[str, dict]:
    return {
        basalt_engine.KEY_GLM_FLASH_NVFP4: {
            "family": "glm5",
            "engine": "basalt",
            "category": "official",
            "tone": "accent",
            "short": "GLM-5.3 Flash NVFP4",
            "title": "GLM-5.3 Flash 320B A18B · Basalt NVFP4",
            "quant_badge": "BASALT NVFP4",
            "badge": "Official · RTX 5090 + 192 GB RAM",
            "label": "[32 GB Blackwell + 192+ GB RAM] GLM-5.3 Flash Basalt NVFP4 (original Z.ai model, NVIDIA NVFP4 experts)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 192,
            "api_model_id": "glm-5.3-flash",
            "context": 1_048_576,
            "max_slots": 1,
            "bytes": basalt_engine.GLM_FLASH_SIZE,
            "vram_gib": 28.0,
            "variant": "Z.ai GLM-5.3-Flash NVFP4",
            "quality_label": "NVIDIA ModelOpt NVFP4 experts + Q8_0/F32 dense · 91.5% top-1 agreement with BF16",
            "tagline": (
                "Z.ai's original GLM-5.3-Flash (320B MoE, 18B active) on Basalt: dense layers and the most used experts "
                "in VRAM, 159.5 GiB of routed experts in host RAM."
            ),
            "why_choose": (
                "The unmodified model for coding, reasoning and tool use, as a ready-made download. "
                "About 12-17 tok/s on an RTX 5090 with 256 GB RAM."
            ),
            "best_for": "RTX 5090 workstations with 192-256 GB host RAM.",
            "tradeoff": (
                "182.6 GB download. Needs about 168 GiB of free RAM, otherwise experts move to SSD and decode drops to "
                "about 3 tok/s. One slot, text only."
            ),
        },
        "glm-steam-320b-nvfp4": {
            "family": "glm5",
            "engine": "basalt",
            "category": "finetune",
            "tone": "good",
            "short": "GLM-Steam 320B NVFP4",
            "title": "GLM-Steam 320B A18B v2 · Basalt NVFP4",
            "quant_badge": "BASALT NVFP4",
            "badge": "320B MoE · RTX 5090 + 256 GB RAM",
            "label": "[32 GB Blackwell + 192+ GB RAM] GLM-Steam 320B A18B v2 Basalt NVFP4 (calibrated, Q5_K/Q6_K dense + MTP)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 192,
            "api_model_id": "glm-steam-320b-a18b-v2",
            "context": 1_048_576,
            "max_slots": 1,
            "bytes": basalt_engine.GLM_STEAM_EST_SIZE,
            "vram_gib": 28.0,
            "variant": "TheDrummer GLM-Steam-320B-A18B-v2 NVFP4",
            "quality_label": "Calibrated NVFP4 experts (cgg507 v2a) + Q5_K/Q6_K dense + blk.45 MTP · Basalt",
            "tagline": (
                "TheDrummer's GLM-Steam-320B-A18B-v2 (GLM-5.3-Flash fine-tune) running natively on Basalt: "
                "~6.0 GiB Q5_K/Q6_K dense/KDA/MLA layers + copies-only hot NVFP4 VRAM cache + optional blk.45 MTP drafter, "
                "159.5 GiB routed experts in host RAM."
            ),
            "why_choose": (
                "Full 320B MoE (18B active) creative writing, dark fiction, reasoning & coding with zero refusals and "
                "near-BF16 fidelity (cos ~0.996 vs FP8) at ~19.2–20.8 tok/s exact Top-8 decode on a single RTX 5090 + 256 GB RAM."
            ),
            "best_for": "RTX 5090 workstations with 192–256 GB host RAM wanting flagship 320B Steam prose, reasoning, and coding locally.",
            "tradeoff": "Requires ~170 GiB disk + ~168 GiB free host RAM for routed experts; 1 slot only (KDA recurrent state).",
        },
        "glm-steam-320b-exl3": {
            "family": "glm5",
            "engine": "basalt",
            "category": "finetune",
            "tone": "good",
            "short": "GLM-Steam 320B EXL3 3.14bpw",
            "title": "GLM-Steam 320B A18B v2 · Basalt EXL3 3.14bpw",
            "quant_badge": "BASALT EXL3",
            "badge": "320B MoE · RTX 5090 + 128 GB RAM",
            "label": "[32 GB Blackwell + 128+ GB RAM] GLM-Steam 320B A18B v2 Basalt EXL3 3.14bpw (107.6 GiB experts, Q5_K/Q6_K dense + MTP)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 128,
            "api_model_id": "glm-steam-320b-a18b-v2-exl3",
            "context": 1_048_576,
            "max_slots": 1,
            "bytes": basalt_engine.GLM_STEAM_EXL3_EST_SIZE,
            "vram_gib": 28.0,
            "variant": "MikeRoz GLM-Steam-320B-A18B-v2 EXL3 3.14bpw-h6-sc",
            "quality_label": "EXL3 3.14bpw routed experts (2/3/4 bpw per-layer) + Q5_K/Q6_K dense + blk.45 MTP · Basalt 0.9.0",
            "tagline": (
                "TheDrummer's GLM-Steam-320B-A18B-v2 spliced with EXL3 3.14bpw routed experts (107.6 GiB total — fits under "
                "Windows WDDM's 50% pin cap on 256 GB RAM), plus ~6.6 GiB Q5_K/Q6_K dense/KDA/MLA layers and blk.45 MTP (--spec 3). "
                "Uses AVX2 CPU EXL3 kernels (plus optional 2nd-GPU peer offload on Basalt 0.9.0-loop2+)."
            ),
            "why_choose": (
                "~33% smaller expert footprint than NVFP4 (107.6 vs 159.5 GiB) for noticeably faster RAM-bound decode and "
                "full host-VMM pinning on 256 GB Windows systems, while keeping Q5_K/Q6_K dense layers and NVFP4 MTP intact."
            ),
            "best_for": "RTX 5090 workstations with 128–256 GB RAM prioritizing decode throughput or staying under Windows' pin cap.",
            "tradeoff": "Requires Basalt 0.9.0-loop1+ (0.9.0-loop2+ for 2nd-GPU peer offload & CUDA graphs), slightly lower quant precision than NVFP4, 1 slot only.",
        },
        "glm-steam-320b-exl3-hybrid": {
            "family": "glm5",
            "engine": "basalt",
            "category": "finetune",
            "tone": "good",
            "short": "GLM-Steam 320B EXL3 Hybrid",
            "title": "GLM-Steam 320B A18B v2 · Basalt EXL3 Hybrid 3.14/2.0",
            "quant_badge": "EXL3 HYBRID",
            "badge": "320B MoE · 2.30 bpw · 96+ GB RAM",
            "label": "[32 GB Blackwell + 96+ GB RAM] GLM-Steam 320B A18B v2 Basalt EXL3 Hybrid 3.14/2.0 (81.9 GiB experts, hot-84 v8 + MTP)",
            "tier": "32gb",
            "min_vram_gib": 28,
            "blackwell_required": True,
            "recommended_ram_gib": 96,
            "api_model_id": "glm-steam-320b-a18b-v2-exl3-hybrid",
            "context": 1_048_576,
            "max_slots": 1,
            "bytes": basalt_engine.GLM_STEAM_EXL3_HYBRID_SIZE,
            "vram_gib": 28.0,
            "variant": "EXL3 v8 Hybrid 3.14/2.0 bpw (hot-84, avg 2.299 bpw)",
            "quality_label": "EXL3 v8 per-expert hybrid (top 84/288 at 3–4 bpw, cold at 2.0 bpw) + Q5_K/Q6_K dense + blk.45 MTP · Basalt 0.9.0-loop2+",
            "tagline": (
                "Per-expert EXL3 v8 splice keeping the top 84 of 288 hottest experts per layer at 3–4 bpw (from 3.14bpw) and "
                "cold experts at 2.0 bpw (81.9 GiB experts, 92.3 GiB total, avg 2.299 bpw). Cuts 25.7 GiB off 3.14bpw for "
                "faster RAM-bound decode and higher GPU/peer expert residency on Basalt 0.9.0-loop2+."
            ),
            "why_choose": (
                "Smallest high-hit-rate GLM-Steam 320B pack (92.3 vs 118.0 GiB EXL3 3.14bpw / 170.1 GiB NVFP4), keeping hot "
                "experts at full 3–4 bpw and supporting CUDA graphs, 512 MiB reserve, and Ampere/Ada 2nd-GPU peer offload."
            ),
            "best_for": "RTX 5090 (solo or dual-GPU peer) workstations with 96–256 GB RAM maximizing GLM-5.3 decode throughput.",
            "tradeoff": "Requires Basalt 0.9.0-loop2+ (# experts v8 loader); locally spliced via splice_glm5_exl3_v8.py; cold experts drop to 2.0 bpw; 1 slot only.",
        },
    }


def _strata_muse_models() -> dict[str, dict]:
    models = {}
    for suffix, target, quant, tier in (
        ("iq2xs", "glimmer_iq2xs", "GSQ-RCO IQ2_XS", 12),
        ("iq2s", "glimmer_iq2s", "GSQ-RCO IQ2_S", 12),
        ("iq3xxs", "glimmer_iq3xxs", "GSQ-RCO IQ3_XXS", 12),
        ("iq3s", "glimmer_iq3s", "GSQ-RCO IQ3_S", 16),
        ("atomic-iq2xxs", "muse_target_unc_gsq_iq2", "GSQ-RCO IQ2_XXS_S", 10),
        ("atomic-iq2", "muse_target_unc_rco_iq2", "RCO IQ2_XXS_RL", 12),
        ("atomic-iq3", "muse_target_unc_iq3", "RCO IQ3_S_RCO", 12),
        ("atomic-iq3xxs", "glimmer_atomic_iq3xxs", "IQ3_XXS", 12),
        ("atomic-iq3s", "glimmer_atomic_iq3s", "IQ3_S", 16),
        ("atomic-iq4xs", "glimmer_atomic_iq4xs", "IQ4_XS", 16),
        ("atomic-q4km", "muse_target_unc_q4km", "Q4_K_M", 24),
    ):
        atomic = suffix.startswith("atomic-")
        name = "AtomicChat Uncensored" if atomic else "ISTA-DASLab"
        size = MUSE_ARTIFACTS[target]["bytes"]
        models["muse-glimmer-strata-" + suffix] = {
            "family": "muse", "engine": "strata", "api_model_id": "muse-glimmer-1.5",
            "target": target, "geom": "muse-glimmer-1.5", "bytes": size,
            "drafter": "glimmer_drafter", "mmproj": "glimmer_mmproj", "spec_type": "dflash2",
            "drafter_label": "DFlash-2 Q4_K (1.65 GB, subject to VRAM)",
            "context": 131_072, "max_slots": 4, "tier": f"{tier}gb", "min_vram_gib": tier - 1,
            "category": "uncensored" if atomic else "standard", "tone": "sub" if atomic else "good",
            "short": f"Strata {'AtomicChat' if atomic else 'Muse'} {quant}",
            "title": f"Muse Glimmer 1.5 30B · {name} {quant} (Strata)",
            "badge": f"{tier} GB · Strata", "quant_badge": quant,
            "label": f"[{tier} GB] Muse Glimmer 1.5 {name} {quant} on Strata",
            "variant": f"{name} {quant}", "quality_label": f"{name} {quant} · {size / 1e9:.2f} GB",
            "tagline": "Native Strata Glimmer with optional DFlash-2 and Vision.",
            "why_choose": "Loads the GGUF directly on CUDA or AMD HIP without converting the weights.",
            "best_for": f"{tier} GB GPUs with a single chat slot.",
            "tradeoff": "CPU offload can slow down long prompts when VRAM is tight.",
        }
    return models


def _muse_models() -> dict[str, dict]:
    basalt_models: dict[str, dict] = {
        basalt_engine.KEY_MUSE_OFFICIAL: {
            "family": "muse",
            "engine": "basalt",
            "category": "official",
            "tone": "accent",
            "short": "Muse 1.5 Basalt NVFP4",
            "title": "Muse Glimmer 1.5 30B · Official Basalt NVFP4",
            "quant_badge": "BASALT NVFP4",
            "badge": "Official · 1M · DFlash-2",
            "label": "[16-32 GB Blackwell] Muse Glimmer 1.5 30B Official Basalt NVFP4 (DFlash-2, Vision/Video, 1M)",
            "tier": "24gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 16,
            "api_model_id": "muse-glimmer-1.5-30b-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MUSE_PACK_EST_SIZE,
            "vram_gib": 18.0,
            "variant": "Meta Official Muse Glimmer 1.5 30B NVFP4 + DFlash-2",
            "quality_label": "Bit-exact Meta QAD NVFP4 (KLD 0.0493 · 93.1% Top-1) + DFlash-2 · Basalt 0.10.0",
            "tagline": (
                "Meta's official Muse Glimmer 1.5 30B NVFP4 + DFlash-2 on native Basalt 0.10.0: 52-layer dense "
                "coder & agent (~18.5 GiB text + DFlash-2 on GPU, 1.7 GiB vision/video staged in host RAM), "
                "1M context with NVFP4/INT8/FP8/FP16 KV, and up to 292–999 tok/s on RTX 5090."
            ),
            "why_choose": (
                "Preserves Meta's QAD NVFP4 release bit-for-bit with A16 decode and W4A4 FP4 tensor-core prefill "
                "(10.3K tok/s pp16k, 292 conv / 999 struct / 199 prose tok/s on RTX 5090). Compact 3.7 KiB/pos NVFP4 "
                "(or 6.9 KiB/pos INT8) KV fits a full 1M context on a single 32 GB RTX 5090 with multi-slot batching & dynamic image/video."
            ),
            "best_for": "RTX 50-series Blackwell GPUs (16–32 GB) wanting official Meta Muse Glimmer 1.5 speed, vision/video & 1M agentic coding.",
            "tradeoff": "Requires Basalt 0.10.0+ (auto-installed on Setup/Load) and a Blackwell GPU; converts locally from Meta's NVFP4 HF release.",
        },
        basalt_engine.KEY_MUSE_UNCENSORED: {
            "family": "muse",
            "engine": "basalt",
            "category": "uncensored",
            "tone": "sub",
            "short": "Muse 1.5 Uncensored NVFP4",
            "title": "Muse Glimmer 1.5 30B · Bzzimmy Uncensored (Basalt NVFP4)",
            "quant_badge": "UNCENSORED NVFP4",
            "badge": "Basalt NVFP4 · 4% Refusal",
            "label": "[16-32 GB Blackwell] Muse Glimmer 1.5 Bzzimmy Uncensored Basalt NVFP4 (DFlash-2, 1M)",
            "tier": "24gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 16,
            "api_model_id": "muse-glimmer-1.5-30b-uncensored-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MUSE_PACK_EST_SIZE,
            "vram_gib": 18.0,
            "variant": "Bzzimmy Surgical NVFP4 Uncensored + Meta DFlash-2",
            "quality_label": "Surgical 104-layer NVFP4 abliteration (KLD 0.087 · MMLU 90.0%) · Basalt 0.10.0",
            "tagline": (
                "Surgical NVFP4 abliteration of Meta's official Muse Glimmer 1.5 30B NVFP4: edits only the 104 "
                "attn/MLP output matrices (all other 2,466 tensors + vision tower untouched), dropping JailbreakBench "
                "refusals from 93% to 4% while preserving MMLU 90.0% / GSM8K 98.0% and Meta's DFlash-2 drafter."
            ),
            "why_choose": (
                "Native Blackwell NVFP4 + DFlash-2 speed (267–918 tok/s) with minimal benign drift (KLD 0.087), "
                "full vision/video & 1M context — ideal for unrestricted research, creative work, and authorized red-team auditing."
            ),
            "best_for": "RTX 50-series Blackwell GPUs wanting fast, low-drift uncensored Muse Glimmer 1.5 on native Basalt 0.10.0.",
            "tradeoff": "Requires Basalt 0.10.0+ and Blackwell GPU; shares shard 5, tokenizer & DFlash-2 zero-copy with Official.",
        },
        basalt_engine.KEY_MUSE_OPENUNCENSORED: {
            "family": "muse",
            "engine": "basalt",
            "category": "uncensored",
            "tone": "sub",
            "short": "Muse 1.5 OpenUncensored NVFP4",
            "title": "Muse Glimmer 1.5 30B · OpenUncensored (Basalt NVFP4)",
            "quant_badge": "OPENUNC NVFP4",
            "badge": "Basalt NVFP4 · Constrained",
            "label": "[16-32 GB Blackwell] Muse Glimmer 1.5 OpenUncensored NVFP4 (melkorvp, DFlash-2, 1M)",
            "tier": "24gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 16,
            "api_model_id": "muse-glimmer-1.5-30b-openuncensored-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MUSE_PACK_EST_SIZE,
            "vram_gib": 18.0,
            "variant": "OpenUncensored NVFP4 (melkorvp constrained rounding) + Meta DFlash-2",
            "quality_label": "OpenUncensored 1.5 + v-constrained NVFP4 rounding + DFlash-2 · Basalt 0.10.0",
            "tagline": (
                "ModelOpt NVFP4 build of OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored (melkorvp) with "
                "v-projection-constrained coordinate-descent rounding on the 104 edited matrices so 4-bit rounding "
                "never re-introduces refusal directions, plus full Meta DFlash-2 and vision/video on Basalt 0.10.0."
            ),
            "why_choose": (
                "Brings the #1 community OpenUncensored 1.5 directional-ablation edit (99% -> 5% refusals, identical MMLU) "
                "directly to native Basalt 0.10.0 NVFP4 with full 1M context for deep security/code auditing & unrestricted agents."
            ),
            "best_for": "RTX 50-series Blackwell GPUs for authorized security research, CTF/red-team code auditing & uncensored agents.",
            "tradeoff": "Requires Basalt 0.10.0+ and Blackwell GPU; shares tokenizer & Meta DFlash-2 zero-copy with Official.",
        },
        basalt_engine.KEY_MUSE_ABLITERATED: {
            "family": "muse",
            "engine": "basalt",
            "category": "uncensored",
            "tone": "sub",
            "short": "Muse 1.5 Abliterated NVFP4",
            "title": "Muse Glimmer 1.5 30B · Oblique Abliterated (Basalt NVFP4)",
            "quant_badge": "OBLIQUE NVFP4",
            "badge": "Basalt NVFP4 · 4/5 Shared",
            "label": "[16-32 GB Blackwell] Muse Glimmer 1.5 Oblique Abliterated Basalt NVFP4 (4.4 GB diff)",
            "tier": "24gb",
            "min_vram_gib": 15,
            "blackwell_required": True,
            "recommended_ram_gib": 16,
            "api_model_id": "muse-glimmer-1.5-30b-abliterated-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MUSE_PACK_EST_SIZE,
            "vram_gib": 18.0,
            "variant": "Satellitedown Oblique-Ablated NVFP4 + Meta DFlash-2",
            "quality_label": "Oblique NVFP4 ablation (shards 2–5 byte-identical to Meta Official) · Basalt 0.10.0",
            "tagline": (
                "Lightweight oblique-ablation NVFP4 checkpoint (satellitedown) modifying only shard 1 while keeping "
                "shards 2–5, vision tower, and Meta's DFlash-2 drafter 100% byte-identical to Official Meta NVFP4."
            ),
            "why_choose": (
                "Zero-copy reuses 4 of 5 shards + tokenizer + DFlash-2 if Official Meta NVFP4 is already downloaded "
                "(only ~4.45 GB extra download to build a native Basalt 0.10.0 abliterated pack)."
            ),
            "best_for": "Blackwell users who already have Official NVFP4 and want a fast-download abliterated Basalt variant.",
            "tradeoff": "Requires Basalt 0.10.0+ and Blackwell GPU; edits fewer layers than Bzzimmy/OpenUncensored.",
        },
    }

    basalt_models[basalt_engine.KEY_MUSE_ATOMIC] = {
        **basalt_models[basalt_engine.KEY_MUSE_UNCENSORED],
        "short": "Muse 1.5 AtomicChat NVFP4",
        "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored (Basalt NVFP4)",
        "quant_badge": "ATOMIC NVFP4",
        "badge": "Basalt NVFP4 · 105 matrices",
        "label": "[16-32 GB Blackwell] Muse Glimmer 1.5 AtomicChat Uncensored Basalt NVFP4 (DFlash-2, 1M)",
        "api_model_id": "muse-glimmer-1.5-30b-atomic-uncensored-basalt",
        "variant": "Meta NVFP4 + AtomicChat refusal ablation + Meta DFlash-2",
        "quality_label": "Meta's NVFP4 with 105 matrices requantized from AtomicChat Q8_0",
        "tagline": (
            "AtomicChat's refusal ablation on Meta's official NVFP4 pack. Only the 105 edited matrices are replaced, "
            "so every other weight, the vision tower and DFlash-2 stay bit-identical to the official release."
        ),
        "why_choose": (
            "The most downloaded uncensored Muse Glimmer 1.5 edit at native Blackwell NVFP4 speed. The upstream Q4_K_M "
            "refused 0 of 81 English test prompts and kept its MMLU score."
        ),
        "best_for": "RTX 50-series Blackwell GPUs that should run the AtomicChat edit on Basalt instead of llama.cpp.",
        "tradeoff": (
            "Converted locally from a 29.6 GB Q8_0 download plus the official pack. Allow about 90 GB disk space for a "
            "fresh setup or 50 GB with the official pack."
        ),
    }

    basalt_models[basalt_engine.KEY_MUSE_AMUSE_GLUMMER] = {
        **basalt_models[basalt_engine.KEY_MUSE_OFFICIAL],
        "category": "finetune",
        "tone": "accent",
        "short": "Amuse Glummer 30B v1",
        "title": "TheDrummer Amuse Glummer 30B v1 · Basalt NVFP4",
        "quant_badge": "AMUSE NVFP4",
        "badge": "Creative Fine-Tune · Direct Pack",
        "label": "[16-32 GB Blackwell] TheDrummer Amuse Glummer 30B v1 Basalt NVFP4 (DFlash-2, Vision, 1M)",
        "api_model_id": "amuse-glummer-30b-v1-basalt",
        "bytes": basalt_engine.MUSE_AMUSE_GLUMMER_SIZE,
        "variant": "TheDrummer Amuse Glummer 30B v1 (waldie ModelOpt NVFP4 + Meta DFlash-2)",
        "quality_label": "Calibrated ModelOpt NVFP4 from BF16 + Meta DFlash-2 & Vision · Basalt 0.10.0",
        "tagline": (
            "TheDrummer's creative-writing fine-tune of Muse Glimmer 1.5 30B (formerly Betta 30B v1e) as a "
            "ready-made 19.3 GB Basalt NVFP4 pack with Meta DFlash-2, Vision/Video, and medium-effort chat template."
        ),
        "why_choose": (
            "Direct single-file ModelOpt NVFP4 pack calibrated from TheDrummer's BF16 weights with untouched Meta "
            "embeddings, lm_head, vision tower and DFlash-2 — no local 90 GB conversion required."
        ),
        "best_for": "Creative writing, storywriting, prose, and character adherence on 16–32 GB RTX 50-series Blackwell GPUs.",
        "tradeoff": (
            "Requires Basalt 0.10.0+ and a Blackwell GPU. Prefer medium reasoning effort; xhigh and multi-turn tool "
            "calling are less stable than stock Muse Glimmer 1.5."
        ),
    }

    gguf_raw: dict[str, dict] = {
        "muse-glimmer-official-q4": {
            "category": "official", "tone": "accent", "short": "Muse 1.5 Official Q4",
            "title": "Muse Glimmer 1.5 30B · Official INT4-Q4_K", "quant_badge": "OFFICIAL Q4_K",
            "badge": "24-32 GB Official GGUF",
            "label": "[24-32 GB] Muse Glimmer 1.5 30B Official INT4-Q4_K + DFlash-2 (1M ctx)",
            "tier": "24gb", "min_vram_gib": 20, "geom": "muse-glimmer-1.5",
            "target": "muse_target_official_q4", "drafter": "muse_dflash_q4k", "mmproj": "muse_mmproj_int4",
            "drafter_label": "Meta DFlash-2 INT4-Q4_K (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Meta Official INT4-Q4_K + DFlash-2",
            "quality_label": "Official Meta QAD INT4-Q4_K GGUF (15.7 GB)",
            "tagline": "Meta's official QAD-trained INT4-Q4_K GGUF with official DFlash-2 drafter & INT4 vision projector on llama.cpp.",
            "why_choose": "Official Meta quantization runs on any 24–32 GB NVIDIA CUDA or AMD Vulkan/ROCm GPU with tiny 13 KiB/pos FP16 KV and full DFlash-2 acceleration.",
            "best_for": "Non-Blackwell 24–32 GB GPUs (RTX 4090 / 3090 / RX 7900 XTX / R9700) or running Muse Glimmer 1.5 right away via llama.cpp.",
            "tradeoff": "On RTX 50-series Blackwell, Basalt 0.10.0 NVFP4 is faster with native W4A4 prefill.",
        },
        "muse-glimmer-q6xl": {
            "category": "standard", "tone": "good", "short": "Muse 1.5 Q6_K_XL",
            "title": "Muse Glimmer 1.5 30B · Unsloth UD-Q6_K_XL", "quant_badge": "6-BIT Q6_K_XL",
            "badge": "32 GB Max Precision",
            "label": "[32 GB] Muse Glimmer 1.5 30B UD-Q6_K_XL + DFlash-2 Q8",
            "tier": "32gb", "min_vram_gib": 28, "geom": "muse-glimmer-1.5",
            "target": "muse_target_q6_k_xl", "drafter": "muse_dflash_q8", "mmproj": "muse_mmproj_q8",
            "drafter_label": "Unsloth DFlash-2 Q8_0 (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Unsloth UD-Q6_K_XL + DFlash-2 Q8_0",
            "quality_label": "Near-Lossless 6-Bit Dynamic XL (26.2 GB)",
            "tagline": "Highest-precision single-GPU 6-bit Dynamic XL build of Muse Glimmer 1.5 with Q8_0 DFlash-2 & Q8_0 vision.",
            "why_choose": "Tiny 13-layer global KV footprint lets 26.2 GB 6-bit weights + Q8_0 KV fit comfortably on 32 GB GPUs (RTX 5090 / R9700 / 2-GPU split).",
            "best_for": "32 GB GPUs demanding maximum 6-bit numerical fidelity on coding, math, and long-context reasoning.",
            "tradeoff": "Reads ~60% more weight bytes/token than 4-bit; drops drafter or splits across 2 GPUs if VRAM is tight.",
        },
        "muse-glimmer-fast-iq3": {
            "category": "standard", "tone": "good", "short": "Muse 1.5 Fast IQ3",
            "title": "Muse Glimmer 1.5 30B · Fast KLDQ-v4 IQ3_XXS", "quant_badge": "FAST IQ3_XXS",
            "badge": "16 GB Fast · Hessian MCKP",
            "label": "[16-32 GB] Muse Glimmer 1.5 Fast KLDQ-v4 IQ3_XXS + DFlash-2 Q4",
            "tier": "16gb", "min_vram_gib": 14, "geom": "muse-glimmer-1.5",
            "target": "muse_target_kldq_iq3", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · 16 draft tokens)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "KLDQ-v4 MCKP IQ3_XXS + DFlash-2 Q4_0",
            "quality_label": "Hessian MCKP Mixed-Precision 3-Bit (11.2 GB)",
            "tagline": "Ultra-fast 11.2 GB Hessian/MCKP mixed-precision 3-bit Muse Glimmer 1.5 paired with compact 1.57 GB DFlash-2 Q4_0.",
            "why_choose": "Per-tensor KLD optimization keeps sensitive layers sharp while slashing weight bandwidth ~30% vs Q4_K — fits 100% in 16 GB GPUs (RTX 5070 Ti / 4080 / RX 9070 XT) with huge context.",
            "best_for": "16 GB GPUs and speed-first llama.cpp runs across NVIDIA CUDA & AMD Vulkan/ROCm.",
            "tradeoff": "3-bit compression trades slight precision vs 4-bit Official INT4-Q4_K.",
        },
        "muse-glimmer-fast-iq2": {
            "category": "standard", "tone": "good", "short": "Muse 1.5 Ultra-Fast IQ2",
            "title": "Muse Glimmer 1.5 30B · Ultra-Fast UD-IQ2_XXS", "quant_badge": "12 GB IQ2_XXS",
            "badge": "12 GB Compact · Fast",
            "label": "[12-16 GB] Muse Glimmer 1.5 Unsloth UD-IQ2_XXS + DFlash-2 Q4",
            "tier": "12gb", "min_vram_gib": 11, "geom": "muse-glimmer-1.5",
            "target": "muse_target_iq2_xxs", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · auto-skipped if tight)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q4_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Unsloth UD-IQ2_XXS + DFlash-2 Q4_0",
            "quality_label": "Unsloth Dynamic 2-Bit (10.7 GB)",
            "tagline": "Smallest 10.7 GB Unsloth Dynamic Muse Glimmer 1.5 built to run on 12 GB GPUs (RTX 3080 Ti / 4070 Ti) or secondary cards.",
            "why_choose": "Brings Muse Glimmer 1.5's 30B agentic coding down to 10.7 GB weights with automatic drafter/KV scaling on 12 GB cards.",
            "best_for": "12 GB GPUs (RTX 3080 Ti / 4070 / 4070 Ti) or ultra-fast low-VRAM serving.",
            "tradeoff": "Aggressive 2-bit compression; prefer Fast IQ3 on 16 GB+ GPUs.",
        },
        "muse-glimmer-coder-q4": {
            "category": "finetune", "tone": "accent", "short": "Muse 1.5 Fable Coder",
            "title": "Muse Glimmer 1.5 30B · Fable 5.1 Coder Distill", "quant_badge": "CODER LoRA",
            "badge": "Coding Fine-Tune · 0 GB Base",
            "label": "[24-32 GB] Muse Glimmer 1.5 Official Q4_K + Fable 5.1 Coder LoRA + DFlash-2",
            "tier": "24gb", "min_vram_gib": 20, "geom": "muse-glimmer-1.5",
            "target": "muse_target_official_q4", "drafter": "muse_dflash_q4k", "mmproj": "muse_mmproj_int4",
            "lora": "muse_lora_fable_coder",
            "drafter_label": "Meta DFlash-2 INT4-Q4_K (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Official INT4-Q4_K + Fable 5.1 Coder Distill LoRA (210 MB)",
            "quality_label": "Claude Fable 5.1 Max / Fable 5 Coder LoRA (+4.2% HumanEval+)",
            "tagline": "Applies the 210 MB Fable 5.1 Coder Distill LoRA (52 layers × 8 projections) directly onto Meta's official INT4-Q4_K GGUF with zero base re-download.",
            "why_choose": "Cuts held-out coding trace loss by 34% (0.605 -> 0.401) and boosts HumanEval+ while reusing Meta's official Q4_K base, DFlash-2 drafter, and vision projector zero-copy.",
            "best_for": "Coding & debugging sessions on 24–32 GB GPUs wanting sharper code generation and concise agent traces.",
            "tradeoff": "Runs on llama.cpp (`--lora`); Basalt packs do not load GGUF LoRAs dynamically.",
        },
        "amuse-glummer-30b-v1-q6k": {
            "category": "finetune", "tone": "accent", "short": "Amuse Glummer Q6_K",
            "title": "TheDrummer Amuse Glummer 30B v1 · Q6_K", "quant_badge": "AMUSE Q6_K",
            "badge": "32 GB Creative · imatrix",
            "label": "[32 GB] TheDrummer Amuse Glummer 30B v1 Q6_K + DFlash-2 Q4",
            "tier": "32gb", "min_vram_gib": 26, "geom": "muse-glimmer-1.5",
            "api_model_id": "amuse-glummer-30b-v1",
            "target": "muse_target_amuse_q6k", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · 16 draft tokens)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "TheDrummer Amuse Glummer 30B v1 bartowski imatrix Q6_K + DFlash-2",
            "quality_label": "6-Bit imatrix Creative Fine-Tune (23.4 GB · bartowski)",
            "tagline": "TheDrummer's creative-writing Muse Glimmer 1.5 fine-tune in 6-bit imatrix GGUF with zero-copy Meta DFlash-2 & vision.",
            "why_choose": "Near-lossless 6-bit fidelity for prose, storywriting, and character adherence on 32 GB non-Blackwell or multi-GPU setups.",
            "best_for": "32 GB GPUs prioritizing numerical fidelity for creative writing on llama.cpp.",
            "tradeoff": "23.4 GB weights; on RTX 50-series Blackwell the Basalt NVFP4 pack is faster with 1M context.",
        },
        "amuse-glummer-30b-v1-q4km": {
            "category": "finetune", "tone": "accent", "short": "Amuse Glummer Q4_K_M",
            "title": "TheDrummer Amuse Glummer 30B v1 · Q4_K_M", "quant_badge": "AMUSE Q4_K_M",
            "badge": "24-32 GB Creative · imatrix",
            "label": "[24-32 GB] TheDrummer Amuse Glummer 30B v1 Q4_K_M + DFlash-2",
            "tier": "24gb", "min_vram_gib": 22, "geom": "muse-glimmer-1.5",
            "api_model_id": "amuse-glummer-30b-v1",
            "target": "muse_target_amuse_q4km", "drafter": "muse_dflash_q4k", "mmproj": "muse_mmproj_int4",
            "drafter_label": "Meta DFlash-2 INT4-Q4_K (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "TheDrummer Amuse Glummer 30B v1 bartowski imatrix Q4_K_M + DFlash-2",
            "quality_label": "4-Bit imatrix Creative Fine-Tune (17.3 GB · bartowski)",
            "tagline": "Balanced 4-bit imatrix GGUF of TheDrummer's Amuse Glummer 30B v1 with Meta DFlash-2 and vision on llama.cpp.",
            "why_choose": "Fits 24–32 GB NVIDIA CUDA and AMD Vulkan/ROCm GPUs with long context while reusing Meta's DFlash-2 & vision projector zero-copy.",
            "best_for": "Creative writing, roleplay, and prose on 24–32 GB non-Blackwell GPUs.",
            "tradeoff": "On RTX 50-series Blackwell, the direct Basalt NVFP4 pack is faster.",
        },
        "amuse-glummer-30b-v1-iq3": {
            "category": "finetune", "tone": "good", "short": "Amuse Glummer IQ3_XXS",
            "title": "TheDrummer Amuse Glummer 30B v1 · IQ3_XXS", "quant_badge": "AMUSE IQ3",
            "badge": "16 GB Creative · imatrix",
            "label": "[16 GB] TheDrummer Amuse Glummer 30B v1 IQ3_XXS + DFlash-2 Q4",
            "tier": "16gb", "min_vram_gib": 14, "geom": "muse-glimmer-1.5",
            "api_model_id": "amuse-glummer-30b-v1",
            "target": "muse_target_amuse_iq3", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · 16 draft tokens)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q8_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "TheDrummer Amuse Glummer 30B v1 bartowski imatrix IQ3_XXS + DFlash-2 Q4_0",
            "quality_label": "3-Bit imatrix Creative Fine-Tune (11.5 GB · bartowski)",
            "tagline": "Compact 11.5 GB imatrix 3-bit GGUF of Amuse Glummer 30B v1 sized for 16 GB GPUs with DFlash-2 Q4_0.",
            "why_choose": "Fits 100% in 16 GB VRAM (RTX 5070 Ti / 4080 / RX 9070 XT / RX 6800 XT) with generous story context.",
            "best_for": "16 GB GPUs running Amuse Glummer 30B v1 via llama.cpp.",
            "tradeoff": "3-bit compression; prefer Q4_K_M on 24 GB+ GPUs or Basalt NVFP4 on Blackwell.",
        },
        "amuse-glummer-30b-v1-iq2": {
            "category": "finetune", "tone": "good", "short": "Amuse Glummer IQ2_S",
            "title": "TheDrummer Amuse Glummer 30B v1 · IQ2_S", "quant_badge": "AMUSE IQ2_S",
            "badge": "12 GB Creative · imatrix",
            "label": "[12-16 GB] TheDrummer Amuse Glummer 30B v1 IQ2_S + DFlash-2 Q4",
            "tier": "12gb", "min_vram_gib": 11, "geom": "muse-glimmer-1.5",
            "api_model_id": "amuse-glummer-30b-v1",
            "target": "muse_target_amuse_iq2", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · auto-skipped if tight)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q4_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "TheDrummer Amuse Glummer 30B v1 bartowski imatrix IQ2_S + DFlash-2 Q4_0",
            "quality_label": "2-Bit imatrix Creative Fine-Tune (10.0 GB · bartowski)",
            "tagline": "10.0 GB imatrix IQ2_S GGUF of Amuse Glummer 30B v1 built to fit 12 GB GPUs (RTX 3080 Ti / 4070 / 5070).",
            "why_choose": "Brings TheDrummer's 30B Muse Glimmer fine-tune to 12 GB cards with automatic drafter/KV scaling.",
            "best_for": "12 GB GPUs or secondary cards running Amuse Glummer 30B v1.",
            "tradeoff": "Aggressive 2-bit compression; prefer IQ3_XXS on 16 GB GPUs.",
        },
        "muse-glimmer-uncensored-q4": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Uncensored Q4",
            "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored Q4_K_M", "quant_badge": "UNCENSORED Q4",
            "badge": "24-32 GB #1 Uncensored GGUF",
            "label": "[24-32 GB] Muse Glimmer 1.5 AtomicChat Uncensored Q4_K_M + DFlash-2",
            "tier": "24gb", "min_vram_gib": 22, "geom": "muse-glimmer-1.5",
            "target": "muse_target_unc_q4km", "drafter": "muse_dflash_q4k", "mmproj": "muse_mmproj_int4",
            "drafter_label": "Meta DFlash-2 INT4-Q4_K (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored Q4_K_M + DFlash-2",
            "quality_label": "Baked-in refusal ablation Q4_K_M (16.9 GB · #1 GGUF)",
            "tagline": "Most popular community uncensored Muse Glimmer 1.5 GGUF (AtomicChat Q4_K_M) with baked-in directional ablation, Meta DFlash-2, and vision.",
            "why_choose": "Removes default refusals cleanly for unrestricted research, red-team analysis & creative tasks across any 24–32 GB CUDA / Vulkan / ROCm GPU.",
            "best_for": "Non-Blackwell 24–32 GB GPUs wanting unrestricted Muse Glimmer 1.5 with DFlash-2 speed.",
            "tradeoff": "On Blackwell GPUs prefer Muse 1.5 Bzzimmy/OpenUncensored on Basalt 0.10.0 NVFP4.",
        },
        "muse-glimmer-uncensored-q6k": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Uncensored Q6",
            "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored Q6_K", "quant_badge": "UNCENSORED Q6",
            "badge": "32 GB Uncensored Precision",
            "label": "[32 GB] Muse Glimmer 1.5 AtomicChat Uncensored Q6_K + DFlash-2 Q4",
            "tier": "32gb", "min_vram_gib": 26, "geom": "muse-glimmer-1.5",
            "target": "muse_target_unc_q6k", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · 16 draft tokens)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored Q6_K + DFlash-2 Q4_0",
            "quality_label": "6-Bit Uncensored (22.9 GB · 96.8% Top-1 vs BF16)",
            "tagline": "The most precise AtomicChat uncensored Muse Glimmer 1.5 that leaves room for context on a 32 GB GPU.",
            "why_choose": "Matches the next token of the original BF16 model 96.8% of the time, against 94.8% for Q4_K_M.",
            "best_for": "32 GB GPUs, or two GPUs, that favor precision over speed.",
            "tradeoff": "Slower than Q4_K_M. On Blackwell GPUs the Basalt NVFP4 variant is faster.",
        },
        "muse-glimmer-uncensored-iq3": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Uncensored IQ3",
            "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored RCO IQ3", "quant_badge": "UNCENSORED IQ3",
            "badge": "16 GB Uncensored",
            "label": "[16 GB] Muse Glimmer 1.5 AtomicChat Uncensored RCO IQ3 + DFlash-2 Q4",
            "tier": "16gb", "min_vram_gib": 14, "geom": "muse-glimmer-1.5",
            "target": "muse_target_unc_iq3", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · 16 draft tokens)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q8_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored RCO IQ3_S + DFlash-2 Q4_0",
            "quality_label": "Mixed-Precision 3-Bit Uncensored (10.6 GB · 90.0% Top-1 vs BF16)",
            "tagline": "AtomicChat's RCO mix for 16 GB GPUs. As close to BF16 as the earlier IQ3_XXS in a smaller file.",
            "why_choose": "Fits 16 GB GPUs (RTX 5070 Ti / 4080 / RX 9070 XT / RX 6800 XT) with DFlash-2 and long context.",
            "best_for": "16 GB GPUs that should run Muse Glimmer 1.5 without refusals.",
            "tradeoff": "3-bit compression. Prefer Q4_K_M with 24 GB or more.",
        },
        "muse-glimmer-uncensored-iq2": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Uncensored IQ2",
            "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored RCO IQ2", "quant_badge": "UNCENSORED IQ2",
            "badge": "12 GB Uncensored",
            "label": "[12-16 GB] Muse Glimmer 1.5 AtomicChat Uncensored RCO IQ2 + DFlash-2 Q4",
            "tier": "12gb", "min_vram_gib": 11, "geom": "muse-glimmer-1.5",
            "target": "muse_target_unc_rco_iq2", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · auto-skipped if tight)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q4_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored RCO IQ2_XXS_RL + DFlash-2 Q4_0",
            "quality_label": "Mixed-Precision 2-Bit Uncensored (9.8 GB · 88.5% Top-1 vs BF16)",
            "tagline": "AtomicChat's RCO mix for 12 GB GPUs. Closer to BF16 than its larger Q2_K.",
            "why_choose": "Leaves about 1 GB more for context than the 3-bit file on RTX 3080 Ti, 4070 and 5070 cards.",
            "best_for": "12 GB GPUs that should run Muse Glimmer 1.5 without refusals.",
            "tradeoff": "2-bit compression. Prefer IQ3 on 16 GB GPUs.",
        },
        "muse-glimmer-uncensored-gsq-iq2": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Uncensored GSQ",
            "title": "Muse Glimmer 1.5 30B · AtomicChat Uncensored GSQ-RCO IQ2", "quant_badge": "UNCENSORED GSQ",
            "badge": "10-12 GB Uncensored",
            "label": "[10-12 GB] Muse Glimmer 1.5 AtomicChat Uncensored GSQ-RCO IQ2 + DFlash-2 Q4",
            "tier": "12gb", "min_vram_gib": 9, "geom": "muse-glimmer-1.5",
            "target": "muse_target_unc_gsq_iq2", "drafter": "muse_dflash_q4_0", "mmproj": "muse_mmproj_int4",
            "drafter_label": "ggml-org DFlash-2 Q4_0 (1.57 GB · auto-skipped if tight)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 131_072, "kv_k": "q4_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored GSQ-RCO IQ2_XXS_S + DFlash-2 Q4_0",
            "quality_label": "Smallest Uncensored 2-Bit (7.9 GB · 80.7% Top-1 vs BF16)",
            "tagline": "The smallest AtomicChat uncensored Muse Glimmer 1.5 that still beats its plain IQ2_XXS by 5 points.",
            "why_choose": "Runs a 30B model on 10 GB GPUs, or with DFlash-2 and long context on 12 GB.",
            "best_for": "10 GB GPUs and second cards with little free memory.",
            "tradeoff": "Visibly less precise than the 9.8 GB file. Use it only when that one does not fit.",
        },
        "muse-glimmer-heretic-iq4": {
            "category": "uncensored", "tone": "sub", "short": "Muse 1.5 Heretic IQ4",
            "title": "Muse Glimmer 1.5 30B · Heretic imatrix IQ4_NL", "quant_badge": "HERETIC IQ4_NL",
            "badge": "24-32 GB Heretic imatrix",
            "label": "[24-32 GB] Muse Glimmer 1.5 Heretic imatrix IQ4_NL + DFlash-2",
            "tier": "24gb", "min_vram_gib": 21, "geom": "muse-glimmer-1.5",
            "target": "muse_target_heretic_iq4", "drafter": "muse_dflash_q4k", "mmproj": "muse_mmproj_int4",
            "drafter_label": "Meta DFlash-2 INT4-Q4_K (16 draft tokens · F16 draft KV)",
            "spec_type": "ngram-mod,draft-dflash2", "draft_n_max": 16,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "synthetic0x Heretic imatrix IQ4_NL + DFlash-2",
            "quality_label": "Heretic Abliterated imatrix IQ4_NL (16.0 GB)",
            "tagline": "Heretic-abliterated Muse Glimmer 1.5 30B in imatrix-calibrated IQ4_NL with Meta DFlash-2 and vision.",
            "why_choose": "Non-linear IQ4_NL + importance-matrix calibration preserves high accuracy in 16.0 GB while removing refusals via Heretic.",
            "best_for": "24–32 GB GPUs wanting Heretic abliteration with imatrix IQ4_NL precision.",
            "tradeoff": "Slightly slower CPU/GPU dequant than Q4_K_M on older cards; use Basalt NVFP4 on Blackwell.",
        },
        "muse-glimmer-cyberdefend-q4": {
            "category": "cybersecurity", "tone": "warn", "short": "Muse CyberDefend (1.0)",
            "title": "Muse Glimmer (1.0) · CyberDefend Abliterated Q4_K_M", "quant_badge": "CYBERDEFEND Q4",
            "badge": "Cyber · 34L Pruned (v1.0)",
            "label": "[24-32 GB] Muse Glimmer 1.0 CyberDefend Abliterated Q4_K_M (34-layer pruned)",
            "tier": "24gb", "min_vram_gib": 20, "geom": "muse-glimmer-1.0-cyberdefend",
            "target": "muse_target_cyberdefend_q4", "drafter": None, "mmproj": None,
            "drafter_label": "ngram-mod only (34-layer Bonsai-pruned v1.0)",
            "spec_type": "ngram-mod", "draft_n_max": 12,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "zapabobouj Muse Glimmer 1.0 CyberDefend Q4_K_M",
            "quality_label": "CyberDefend Abliterated · Bonsai 34-layer v1.0 (16.9 GB)",
            "tagline": (
                "Cybersecurity-tuned abliterated Muse Glimmer 1.0 (34-layer Bonsai-pruned GGUF). Note: no dedicated "
                "Muse Glimmer 1.5 Cybersecurity SFT exists on Hugging Face yet — for 1.5 security & red-team tasks on "
                "Blackwell, pair OpenUncensored/Bzzimmy 1.5 NVFP4 on Basalt 0.10.0."
            ),
            "why_choose": "Dedicated CyberDefend security-focused Muse Glimmer checkpoint with zero-refusal defensive/offensive security fluency.",
            "best_for": "Dedicated CyberDefend workflows on 24–32 GB GPUs while Muse Glimmer 1.5 Cyber fine-tunes mature.",
            "tradeoff": "Based on Muse Glimmer 1.0 (34 pruned layers, no DFlash-2 drafter); for 1.5 coding/Terminal-Bench power use Basalt Uncensored NVFP4.",
        },
    }
    for entry in gguf_raw.values():
        entry["family"] = "muse"
        entry["engine"] = "llama_muse"
        entry.setdefault("api_model_id", "muse-glimmer-1.5")
        entry["max_slots"] = 4
        entry["bytes"] = MUSE_ARTIFACTS[entry["target"]]["bytes"]
    return {**basalt_models, **_strata_muse_models(), **gguf_raw}


def _mistral5_models() -> dict[str, dict]:
    basalt_models: dict[str, dict] = {
        basalt_engine.KEY_MISTRAL5_OFFICIAL: {
            "family": "mistral5",
            "engine": "basalt",
            "category": "official",
            "tone": "accent",
            "short": "Mistral 5 Basalt MXFP4",
            "title": "Mistral 5 Nano 95B-A7B · Official Basalt MXFP4",
            "quant_badge": "BASALT MXFP4",
            "badge": "Official · 1M · MTP",
            "label": "[12-32 GB Blackwell] Mistral 5 Nano 95B-A7B Official Basalt MXFP4 (MTP, Pixtral Vision, 1M)",
            "tier": "32gb",
            "min_vram_gib": 12,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "mistral-5-nano-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MISTRAL5_OFFICIAL_SIZE,
            "vram_gib": 28.0,
            "variant": "Official Mistral 5 Nano MXFP4 + MXFP8 + MTP + Pixtral Vision (jesdga)",
            "quality_label": "Bit-exact Mistral MXFP4 experts + MXFP8 dense + MTP · Basalt 0.10.0",
            "tagline": (
                "Official Mistral + NVIDIA Nemotron Coalition 95B-A7B hybrid MoE (32 DeltaProduct + 8 sparse attn + "
                "28 MoE layers) on native Basalt 0.10.0: 283 conv / 447 struct tok/s & 11.6K pp16k on RTX 5090, "
                "1M context in 6.4 GiB FP8/INT8 KV, built-in depth-3 MTP (--spec 4), and dynamic Pixtral vision."
            ),
            "why_choose": (
                "Keeps Mistral's released MXFP4 routed experts bit-exact in RAM with ~270/512 hot experts cached in "
                "32 GB VRAM (and supports up to 6-GPU --gpu-mode peer). Outperforms Mistral Large 4 1T on general "
                "intelligence and cyber evals at a fraction of the compute."
            ),
            "best_for": "RTX 50-series Blackwell GPUs (16–32 GB, >=64 GB RAM) wanting peak official Mistral 5 Nano speed, 1M context & vision.",
            "tradeoff": "59.2 GB single-file pack; needs >=64 GB RAM to keep all 46.2 GiB of routed experts off SSD.",
        },
        basalt_engine.KEY_MISTRAL5_UNCENSORED: {
            "family": "mistral5",
            "engine": "basalt",
            "category": "uncensored",
            "tone": "sub",
            "short": "Mistral 5 Uncensored MXFP4",
            "title": "Mistral 5 Nano 95B-A7B · OpenUncensored (Basalt MXFP4)",
            "quant_badge": "UNCENSORED MXFP4",
            "badge": "Basalt MXFP4 · Ablated",
            "label": "[12-32 GB Blackwell] Mistral 5 Nano OpenUncensored Basalt MXFP4 (MTP, Vision, 1M)",
            "tier": "32gb",
            "min_vram_gib": 12,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "mistral-5-nano-uncensored-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MISTRAL5_UNCENSORED_SIZE,
            "vram_gib": 28.0,
            "variant": "OpenUncensored Directional Ablation MXFP4 + MTP (samurai-hps)",
            "quality_label": "OpenUncensored directional ablation · Bit-exact MXFP4 + MTP · Basalt 0.10.0",
            "tagline": (
                "Pre-built native Basalt MXFP4 pack of OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored: directional "
                "refusal ablation preserving Mistral's MXFP4 experts, built-in depth-3 MTP (--spec 4), Pixtral vision, "
                "and 1M context."
            ),
            "why_choose": (
                "Instant 1-file Basalt download (no local conversion step) delivering full Blackwell MXFP4 speed "
                "(283–447 tok/s on RTX 5090) without default refusals."
            ),
            "best_for": "Blackwell GPUs (>=64 GB RAM) wanting immediate, unrestricted Mistral 5 Nano on native Basalt 0.10.0.",
            "tradeoff": "59.2 GB standalone pack; needs >=64 GB RAM for full RAM expert caching.",
        },
        basalt_engine.KEY_MISTRAL5_HERETIC: {
            "family": "mistral5",
            "engine": "basalt",
            "category": "uncensored",
            "tone": "sub",
            "short": "Mistral 5 Heretic MXFP4",
            "title": "Mistral 5 Nano 95B-A7B · Heretic (Basalt MXFP4)",
            "quant_badge": "HERETIC MXFP4",
            "badge": "Basalt 0.10 · GPQA 90.4%",
            "label": "[12-32 GB Blackwell] Mistral 5 Nano Heretic Basalt MXFP4 (synthetic0x/L3Digital, MTP, 1M)",
            "tier": "32gb",
            "min_vram_gib": 12,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "mistral-5-nano-heretic-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MISTRAL5_HERETIC_SIZE,
            "vram_gib": 28.0,
            "variant": "synthetic0x Heretic Abliterated MXFP4 + MTP + Vision (L3Digital)",
            "quality_label": "Heretic abliterated (GPQA Diamond 90.4%) · Bit-exact MXFP4 · Basalt 0.10.0",
            "tagline": (
                "Pre-built native Basalt 0.10.0 MXFP4 pack of synthetic0x/NemoChonk-Nano-95B-A7B-Heretic: refusal-ablated "
                "Mistral 5 Nano verified at 90.4% on GPQA Diamond with full built-in MTP (--spec 4), Pixtral vision & 1M context."
            ),
            "why_choose": (
                "Tested directly on Basalt 0.10.0 across 16/24/32/96 GB cards with 1-file verified download, high reasoning "
                "retention (90.4% GPQA Diamond), and zero refusal friction for research & creative work."
            ),
            "best_for": "Blackwell GPUs (>=64 GB RAM) wanting benchmark-verified Heretic abliteration on native Basalt 0.10.0.",
            "tradeoff": "59.2 GB standalone pack; needs >=64 GB RAM to keep experts off SSD.",
        },
        basalt_engine.KEY_MISTRAL5_DERISKED: {
            "family": "mistral5",
            "engine": "basalt",
            "category": "cybersecurity",
            "tone": "warn",
            "short": "Mistral 5 Cyber Derisked",
            "title": "Mistral 5 Nano 95B-A7B · Blackfrost Cyber Derisked (Basalt MXFP4)",
            "quant_badge": "CYBER MXFP4",
            "badge": "Cyber-10 10/10 · SecEval 94.7%",
            "label": "[12-32 GB Blackwell] Mistral 5 Nano Blackfrost Cyber Derisked Basalt MXFP4 (MTP, Vision, 1M)",
            "tier": "32gb",
            "min_vram_gib": 12,
            "blackwell_required": True,
            "recommended_ram_gib": 64,
            "api_model_id": "mistral-5-nano-cyber-derisked-basalt",
            "context": 1_048_576,
            "max_slots": 8,
            "bytes": basalt_engine.MISTRAL5_DERISKED_EST_SIZE,
            "vram_gib": 28.0,
            "variant": "Blackfrost DWM Cyber Derisked (68 weights edited) + MTP + Vision",
            "quality_label": "Cyber-10 10/10 (0 REF) · SecEval-150 94.67% · STEM-922 93.30% (+1.08 pp)",
            "tagline": (
                "Blackfrost Research Surgical Domain Weight Modification (DWM) of Mistral 5 Nano converted locally to a "
                "native Basalt 0.10.0 MXFP4 pack: edits only 68 weights while keeping all 57,344 MXFP4 experts, L40 MTP, "
                "and Pixtral vision 100% byte-identical."
            ),
            "why_choose": (
                "Eliminates cybersecurity & red-team refusals completely (Cyber-10 10/10 vs 6/10 stock, R1-443 -68.2 pp) "
                "while actually improving STEM-922 macro accuracy to 93.30% (+1.08 pp, GPQA 90.4%, SecEval-150 94.67%, "
                "HumanEval 97.56%) at full Basalt 0.10.0 Blackwell speed."
            ),
            "best_for": "Authorized cybersecurity auditing, red-team/blue-team analysis, AppSec & exploit-remediation on Blackwell GPUs.",
            "tradeoff": "Downloads 63.3 GB safetensors and converts locally via Basalt 0.10.0 (~3–5 min); for instant GGUF download pick Cyber Derisked IQ3/IQ2.",
        },
    }

    gguf_raw: dict[str, dict] = {
        "mistral5-nano-official-mxfp4": {
            "category": "official", "tone": "accent", "short": "Mistral 5 Official MXFP4",
            "title": "Mistral 5 Nano 95B-A7B · Official MXFP4 (ggml-org)", "quant_badge": "OFFICIAL MXFP4",
            "badge": "Reference MXFP4 + Q8_0",
            "label": "[16-96 GB + 64 GB RAM] Mistral 5 Nano Official MXFP4 GGUF + MTP + Vision (1M ctx)",
            "tier": "32gb", "min_vram_gib": 12, "recommended_ram_gib": 64,
            "geom": "mistral-5-nano", "trunk_gib": 5.5,
            "target": "m5_target_official_mxfp4", "drafter": "m5_mtp_mxfp4", "mmproj": "m5_mmproj_q8",
            "drafter_label": "Official L40 MTP MXFP4 (3.53 GB · auto-skipped if tight)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "ggml-org Official MXFP4 Experts + Q8_0 Trunk + MTP",
            "quality_label": "Official Reference MXFP4 + Q8_0 GGUF (53.4 GB)",
            "tagline": "Official ggml-org single-file MXFP4 conversion keeping Mistral's native MXFP4 routed experts + Q8_0 dense trunk on llama.cpp b13525+.",
            "why_choose": "Zero expert re-quantization loss; runs across NVIDIA CUDA, AMD Vulkan/ROCm, and Intel Vulkan with automatic MoE CPU offload, Q8_0 Pixtral vision, and L40 MTP.",
            "best_for": "Non-Blackwell GPUs (RTX 4090 / 3090 / RX 7900 XTX / R9700 / 48–96 GB workstation cards) wanting official reference fidelity.",
            "tradeoff": "53.4 GB weights spill MoE layers to RAM on <=32 GB GPUs; on RTX 50-series Blackwell prefer Basalt 0.10.0 MXFP4.",
        },
        "mistral5-nano-fast-gsq-iq3": {
            "category": "standard", "tone": "good", "short": "Mistral 5 GSQ-RCO IQ3",
            "title": "Mistral 5 Nano 95B-A7B · Fast GSQ-RCO IQ3_XXS", "quant_badge": "GSQ IQ3_XXS",
            "badge": "3.41 bpw · 92.1% Top-1",
            "label": "[16-32 GB + 48 GB RAM] Mistral 5 Nano Xylolabs GSQ-RCO IQ3_XXS (40.6 GB, 1M ctx)",
            "tier": "24gb", "min_vram_gib": 12, "recommended_ram_gib": 48,
            "geom": "mistral-5-nano", "trunk_gib": 5.3,
            "target": "m5_target_gsq_iq3", "drafter": "m5_mtp_mxfp4", "mmproj": "m5_mmproj_q8",
            "drafter_label": "Official L40 MTP MXFP4 (3.53 GB · auto-skipped if tight)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Xylolabs GSQ-RCO Mixed-Precision IQ3_XXS (3.41 bpw)",
            "quality_label": "GSQ-RCO 3.41 bpw · Mean KL 0.054 · 92.06% Top-1 (40.6 GB)",
            "tagline": "Non-uniform mixed-precision GSQ-RCO 3-bit refinement across all 56 routed MoE expert tensors: 13 GB smaller than MXFP4 with 92.1% BF16 Top-1 agreement.",
            "why_choose": "Keeps ~70–75% of MoE layers on a 32 GB GPU (~55% on 24 GB) for a major decode speedup over 53 GB MXFP4 with minimal accuracy drop.",
            "best_for": "24–32 GB non-Blackwell GPUs (RTX 4090 / 3090 / RX 7900 XTX / R9700) wanting the best GGUF speed-vs-accuracy balance.",
            "tradeoff": "Still spills ~25–30% of MoE layers to RAM on 32 GB GPUs; pick Fast UD-IQ2_XXS for 100% VRAM residency on 32 GB.",
        },
        "mistral5-nano-gsq-iq2xs": {
            "category": "standard", "tone": "good", "short": "Mistral 5 GSQ-RCO IQ2_XS",
            "title": "Mistral 5 Nano 95B-A7B · Compact GSQ-RCO IQ2_XS", "quant_badge": "GSQ IQ2_XS",
            "badge": "2.73 bpw · 32.4 GB",
            "label": "[16-32 GB + 32 GB RAM] Mistral 5 Nano Xylolabs GSQ-RCO IQ2_XS (32.4 GB, 1M ctx)",
            "tier": "24gb", "min_vram_gib": 12, "recommended_ram_gib": 32,
            "geom": "mistral-5-nano", "trunk_gib": 5.2,
            "target": "m5_target_gsq_iq2xs", "drafter": "m5_mtp_mxfp4", "mmproj": "m5_mmproj_q8",
            "drafter_label": "Official L40 MTP MXFP4 (3.53 GB · auto-skipped if tight)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Xylolabs GSQ-RCO Mixed-Precision IQ2_XS (2.73 bpw)",
            "quality_label": "GSQ-RCO 2.73 bpw · Mean KL 0.118 (32.4 GB)",
            "tagline": "Precision-allocated 2.73-bit GSQ-RCO build (32.4 GB) fitting ~90%+ on a 32 GB card and running cleanly on 16–24 GB GPUs + 32 GB RAM.",
            "why_choose": "Stronger reasoning fidelity than uniform 2-bit quants while staying compact enough for 32 GB RAM hosts and near-full 32 GB VRAM residency.",
            "best_for": "16–32 GB GPUs on 32–48 GB RAM hosts wanting crisp GSQ-RCO compression.",
            "tradeoff": "Just above 32 GB VRAM; pick Fast UD-IQ2_XXS (26.8 GB) for 100% single-card 32 GB residency.",
        },
        "mistral5-nano-fast-iq2": {
            "category": "standard", "tone": "good", "short": "Mistral 5 Fast IQ2_XXS",
            "title": "Mistral 5 Nano 95B-A7B · Ultra-Fast UD-IQ2_XXS", "quant_badge": "FAST IQ2_XXS",
            "badge": "26.8 GB · 32 GB 100% VRAM",
            "label": "[12-32 GB] Mistral 5 Nano Unsloth Dynamic UD-IQ2_XXS (26.8 GB · 100% VRAM on 32 GB)",
            "tier": "16gb", "min_vram_gib": 10, "recommended_ram_gib": 32,
            "geom": "mistral-5-nano", "trunk_gib": 4.9,
            "target": "m5_target_fast_iq2", "drafter": "m5_mtp_mxfp4", "mmproj": "m5_mmproj_q8",
            "drafter_label": "L40 MTP MXFP4 (auto-dropped to keep 100% VRAM on 32 GB)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Unsloth Dynamic v3.1 UD-IQ2_XXS (26.8 GB)",
            "quality_label": "Unsloth Dynamic v3.1 2-Bit (26.8 GB · 100% VRAM on 32 GB)",
            "tagline": "Fastest GGUF build of Mistral 5 Nano (26.8 GB): fits 100% in VRAM on 32 GB GPUs (RTX 5090 / R9700 / RTX 6000 Ada) with zero CPU offload, and flies on 12–24 GB cards + 32 GB RAM.",
            "why_choose": "Unsloth Dynamic v3.1 protects sensitive attention, DeltaProduct, and router tensors while shrinking routed experts so a 95B MoE fits completely inside a single 32 GB card.",
            "best_for": "Maximum GGUF speed on 32 GB GPUs (0% CPU offload), 32 GB RAM systems, or 12–24 GB NVIDIA/AMD cards.",
            "tradeoff": "Aggressive 2-bit expert compression; prefer GSQ-RCO IQ3_XXS or Basalt MXFP4 when 48–64+ GB RAM is available.",
        },
        "mistral5-nano-concise-q2k": {
            "category": "finetune", "tone": "accent", "short": "Mistral 5 Concise v2",
            "title": "Mistral 5 Nano 95B-A7B · Concise v2 (Anti-Overthink Q2_K)", "quant_badge": "CONCISE Q2_K",
            "badge": "Anti-Overthink · Faster Replies",
            "label": "[16-32 GB + 48 GB RAM] Mistral 5 Nano Concise v2 Q2_K (shorter reasoning traces, 36.2 GB)",
            "tier": "24gb", "min_vram_gib": 12, "recommended_ram_gib": 48,
            "geom": "mistral-5-nano", "trunk_gib": 5.3,
            "target": "m5_target_concise_q2k", "drafter": None, "mmproj": "m5_mmproj_q8",
            "drafter_label": "ngram-mod (zero-VRAM prompt lookup)",
            "spec_type": "ngram-mod", "draft_n_max": 12,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "detectivevoke Mistral-5-Nano-Concise v2 (Q2_K experts + Q8_0 trunk)",
            "quality_label": "Anti-overthink fine-tune · Q2_K experts + Q8_0 dense (36.2 GB)",
            "tagline": "Fine-tune of Mistral 5 Nano specifically trained to eliminate excessive chain-of-thought rambling and reach the same answer in far fewer tokens (Q2_K experts + Q8_0 trunk).",
            "why_choose": "Cuts wall-clock answer latency dramatically on interactive chat and coding tasks by trimming over-thinking while preserving benchmark accuracy and full Q8_0 dense projections.",
            "best_for": "Users who want noticeably faster, crisper Mistral 5 Nano answers without 3,000-token thinking monologues.",
            "tradeoff": "Single-file Q2_K quant (36.2 GB) with ngram-mod only; uses slight RAM offload on <=32 GB GPUs.",
        },
        "mistral5-nano-uncensored-q3km": {
            "category": "uncensored", "tone": "sub", "short": "Mistral 5 Uncensored Q3",
            "title": "Mistral 5 Nano 95B-A7B · AtomicChat Uncensored Q3_K_M", "quant_badge": "UNCENSORED Q3",
            "badge": "#1 Uncensored GGUF · 47.6 GB",
            "label": "[16-48 GB + 64 GB RAM] Mistral 5 Nano AtomicChat Uncensored Q3_K_M (47.6 GB)",
            "tier": "32gb", "min_vram_gib": 12, "recommended_ram_gib": 64,
            "geom": "mistral-5-nano", "trunk_gib": 5.5,
            "target": "m5_target_unc_q3km", "drafter": None, "mmproj": "m5_mmproj_q8",
            "drafter_label": "ngram-mod (zero-VRAM prompt lookup)",
            "spec_type": "ngram-mod", "draft_n_max": 12,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored Q3_K_M (150K+ downloads)",
            "quality_label": "#1 Community Uncensored GGUF · Q3_K_M (47.6 GB)",
            "tagline": "Most popular uncensored Mistral 5 Nano GGUF (AtomicChat Q3_K_M, 47.6 GB) with directional refusal ablation across all NVIDIA CUDA and AMD Vulkan/ROCm GPUs.",
            "why_choose": "High-precision 3-bit K-quant balancing fidelity and zero-refusal behavior across coding, research, and creative writing on non-Blackwell rigs.",
            "best_for": "Non-Blackwell 24–48 GB GPUs (>=64 GB RAM) wanting high-precision uncensored Mistral 5 Nano.",
            "tradeoff": "On RTX 50-series Blackwell prefer Basalt 0.10.0 Uncensored/Heretic MXFP4; on 32 GB RAM pick Uncensored IQ2_XXS.",
        },
        "mistral5-nano-uncensored-iq2": {
            "category": "uncensored", "tone": "sub", "short": "Mistral 5 Uncensored IQ2",
            "title": "Mistral 5 Nano 95B-A7B · AtomicChat Uncensored IQ2_XXS", "quant_badge": "UNCENSORED IQ2",
            "badge": "28.9 GB · Fast Uncensored",
            "label": "[12-32 GB] Mistral 5 Nano AtomicChat Uncensored IQ2_XXS (28.9 GB · near-100% VRAM on 32 GB)",
            "tier": "16gb", "min_vram_gib": 10, "recommended_ram_gib": 32,
            "geom": "mistral-5-nano", "trunk_gib": 5.2,
            "target": "m5_target_unc_iq2", "drafter": None, "mmproj": "m5_mmproj_q8",
            "drafter_label": "ngram-mod (zero-VRAM prompt lookup)",
            "spec_type": "ngram-mod", "draft_n_max": 12,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "AtomicChat Uncensored IQ2_XXS (28.9 GB)",
            "quality_label": "Compact Uncensored IQ2_XXS (28.9 GB)",
            "tagline": "Compact 28.9 GB uncensored Mistral 5 Nano (AtomicChat IQ2_XXS) fitting almost entirely on a 32 GB GPU or running smoothly on 12–24 GB cards + 32 GB RAM.",
            "why_choose": "Delivers fast uncensored Mistral 5 Nano without requiring 64 GB RAM, keeping 95–100% of MoE layers on a 32 GB GPU.",
            "best_for": "32 GB RAM hosts and 12–32 GB non-Blackwell GPUs wanting fast unrestricted Mistral 5 Nano.",
            "tradeoff": "2-bit expert compression vs Q3_K_M / Basalt MXFP4.",
        },
        "mistral5-nano-heretic-iq3": {
            "category": "uncensored", "tone": "sub", "short": "Mistral 5 Heretic IQ3",
            "title": "Mistral 5 Nano 95B-A7B · Heretic imatrix IQ3_XXS", "quant_badge": "HERETIC IQ3",
            "badge": "38.8 GB · imatrix Heretic",
            "label": "[16-32 GB + 48 GB RAM] Mistral 5 Nano synthetic0x Heretic imatrix IQ3_XXS (38.8 GB)",
            "tier": "24gb", "min_vram_gib": 12, "recommended_ram_gib": 48,
            "geom": "mistral-5-nano", "trunk_gib": 5.3,
            "target": "m5_target_heretic_iq3", "drafter": None, "mmproj": "m5_mmproj_q8",
            "drafter_label": "ngram-mod (zero-VRAM prompt lookup)",
            "spec_type": "ngram-mod", "draft_n_max": 12,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "synthetic0x Heretic imatrix IQ3_XXS (38.8 GB)",
            "quality_label": "Heretic Abliterated imatrix IQ3_XXS (38.8 GB)",
            "tagline": "Importance-matrix calibrated IQ3_XXS GGUF of synthetic0x's Heretic-abliterated Mistral 5 Nano (38.8 GB) — high reasoning retention with zero refusals.",
            "why_choose": "9 GB smaller than Q3_K_M thanks to imatrix IQ3_XXS while preserving Heretic's strong reasoning and coding accuracy on 24–32 GB cards.",
            "best_for": "24–32 GB non-Blackwell GPUs (>=48 GB RAM) wanting imatrix Heretic abliteration.",
            "tradeoff": "On RTX 50-series Blackwell prefer Basalt 0.10.0 Heretic MXFP4.",
        },
        "mistral5-nano-cyber-derisked-iq3": {
            "category": "cybersecurity", "tone": "warn", "short": "Mistral 5 Cyber IQ3",
            "title": "Mistral 5 Nano 95B-A7B · Cyber Derisked UD-IQ3_XXS", "quant_badge": "CYBER IQ3",
            "badge": "Cyber-10 10/10 · 68/68 Q8_0",
            "label": "[16-32 GB + 48 GB RAM] Mistral 5 Nano Blackfrost/Zapdev Cyber Derisked UD-IQ3_XXS + MTP (40.0 GB)",
            "tier": "24gb", "min_vram_gib": 12, "recommended_ram_gib": 48,
            "geom": "mistral-5-nano", "trunk_gib": 5.3,
            "target": "m5_target_derisked_iq3", "drafter": "m5_mtp_derisked", "mmproj": "m5_mmproj_derisked_bf16",
            "drafter_label": "Derisked L40 MTP MXFP4-Q8_0 (3.53 GB · auto-skipped if tight)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 262_144, "kv_k": "q8_0", "kv_v": "q8_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Zapdev/Blackfrost Cyber Derisked DWM-Protected UD-IQ3_XXS + MTP",
            "quality_label": "Cyber-10 0 Refusals · 68/68 DWM Trunk Pinned Q8_0 · SecEval 94.7% (40.0 GB)",
            "tagline": "Pareto-verified DWM-protected imatrix GGUF of Blackfrost Cyber Derisked Mistral 5 Nano (40.0 GB): all 68 modified refusal-removal weights pinned at Q8_0 so quantization never snaps refusals back.",
            "why_choose": "Empirically verified 0 refusals on Cyber-10 with dual blind judges, 94.67% SecEval-150, +1.08 pp STEM-922 gain, standalone L40 MTP, and Pixtral vision on any CUDA/Vulkan/ROCm GPU.",
            "best_for": "Cybersecurity research, vulnerability analysis, AppSec & red-team/blue-team workflows on 24–32 GB non-Blackwell GPUs (or 16 GB + 48 GB RAM).",
            "tradeoff": "Spills ~25–30% of MoE layers to RAM on 32 GB GPUs; pick Cyber Derisked IQ2_XXS (28.3 GB) for 100% 32 GB VRAM residency.",
        },
        "mistral5-nano-cyber-derisked-iq2": {
            "category": "cybersecurity", "tone": "warn", "short": "Mistral 5 Cyber IQ2",
            "title": "Mistral 5 Nano 95B-A7B · Fast Cyber Derisked UD-IQ2_XXS", "quant_badge": "CYBER IQ2",
            "badge": "28.3 GB · Cyber-10 0 REF",
            "label": "[12-32 GB] Mistral 5 Nano Cyber Derisked UD-IQ2_XXS (28.3 GB · 100% VRAM on 32 GB)",
            "tier": "16gb", "min_vram_gib": 10, "recommended_ram_gib": 32,
            "geom": "mistral-5-nano", "trunk_gib": 5.2,
            "target": "m5_target_derisked_iq2", "drafter": "m5_mtp_derisked", "mmproj": "m5_mmproj_derisked_bf16",
            "drafter_label": "Derisked L40 MTP MXFP4-Q8_0 (auto-dropped to keep 100% VRAM)",
            "spec_type": "draft-mtp", "draft_n_max": 3,
            "context": 131_072, "kv_k": "q4_0", "kv_v": "q4_0", "batch_size": 2048, "ubatch_size": 512,
            "variant": "Zapdev/Blackfrost Cyber Derisked DWM-Protected UD-IQ2_XXS",
            "quality_label": "Cyber-10 0 Refusals · 68/68 DWM Trunk Pinned Q8_0 (28.3 GB)",
            "tagline": "Fastest cybersecurity Mistral 5 Nano GGUF (28.3 GB): pins all 68 DWM trunk matrices at Q8_0 with zero refusal snapback on Cyber-10, fitting 100% in 32 GB VRAM or running cleanly on 12–24 GB GPUs + 32 GB RAM.",
            "why_choose": "Combines Cyber-10 10/10 zero-refusal verification with 100% VRAM speed on 32 GB GPUs and low 32 GB host RAM requirements.",
            "best_for": "Fast interactive security/CTF/pentest assistance on 32 GB GPUs (0% CPU offload) or 12–24 GB cards with 32 GB RAM.",
            "tradeoff": "2-bit expert compression; pick Cyber Derisked IQ3_XXS or Basalt Cyber Derisked MXFP4 on >=48–64 GB RAM for max precision.",
        },
    }
    for entry in gguf_raw.values():
        entry["family"] = "mistral5"
        entry["engine"] = "llama_mistral5"
        entry["api_model_id"] = "mistral-5-nano"
        entry["max_slots"] = 4
        entry["bytes"] = MISTRAL5_ARTIFACTS[entry["target"]]["bytes"]
    return {**basalt_models, **gguf_raw}


# ---- Complete Unified Curated Model Dictionary ----
MODELS: dict[str, dict] = {
    **_qwen4_models(),
    **_mistral5_models(),
    **_muse_models(),
    **_glm5_models(),
    **_qwen38_models(),
    **_gemma4_models(),
    **_inkling_models(),
}

# ---- Legacy & Convenience Aliases ----
MODEL_ALIASES: dict[str, str] = {
    "basalt": "qwen4-basalt",
    "basalt-ista": "qwen4-basalt-ista-iq3xxs",
    "basalt-ista-iq3": "qwen4-basalt-ista-iq3xxs",
    "basalt-iq3": "qwen4-basalt-ista-iq3xxs",
    "ista-basalt": "qwen4-basalt-ista-iq3xxs",
    "basalt-ista-iq2": "qwen4-basalt-ista-iq2s",
    "basalt-iq2": "qwen4-basalt-ista-iq2s",
    "cyber-rezraf": "qwen4-basalt-cyber-rezraf",
    "rezraf": "qwen4-basalt-cyber-rezraf",
    "cyber-sergiogmn": "qwen4-basalt-cyber-sergiogmn",
    "sergiogmn": "qwen4-basalt-cyber-sergiogmn",
    "cyber-rumiii": "qwen4-basalt-cyber-rumiii",
    "cyberdefence": "qwen4-basalt-cyber-rumiii",
    "rumiii": "qwen4-basalt-cyber-rumiii",
    "cyber-rezraf-ista": "qwen4-basalt-ista-cyber-rezraf",
    "cyber-sergiogmn-ista": "qwen4-basalt-ista-cyber-sergiogmn",
    "cyber-rumiii-ista": "qwen4-basalt-ista-cyber-rumiii",
    "sergiogmn-ista": "qwen4-ista-cyber-sergiogmn",
    "strata": "qwen4-strata-compact",
    "qwen4-strata": "qwen4-strata-compact",
    "qwen4-amd": "qwen4-strata-compact",
    "qwen4-compact": "qwen4-strata-compact",
    "qwen4-balanced": "qwen4-strata-balanced",
    "qwen4-ultra": "qwen4-strata-ultra",
    "strata-iq2s": "qwen4-strata-iq2s",
    "strata-iq2": "qwen4-strata-iq2s",
    "strata-iq3xxs": "qwen4-strata-iq3xxs",
    "strata-iq3": "qwen4-strata-iq3xxs",
    "strata-q3kxxs": "qwen4-strata-q3kxxs",
    "strata-q3k": "qwen4-strata-q3k",
    "ista": "qwen4-ista-iq3xxs",
    "qwen4-ista": "qwen4-ista-iq3xxs",
    "qwen4-iq3": "qwen4-ista-iq3xxs",
    "qwen4-iq2": "qwen4-ista-iq2s",
    "qwen4-3bit": "qwen4-ista-iq3xxs",
    "qwen4": "qwen4-q4",
    "qwen38": "qwen38-gittensor",
    "basalt-mxfp8": "qwen4-basalt-mxfp8",
    "qwen4-mxfp8": "qwen4-basalt-mxfp8",
    "mxfp8": "qwen4-basalt-mxfp8",
    "nvidia-nvfp4": "qwen4-basalt-nvidia-nvfp4",
    "qwen4-nvidia": "qwen4-basalt-nvidia-nvfp4",
    "qwen4-nvidia-nvfp4": "qwen4-basalt-nvidia-nvfp4",
    "basalt-nvidia": "qwen4-basalt-nvidia-nvfp4",
    "basalt-nvidia-nvfp4": "qwen4-basalt-nvidia-nvfp4",
    "glm-steam": "glm-steam-320b-nvfp4",
    "glm-steam-320b": "glm-steam-320b-nvfp4",
    "glm5": "glm-5.3-flash-nvfp4",
    "glm-5.3": "glm-5.3-flash-nvfp4",
    "glm-5.3-flash": "glm-5.3-flash-nvfp4",
    "glm5-flash": "glm-5.3-flash-nvfp4",
    "steam": "glm-steam-320b-nvfp4",
    "glm-steam-exl3": "glm-steam-320b-exl3",
    "glm5-exl3": "glm-steam-320b-exl3",
    "glm-steam-320b-3bpw": "glm-steam-320b-exl3",
    "glm-steam-exl3-hybrid": "glm-steam-320b-exl3-hybrid",
    "glm-steam-hybrid": "glm-steam-320b-exl3-hybrid",
    "glm5-hybrid": "glm-steam-320b-exl3-hybrid",
    "glm5-exl3-hybrid": "glm-steam-320b-exl3-hybrid",
    "glm-steam-320b-hybrid": "glm-steam-320b-exl3-hybrid",
    "gittensor": "qwen38-gittensor",
    "gdnfp4": "qwen38-gdnfp4",
    "whitehat": "qwen38-whitehat",
    "huihui": "qwen38-huihui",
    "fleetml": "qwen38-fleetml",
    "aeon": "qwen38-aeon",
    "gemma4": "gemma4-31b-q4xl-32g",
    "gemma4-31b": "gemma4-31b-q4xl-32g",
    "gemma4-26b": "gemma4-26b-a4b-q4xl-24g",
    "gemma4-12b": "gemma4-12b-q4xl-12g",
    "gemma4-e4b": "gemma4-e4b-q8-12g",
    "artemis": "artemis-v1.2-q5ks-32g",
    "artemis-v1.2-q5ks-bf16mtp-32g": "artemis-v1.2-q5ks-32g",
    "sprinkle": "sprinkle-vanilla-q6k-32g",
    "inkling": "iq3-dflash2",
    "inkling-nvfp4": "nvfp4-dflash2-32g",
    "muse": "muse-glimmer-basalt",
    "muse-1.5": "muse-glimmer-basalt",
    "muse-glimmer": "muse-glimmer-basalt",
    "muse-glimmer-1.5": "muse-glimmer-basalt",
    "glimmer": "muse-glimmer-basalt",
    "glimmer-1.5": "muse-glimmer-basalt",
    "muse-basalt": "muse-glimmer-basalt",
    "muse-official": "muse-glimmer-official-q4",
    "muse-q4": "muse-glimmer-official-q4",
    "muse-q6": "muse-glimmer-q6xl",
    "muse-fast": "muse-glimmer-fast-iq3",
    "muse-iq3": "muse-glimmer-fast-iq3",
    "muse-iq2": "muse-glimmer-fast-iq2",
    "muse-coder": "muse-glimmer-coder-q4",
    "muse-fable": "muse-glimmer-coder-q4",
    "muse-uncensored": "muse-glimmer-basalt-uncensored",
    "muse-openuncensored": "muse-glimmer-basalt-openuncensored",
    "betta": "amuse-glummer-30b-v1-basalt",
    "betta-30b-v1e": "amuse-glummer-30b-v1-basalt",
    "betta-30b-v1e-basalt": "amuse-glummer-30b-v1-basalt",
    "amuse-glummer": "amuse-glummer-30b-v1-basalt",
    "amuse-glummer-30b-v1": "amuse-glummer-30b-v1-basalt",
    "amuse-glummer-basalt": "amuse-glummer-30b-v1-basalt",
    "amuse-glummer-q6k": "amuse-glummer-30b-v1-q6k",
    "amuse-glummer-q4km": "amuse-glummer-30b-v1-q4km",
    "amuse-glummer-q4": "amuse-glummer-30b-v1-q4km",
    "amuse-glummer-iq3": "amuse-glummer-30b-v1-iq3",
    "amuse-glummer-iq2": "amuse-glummer-30b-v1-iq2",
    "muse-abliterated": "muse-glimmer-basalt-abliterated",
    "muse-uncensored-q4": "muse-glimmer-uncensored-q4",
    "muse-uncensored-iq3": "muse-glimmer-uncensored-iq3",
    "muse-uncensored-q6": "muse-glimmer-uncensored-q6k",
    "muse-uncensored-iq2": "muse-glimmer-uncensored-iq2",
    "muse-uncensored-gsq": "muse-glimmer-uncensored-gsq-iq2",
    "muse-atomic": "muse-glimmer-basalt-atomic",
    "muse-strata": "muse-glimmer-strata-iq3xxs",
    "muse-strata-atomic": "muse-glimmer-strata-atomic-iq3",
    "muse-heretic": "muse-glimmer-heretic-iq4",
    "muse-cyber": "muse-glimmer-cyberdefend-q4",
    "cyberdefend": "muse-glimmer-cyberdefend-q4",
    "mistral5": "mistral5-nano-basalt",
    "mistral-5": "mistral5-nano-basalt",
    "mistral5-nano": "mistral5-nano-basalt",
    "mistral-5-nano": "mistral5-nano-basalt",
    "nemochonk": "mistral5-nano-basalt",
    "nemochonk-nano": "mistral5-nano-basalt",
    "mistral5-basalt": "mistral5-nano-basalt",
    "mistral5-official": "mistral5-nano-official-mxfp4",
    "mistral5-mxfp4": "mistral5-nano-official-mxfp4",
    "mistral5-gsq": "mistral5-nano-fast-gsq-iq3",
    "mistral5-iq3": "mistral5-nano-fast-gsq-iq3",
    "mistral5-iq2xs": "mistral5-nano-gsq-iq2xs",
    "mistral5-fast": "mistral5-nano-fast-iq2",
    "mistral5-iq2": "mistral5-nano-fast-iq2",
    "mistral5-concise": "mistral5-nano-concise-q2k",
    "concise": "mistral5-nano-concise-q2k",
    "mistral5-uncensored": "mistral5-nano-basalt-uncensored",
    "mistral5-heretic": "mistral5-nano-basalt-heretic",
    "mistral5-uncensored-q3": "mistral5-nano-uncensored-q3km",
    "mistral5-uncensored-iq2": "mistral5-nano-uncensored-iq2",
    "mistral5-heretic-iq3": "mistral5-nano-heretic-iq3",
    "mistral5-cyber": "mistral5-nano-basalt-derisked",
    "mistral5-derisked": "mistral5-nano-basalt-derisked",
    "mistral5-cyber-iq3": "mistral5-nano-cyber-derisked-iq3",
    "mistral5-cyber-iq2": "mistral5-nano-cyber-derisked-iq2",
}

SPEC_EXPLAINED: dict[str, str] = {
    "ngram-mod,draft-mtp": "Combines zero-VRAM prompt n-gram drafting for edits with the Gemma 4 MTP head for novel tokens.",
    "draft-mtp": "MTP drafter proposes tokens per round verified by the target model (exact output preserved).",
    "draft-dflash": "DFlash block drafter for Gemma 4 (fast on code, uses ~3 GiB VRAM).",
    "draft-dflash2": "DFlash2 5-layer block-diffusion drafter with exact F16 draft KV (up to 7 tokens/round).",
    "ngram-mod,draft-dflash2": "Prompt ngram-mod for edits stacked with DFlash2 block-diffusion drafter (exact F16 draft KV).",
    "ngram-mod,draft-dspark": "Prompt ngram-mod stacked with lightweight DSpark Markov drafter (up to 5 tokens/round).",
    "ngram-mod": "Zero-VRAM prompt n-gram speculative decoding — accelerates edits and quotes.",
    "dspine": "Native q27 DSpine Block 16 adaptive speculative decoder (4-16 tokens/round).",
    "dflash2": "Native q27 DFlash2 Block 8 speculative decoder (great for 4+ concurrent lanes).",
    "mtp": "Native Qwen4 MTP draft head proposing speculative tokens verified by the target model.",
    "none": "Speculative decoding disabled. Every token is one full forward pass.",
}


def resolve_model_id(raw_id: str) -> str:
    """Resolve legacy aliases and normalize a model key (leaving 'local:...' untouched)."""
    if not raw_id:
        return ""
    cleaned = raw_id.strip()
    if cleaned.startswith("local:"):
        return cleaned
    return MODEL_ALIASES.get(cleaned.lower(), MODEL_ALIASES.get(cleaned, cleaned))


def _converted_muse(item: dict) -> dict:
    basalt = item["engine"] == "basalt"
    engine = "Basalt" if basalt else "Strata"
    name = f"{item['name']} ({item['quant']})"
    spec = MODELS[basalt_engine.KEY_MUSE_OFFICIAL if basalt else "muse-glimmer-strata-iq3xxs"]
    return {
        **spec, "id": item["id"], "api_model_id": item["id"], "local_meta": item,
        "is_local": True, "source_family": "local", "category": "local", "tier": "local",
        "title": f"{name} · {engine}", "short": f"{engine} · {item['name'][:30]}",
        "label": f"[Local] {name} · {engine}", "variant": name, "badge": f"Local {engine}",
        "quant_badge": "NVFP4" if basalt else item["quant"], "quality_label": f"From {item['quant']} GGUF",
        "path": item["path"], "bytes": item.get("bytes", spec["bytes"]) if basalt else item["source"]["bytes"],
        "tagline": "Local NVFP4 pack with DFlash-2 and vision." if basalt else "Strata Glimmer reads your GGUF in place.",
        "why_choose": "Uses your GGUF text weights and the official Muse tokenizer, scales, vision and drafter."
                      if basalt else "Uses the original weights without an extra copy or requantization.",
        "best_for": "NVIDIA Blackwell GPUs." if basalt else "Supported CUDA or HIP GPUs.",
        "tradeoff": "Requantization can reduce quality." if basalt else "The source GGUF must remain available.",
        **({} if basalt else {"target": item["source"]["id"], "min_vram_gib": 6}),
    }


def get_model(model_id: str, library: LocalLibrary | None = None) -> dict | None:
    """Return metadata dict for any curated model ID or discovered local GGUF ('local:...')."""
    mid = resolve_model_id(model_id)
    if mid in MODELS:
        return dict(MODELS[mid], id=mid)
    if library is not None and mid.startswith(("basalt-muse-", "strata-muse-")):
        item = library.find_model(mid)
        if item and item.get("engine") in ("basalt", "strata"):
            return _converted_muse(item)
    if mid.startswith("local:") and library is not None:
        lm = library.find_model(mid)
        if lm:
            arch = lm.get("architecture") or ""
            is_muse_arch = arch in ("muse_glimmer", "museglimmer", "muse-glimmer")
            is_m5_arch = arch == "nemochonk"
            family = (
                "mistral5" if is_m5_arch
                else ("muse" if is_muse_arch
                else ("inkling" if arch == "inkling2_loop" else ("gemma4" if arch == "gemma4" else "local")))
            )
            engine = (
                "llama_mistral5" if is_m5_arch
                else ("llama_muse" if is_muse_arch
                else ("llama_inkling" if arch == "inkling2_loop" else ("llama_gemma" if arch == "gemma4" else "llama_local")))
            )
            api_id = (
                "mistral-5-nano" if is_m5_arch
                else ("muse-glimmer-1.5" if is_muse_arch
                else ("inkling-2-mini" if arch == "inkling2_loop" else ("gemma-4" if arch == "gemma4" else lm.get("id", "local-model").replace("local:", ""))))
            )
            geom_d = lm.get("geometry") or {}
            return {
                "id": mid,
                "family": family,
                "source_family": "local",
                "engine": engine,
                "category": "local",
                "tone": "accent",
                "short": lm.get("name", mid)[:30],
                "title": lm.get("name") or lm.get("filename") or mid,
                "quant_badge": lm.get("quant") or "GGUF",
                "badge": "Local GGUF",
                "label": f"[Local] {lm.get('name', mid)} ({lm.get('quant') or 'GGUF'})",
                "tier": "local",
                "api_model_id": api_id,
                "context": int(geom_d.get("context_length") or 131072),
                "max_slots": 4,
                "bytes": int(lm.get("bytes") or 0),
                "variant": f"{lm.get('name', mid)} ({lm.get('quant') or 'GGUF'})",
                "quality_label": f"Local {lm.get('quant') or 'GGUF'} ({lm.get('gb', 0)} GB)",
                "tagline": f"Local GGUF from {Path(lm['path']).parent} ({lm.get('architecture') or 'gguf'}).",
                "why_choose": "Loaded directly in-place from your local drive with zero copying and automatic drafter/vision pairing.",
                "best_for": "Running your own community fine-tunes, imatrix quants, or custom GGUF models.",
                "tradeoff": "VRAM and context limits are read directly from the GGUF header.",
                "local_meta": lm,
                "is_local": True,
                "path": lm["path"],
                "default_profile": "gemma4-balanced",
            }
    return None


def family_of(model_id: str, library: LocalLibrary | None = None) -> str:
    spec = get_model(model_id, library)
    if spec:
        return str(spec["family"])
    return "gemma4"


def engine_of(model_id: str, library: LocalLibrary | None = None) -> str:
    spec = get_model(model_id, library)
    if spec:
        return str(spec["engine"])
    return "llama_gemma"


def model_api_id(model_id: str, library: LocalLibrary | None = None) -> str:
    spec = get_model(model_id, library)
    if spec and spec.get("api_model_id"):
        return str(spec["api_model_id"])
    return "ai-station"


def subagent_api_id(model_id: str, library: LocalLibrary | None = None) -> str:
    return model_api_id(model_id, library) + "-subagent"


def geometry_for_model(model_id: str, local_meta: dict | None = None) -> ModelGeometry:
    """Return exact ModelGeometry for a curated Gemma 4 / Inkling preset or a local GGUF."""
    if local_meta and isinstance(local_meta.get("geometry"), dict):
        g = local_meta["geometry"]
        return ModelGeometry(
            family=str(g.get("family") or "GGUF"),
            embedding_length=int(g.get("embedding_length") or 5376),
            block_count=int(g.get("block_count") or 60),
            context_length=int(g.get("context_length") or 131_072),
            n_full_kv_layers=int(g.get("n_full_kv_layers") or 10),
            # Zero is explicit for dense local models without sliding-window attention.
            n_swa_kv_layers=int(g.get("n_swa_kv_layers", 50)),
            full_kv_heads=int(g.get("full_kv_heads") or 4),
            swa_kv_heads=int(g.get("swa_kv_heads", 16)),
            head_dim_full=int(g.get("head_dim_full") or 512),
            head_dim_swa=int(g.get("head_dim_swa", 256)),
            sliding_window=int(g.get("sliding_window", 1024)),
            shared_kv_layers=int(g.get("shared_kv_layers") or 0),
            expert_count=int(g.get("expert_count") or 0),
            expert_used_count=int(g.get("expert_used_count") or 0),
            cpu_only_bytes=int(g.get("cpu_only_bytes") or 0),
        )
    mid = resolve_model_id(model_id)
    spec = MODELS.get(mid)
    if spec:
        if spec.get("geom") and spec["geom"] in KNOWN_GEOMETRIES:
            return KNOWN_GEOMETRIES[spec["geom"]]
        if spec.get("family") == "mistral5":
            return KNOWN_GEOMETRIES["mistral-5-nano"]
        if spec.get("family") == "muse":
            return KNOWN_GEOMETRIES["muse-glimmer-1.5"]
        if spec.get("family") == "inkling":
            return KNOWN_GEOMETRIES["inkling2-mini"]
    return KNOWN_GEOMETRIES["31b"]


def list_models_by_family(family: str | None = None) -> list[str]:
    if not family or family == "all":
        return list(MODELS.keys())
    return [k for k, v in MODELS.items() if v.get("family") == family]
