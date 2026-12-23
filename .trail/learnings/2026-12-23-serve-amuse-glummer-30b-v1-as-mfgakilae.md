---
title: Serve Amuse Glummer 30B v1 as a direct ModelOpt Basalt pack and gate Muse conversions
author: MfgAkilae
date: 2026-12-23
branch: main
id: l-73512036
scope: repo
status: active
src: agent
touches:
  - ai_station/engines/basalt.py
  - ai_station/provision.py
  - ai_station/catalog.py
  - tests/test_muse_glimmer.py
  - tests/test_catalog_and_vram.py
  - MODELS.md
  - README.md
---

## Decided
Replace the preview Betta 30B v1e local Q8_0 requantization with the direct ModelOpt NVFP4 Basalt pack for TheDrummer/Amuse-Glummer-30B-v1 (`waldie/Amuse-Glummer-30B-v1-NVFP4-Basalt`, 19.3 GB) alongside `bartowski` imatrix GGUFs (`Q6_K`, `Q4_K_M`, `IQ3_XXS`, `IQ2_S`). `Amuse-Glummer-30B-v1` is the public release of `Betta-30B-v1e`, and byte checks against `meta-models/Muse-Glimmer-1.5-30B` confirmed `embed_tokens`, `lm_head`, layer norms, and the vision tower are untouched in the fine-tune while `waldie`'s pack carries ModelOpt-calibrated `input_scale` values (e.g. `blk.0.ffn_down.input_scale` 0.0614 vs Meta's 0.1949), Meta DFlash-2, and TheDrummer's `medium`-effort `chat_template.jinja`.

## Tried and ruled out
- Keeping `betta-30b-v1e-basalt` as a separate 90 GB local Q8_0 requantization: duplicates the same fine-tune under its preview name and reuses Meta's uncalibrated activation scales instead of ModelOpt scales calibrated on the fine-tune. Redirect `betta`, `betta-30b-v1e`, and `betta-30b-v1e-basalt` aliases to `amuse-glummer-30b-v1-basalt` instead.

## Watch out
- Not every Basalt Muse Glimmer entry is a local checkpoint/GGUF conversion anymore. Gate local conversion and checkpoint shard checks on `is_muse_checkpoint_build()` (mirroring `is_mistral5_checkpoint_build()`) so direct single-file `.basalt` packs download straight from Hugging Face without requiring `tools/convert/` or the official base pack.
- Keep `ai_station/engines/betta.py` and its `betta` `SOURCES` entry intact: `muse-glimmer-basalt-atomic` still uses `betta.py`, and `tests/test_converters.py` exercises both full-text and partial-matrix replacement paths.

In the code: `KEY_MUSE_AMUSE_GLUMMER` and `is_muse_checkpoint_build` in `ai_station/engines/basalt.py`, `_basalt_assets` / `_fetch_basalt` in `ai_station/provision.py`, `MUSE_AMUSE_GGUF_REPO` / `_muse_models` / `MODEL_ALIASES` in `ai_station/catalog.py`.
