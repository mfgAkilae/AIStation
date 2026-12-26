---
title: Check Muse token tables and scalar normalization before converting fine-tunes
author: MfgAkilae
date: 2026-12-26
branch: feat/gguf-engine-converter
id: l-dc7b746f
scope: repo
status: active
src: agent
touches:
  - ai_station/conversion.py
  - ai_station/converted.py
  - ai_station/engines/betta.py
  - tests/test_converters.py
  - ai_station/engines/basalt.py
  - ai_station/engines/basalt_ista.py
---

## Decided
For local Muse Glimmer 1.5 30B conversions, reuse the official pack's calibrated scales, DFlash-2 and vision and check the vocabulary and merges exactly before packing. Preserve a matching fine-tune's own chat template. The GGUF and Basalt tokenizer pre-tokenizer names and add_bos flags differ even with identical tokens and merges.

## Tried and ruled out
Basalt 0.10.0's general --gguf dispatcher does not include Muse Glimmer. Its native Muse path expects a checkpoint. Do not feed it a GGUF or silently replace the fine-tune with a curated model.

## Watch out
The Q and K normalization vectors are scalar constants in the Basalt engine. All 52 layers in the local Amuse Q6_K and both inspected AtomicChat IQ3 GGUFs have Q = 3.87 and K = 1.0. Other values cannot be copied to this pack layout. Only the four centered per-layer RMSNorm vectors need their offset removed.

In the code: ai_station/engines/betta.py, validate_source and matrix_chunks. The real mixed Q6_K/Q8_0 input passed output section verification, Basalt --gpu-plan and two Chat Completions requests on an RTX 5090 at 8192 context.
