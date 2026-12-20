---
title: Verify rotary row order and centered norms before repacking Muse derivatives
author: MfgAkilae
date: 2026-12-20
branch: feat/betta-basalt
id: l-3f3a71d8
scope: repo
status: active
src: agent
touches:
  - MODELS.md
  - README.md
  - ai_station/__init__.py
  - ai_station/catalog.py
  - ai_station/engines/basalt.py
  - ai_station/provision.py
  - build-exe.ps1
  - flake.nix
  - tests/test_catalog_and_vram.py
  - tests/test_muse_glimmer.py
---

## Decided
Validate the tensor layout against the official pack before converting another Muse GGUF. For BeaverAI Betta, row correlation against the base identified a rotary permutation even in global attention layers. The four layer norms differed by one, while the final norm did not.

## Tried and ruled out
The stock Muse converter consumes ModelOpt checkpoints. Direct copying from GGUF would leave Q/K rows in the wrong order. Rows 1 and 2 of the first Q projection matched rows 64 and 1 of the base. Gate and V matched in order.

## Watch out
Do not generalize this mapping to other GGUF exports without checking the exporter and norm conventions.

In the code:
- ai_station/engines/betta.py validates the pinned input before converting it.
- Verification used the automatic pool on an RTX 5090 with two real chat requests.
