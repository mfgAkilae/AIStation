---
title: Replace only the edited matrices when moving an uncensored Muse GGUF onto the official NVFP4 pack
author: MfgAkilae
date: 2026-12-23
branch: feat/atomic-muse-and-release-gate
cost: { minutes: 1, tokens: 4743 }
id: l-44ce6086
scope: repo
status: active
src: agent
touches:
  - ai_station/engines/betta.py
  - ai_station/engines/basalt.py
  - ai_station/catalog.py
---

## Decided
Take the official Muse pack and swap in only the 105 matrices that the AtomicChat ablation edits, requantized from its Q8_0 file. Everything else stays bit-identical to Meta's quantization-aware weights. This works because the unedited matrices of that Q8_0 differ from Meta's pack by 9.5 percent, which is the rounding error of NVFP4 alone, so both come from practically the same weights. After requantizing, 13.5 percent of the refusal component is left, against 10 percent in the Q8_0 itself.

## Tried and ruled out
- Applying the 8.6 MB LoRA directly to the NVFP4 pack would save the 29.6 GB download. The pack's values already sit on the 4-bit grid and a rank-1 change is far smaller than one step, so rounding should undo most of it. Reasoned, not measured.
- Requantizing all text weights, as Betta needs, would give up Meta's tuned rounding for nothing.

## Watch out
AtomicChat replaces files in place. The first build still refused at the highest reasoning effort and was rebuilt under the same file names on 2026-12-19, so our pinned revision silently kept the old edit. Compare the pinned revision with the repository before building on it.
Before reusing this for another GGUF, compare its unedited matrices with the official pack row by row. A result far above the rounding error means a different base or row order.

In the code: SOURCES in ai_station/engines/betta.py lists the tensors each source replaces.
