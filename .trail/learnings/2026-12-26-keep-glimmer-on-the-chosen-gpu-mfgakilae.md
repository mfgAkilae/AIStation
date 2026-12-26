---
title: Keep Glimmer on the chosen GPU and leave headroom for chat
author: MfgAkilae
date: 2026-12-26
branch: main
id: l-34488677
scope: repo
status: active
src: agent
touches:
  - MODELS.md
  - README.md
  - ai_station/app.py
  - ai_station/autotune.py
  - ai_station/catalog.py
  - ai_station/config.py
  - ai_station/dashboard.html
  - ai_station/dashboard.js
  - ai_station/engines/strata.py
  - ai_station/engines/strata_runner.py
---

## Decided
Keep native Glimmer and Qwen4 installations independent. Let Control export the Glimmer tokenizer from the selected GGUF. For a 12 GB NVIDIA card use AtomicChat IQ3_S_RCO with a single slot and automatic KV. Prefer the extra headroom for a chat session.

## Tried and ruled out
In the Windows 3080 Ti runs, forcing DFlash-2 reduced short-prompt decode to 6.2 tokens/s at 32K. Regular IQ3_S lost most of its throughput even after reducing context. With a 14,513-token prompt the 10.65 GB RCO and 11.14 GB IQ3_XXS files were both near 48 tokens/s. The RCO file left about 316 MiB more VRAM free.

## Watch out
A successful CUDA request on the intended GPU can coincide with Control reading sensors on the first adapter. Control's monitor needs the numeric physical index because its visible device parser cannot interpret the UUID. The engine process can still be isolated by UUID. Verify the process placement and the monitor separately. Also check the pinned DFlash file by revision, as upstream reused its filename for a different payload.

In the code: ai_station/engines/glimmer.py, ai_station/engines/strata.py, ai_station/engines/strata_runner.py, tests/test_strata_glimmer.py and MODELS.md. Compare the CUDA process and GPU UUID in nvidia-smi against the numeric gpu in the run profile.
