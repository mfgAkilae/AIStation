---
title: Use upstream Basalt by default and keep our patched build for Loop and GLM
author: MfgAkilae
date: 2027-01-02
branch: feat/engines-2027-01
cost: { minutes: 65, tokens: 542732 }
id: l-cb99d5fc
scope: repo
status: active
src: agent
touches:
  - ai_station/engines/basalt.py
  - ai_station/engines/strata.py
---

## Decided
Upstream Basalt is now the default for Qwen4, Mistral 5 and Muse. Our patched build stays for Looped-Qwen4 and for every GLM-5 pack. A higher upstream version number must never move GLM away from it: upstream lacks the GLM route flags and cannot load EXL3 packs.

AMD accepts any Strata engine from 0.1.89 on, not only the pinned one. Otherwise every new pin would force AMD users into a large download although their engine works.

## Tried and ruled out
- Porting our patch to Basalt 0.12.0: 49 files conflict, mostly in the Qwen4 verify and prefill code. That is a project of its own.
- Judging Mistral 5 speed from one run per prompt, or while something compiles: its experts run on the CPU, and the numbers vary by a factor of two. With a warm-up round and medians, 0.12.0 writes faster than our build but reads long prompts 8 to 22 % slower.

## Watch out
Strata now looks for a graphics card before it reads the arguments, when started through Control. To check AMD arguments on a PC without a Radeon, call the engine itself and compare with a made-up flag: that exits with code 2, accepted arguments end with the missing card.
No inference on an AMD card was run for this change.
The dashboard tests fail in Chrome's shutdown while the machine is fully loaded. Repeat them on an idle one.

In the code: `find_runtime`, `install` and `LOOP_BUILD` in `ai_station/engines/basalt.py`, `HIP_MIN_VERSION` in `ai_station/engines/strata.py`. The custom llama.cpp build is pinned by commit in `LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT`.
