---
title: "Wait for the engine process itself, not its launcher, before planning the next model load"
author: MfgAkilae
date: 2026-12-21
branch: fix/trustworthy-measurements
id: l-ae8eeed9
scope: repo
status: active
src: agent
---

## Decided
After a stop, the pool waits until every process of the stopped engine has really ended, then reads free VRAM and plans the next load. The launcher ends within milliseconds, but Windows needs about 35 seconds to tear down a 165 GB GLM engine and keeps its RAM and part of its VRAM charged until then. Always waiting costs 3 to 4 seconds on swaps away from an 80 GB engine. Planning earlier can pick a smaller context or fail outright, so correctness won.

Autotuning keeps the unchanged launch unless a variant wins by more than 5 percent or the measured spread. Single samples crowned noise.

## Tried and ruled out
- Counting active processes in the Windows job object: it reports zero immediately after termination.
- A fixed three second retry after an eviction: too short for engines with large host memory.
- Reproducing 17 consecutive load failures that followed a GLM benchmark: two runs in the same order loaded every model. The early planning fits the pattern but is not proven as the cause. 2.1.1 logs the underlying error, so check station.log if it happens again.

## Watch out
Signalled process handles are the reliable sign that memory is back. Measure with a grandchild process that holds real memory, because a small one ends too fast to show the gap.

In the code: `supervisor.exiting()`, `_WinJobObject._track_members`, `Pool._await_exit`, `measured.improves`.
