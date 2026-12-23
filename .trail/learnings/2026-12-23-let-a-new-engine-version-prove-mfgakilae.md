---
title: Let a new engine version prove itself per model family before the old one goes
author: MfgAkilae
date: 2026-12-23
branch: feat/safe-engine-updates
cost: { minutes: 57, tokens: 440071 }
id: l-346c8644
scope: repo
status: active
src: agent
touches:
  - ai_station/__init__.py
  - flake.nix
  - windows/ai-station.iss
  - ai_station/engines/strata.py
  - MODELS.md
  - README.md
  - ai_station/autotune.py
  - ai_station/catalog.py
  - ai_station/engine_releases.py
  - ai_station/metrics.py
---

## Decided
A new engine version has to earn its place. Before activation it is compared with the version in use, for every installed model. At its first start per model family it gives one short test answer, and if it fails, the supervisor starts the same model on the last working version in the same go. Stephan chose the family as the unit, not the single model, and wants old versions deleted only after a dialog that appears once the current version has answered a model.

The new version is blamed only if the old one then works. That keeps driver, setting and model problems from marking a good engine as bad.

## Tried and ruled out
- Checking the new version against a fixed list of needed arguments: it rejects engines for arguments our runner scripts consume themselves. Comparing with the version in use avoids that.
- Letting the engine parse our arguments without a model: every engine orders this differently and some touch the GPU first.
- Deleting old versions automatically: the stored state never said which of 26 old llama.cpp builds had worked, and a damaged state file would have made all of them look unused.
- Renaming a folder as proof that nothing uses it: Windows lets you rename the folder of a running program. Opening the program files for writing is the reliable test.

## Watch out
The supervisor lock is not reentrant. Reading the log inside it hung every failed start until a test with real processes caught it.
An HTTP answer proves nothing if another process already owned the port, so the port has to be free before a trial.
The check cannot see slower or worse answers. GLM packs in EXL3 format still need our own patched Basalt build.

In the code: `runtime_store.py`, `engine_trial.py`, `engine_preflight.py`, `Supervisor.start`, `Pool._activate`, `tests/test_engine_trial.py`.
