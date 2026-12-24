---
title: "Park only the files an engine reads again, and show a model that is not kept in RAM as a hint"
author: MfgAkilae
date: 2026-12-24
branch: main
cost: { minutes: 26, tokens: 803606 }
id: l-87d0007d
scope: repo
status: active
src: agent
touches:
  - ai_station/__init__.py
  - flake.nix
  - windows/ai-station.iss
  - ai_station/engines/strata.py
  - ai_station/model_pool.py
  - ai_station/wddm.py
  - docs/model-pool.md
  - tests/test_model_pool.py
  - tests/test_radeon_vulkan_and_telemetry.py
  - tests/test_strata.py
---

## Decided
The list of files to keep in RAM follows the running plan. The converted vision file counts only with Vision on, and Strata's large lookup table counts only when Strata reads it through the system's file cache. By default it reads past that cache, so keeping 11 to 20 GiB of it in RAM gained nothing and pushed many PCs over the limit.
A model that cannot stay in RAM is unloaded correctly. The dashboard says so with the numbers and no longer calls it an engine error.

## Tried and ruled out
Skipping every missing file. That would hide a deleted weight file.

## Watch out
Our fake Strata install created the vision file every time, while real installs only have it with Vision on. The tests stayed green for that reason. Fixtures should leave out what the default settings do not create.

In the code: weight_paths in ai_station/model_pool.py, park_notes, _create_fake_strata_install in tests/test_strata.py. Upstream: --ple-io in Strata's docs/DETAILS.md.
