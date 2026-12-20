---
title: Match engine devices independently of dashboard GPU indices on mixed hosts
author: MfgAkilae
date: 2026-12-20
branch: feat/multi-vendor-pool
id: l-7e330dd3
scope: repo
status: active
src: agent
touches:
  - README.md
  - ai_station/__init__.py
  - ai_station/app.py
  - ai_station/dashboard.html
  - ai_station/engines/llamacpp.py
  - ai_station/hardware.py
  - ai_station/model_pool.py
  - ai_station/pool_control.py
  - ai_station/supervisor.py
  - docs/model-pool.md
---

## Decided
Match the intended GPU to an unambiguous entry from the engine device list. On a mixed Windows host, the actual Radeon was dashboard GPU 2 but Vulkan1. The RTX cards appeared in reverse order in Vulkan. Keep the engine selector separate from the telemetry index.

## Tried and ruled out
Using the dashboard index directly would have placed a Radeon request on the 5090. Fuzzy name matching can also pick the wrong card when several adapters have similar names.

## Watch out
A successful response alone does not establish correct placement. Verify the device list, backend, and selected worker. The automatic test used an isolated installation with only a Vulkan engine and repeated inference after RAM parking.

In the code:
- ai_station/engines/llamacpp.py resolve_ggml_device
- ai_station/hardware.py pool_gpus
- tests/test_model_pool.py MultiVendorTests
