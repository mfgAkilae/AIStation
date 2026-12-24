---
title: "Never count AMD adapters to decide whether Strata can run, and ask Strata which device is which"
author: MfgAkilae
date: 2026-12-23
branch: main
cost: { minutes: 17, tokens: 301109 }
id: l-afd194fc
scope: repo
status: active
src: agent
touches:
  - ai_station/model_pool.py
---

## Decided
Every Radeon that Strata supports gets a route, no matter what other AMD adapters Windows reports. With one usable card, Strata finds it itself. With several, we ask the engine's own device list and need a unique match, as we do for llama.cpp.
Repeated entries of one card are merged by PCI address, so two real cards of the same model stay apart.
A plan that fills the card may exceed the free memory by the rounding of its own number. Before, that rejected about half of all Strata starts on AMD and NVIDIA.

## Tried and ruled out
- The integrated graphics of a Ryzen as the cause of the first report. It fails in the same way, but the reporter's processor has none. Ask for the hardware before naming a cause.
- Relaxing the count alone. The pool still named device 0, which is often the integrated graphics, and Strata never overrides a named device.
- Different settings between setup and pool. Thousands of random combinations showed no difference.

## Watch out
Windows can list a single card several times under different IDs. Several people report this, also with one card. We have not seen it on our own PCs.
Dashboard numbers and HIP numbers are unrelated. Two cards of the same model still fail, with a message that lists them.
Test AMD paths with a second AMD adapter. Tests with a single Radeon stayed green the whole time.

In the code: pool_cards and _prepare_backend in ai_station/model_pool.py, find_hip_device in ai_station/engines/strata.py, merge_repeated_adapters in ai_station/wddm.py. Upstream: pick_hip_devices in Strata Control, strata-device --list-devices.
