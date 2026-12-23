---
title: "Let Strata choose the Radeon itself, because a Ryzen's integrated graphics is AMD device 0 on Windows"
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
The model pool gives Strata a route when the PC has exactly one Radeon that Strata supports. Other AMD adapters do not count. The pool no longer names a HIP device, so Strata looks for the right card itself, as it already did outside the pool.

A plan that fills the card may exceed the free memory by the rounding of its own number. Before that, about half of all free memory readings rejected a Strata start on AMD and NVIDIA for a few MiB.

## Tried and ruled out
- Only relaxing the count of AMD adapters. The route would appear, but the pool still named device 0. That is the integrated graphics, and Strata never overrides a named device, so the start would have failed one step later.
- Blaming the engine update for the missing model. The report showed the newest engine installed, and setup said ready while the pool had no route. When these two disagree, compare what each check looks at besides the files.

## Watch out
Dashboard numbers and HIP numbers are unrelated. Two supported Radeon cards stay excluded, because nothing tells us which one Strata takes.
Test AMD paths with an integrated Radeon next to the real card. Most desktop Ryzens since the 7000 series have one, and tests with a single Radeon stayed green the whole time.
Strata's device tool runs on any PC and prints what HIP sees, so a Ryzen without a Radeon card is enough to check the numbering.

In the code: pool_cards, backends and _prepare_backend in ai_station/model_pool.py. Upstream: hip_auto_devices and pick_hip_devices in Strata Control, strata-device --list-devices in the engine package.
