---
title: Run AMD on the main Strata engine and let Strata Control choose the card settings
author: MfgAkilae
date: 2026-12-23
branch: feat/amd-strata-main-engine
cost: { minutes: 23, tokens: 258442 }
id: l-fc9b9ae3
scope: repo
status: active
src: agent
touches:
  - ai_station/__init__.py
  - flake.nix
  - windows/ai-station.iss
  - README.md
  - ai_station/autotune.py
  - ai_station/provision.py
  - ai_station/engines/strata.py
  - ai_station/mock.py
  - ai_station/metrics.py
  - ai_station/engine_releases.py
---

## Decided
AMD cards run Compact, Balanced and Ultra on Strata's main engine, also with several slots and with Loop, using Control 0.1.92 with engine 0.1.89. This replaces the earlier decision to stay on Strata 0.2.33. Upstream removed the separate q4-lite program in 0.2.34, so an AMD engine older than the pinned release is ignored even when the user installed it through the engine updates.

We pass only the model files, limits and the wish for slots or Loop. Strata Control adds what depends on the card: growing K/V, batch and Loop flags, and two safety settings for the HIP runtime. Copying those rules into our code would go stale with every Strata release.

## Tried and ruled out
Judging the start only by our own unit tests. They check what we write, not what the engine accepts. Without an AMD card, the useful check was to let the real Control build the command from our configuration and hand it to the real AMD engine. It refuses unknown arguments before it looks for a card, so a wrong flag shows up even on a PC without a Radeon.

## Watch out
No inference on an AMD card was run for this change. Only a tester can confirm speed, memory use and stability.
Windows has one large AMD package for all cards since 0.2.37 and upstream names no card class in it, while Linux still has one package per class.
Beta versions have to go through the full test suite with the beta version number. The installer script, the update channel default and the README check behave differently for a version with a suffix.

In the code: _engine_usable, _package_tag and select_route in ai_station/engines/strata.py, strata_release in ai_station/engine_releases.py.
