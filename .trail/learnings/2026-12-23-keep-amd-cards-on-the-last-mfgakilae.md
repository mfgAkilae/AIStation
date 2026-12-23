---
title: Keep AMD cards on the last Strata release that still contains q4-lite
author: MfgAkilae
date: 2026-12-23
branch: fix/amd-strata-engine
cost: { minutes: 41, tokens: 242910 }
id: l-e4a79d57
scope: repo
status: active
src: agent
touches:
  - README.md
  - ai_station/__init__.py
  - flake.nix
  - windows/ai-station.iss
  - tests/test_engines_and_supervisor.py
  - tests/test_dashboard_browser.py
  - ".github/workflows/ci.yml"
  - ".github/workflows/release.yml"
  - AGENTS.md
  - build-exe.ps1
---

## Decided
AMD cards stay on Strata 0.2.33 with engine 0.1.83. An engine from Strata 0.2.34 or later is ignored on AMD, even when the user installed it through the engine updates, and the pinned pair is used or downloaded instead. Our AMD route still starts the separate q4-lite program for several slots and for Loop, and upstream removed that program in 0.2.34 while the package kept its old name.

An RX 6800 XT tester reported that Strata Compact failed to start with an engine that was not available. The route choice only checked whether the main engine was missing, not whether q4-lite was missing.

## Tried and ruled out
Relying on the feed: it offered the incomplete AMD packages for a few days and offers nothing for these cards now, so the installed base differs from what a fresh check shows.

## Watch out
Beta versions have to go through the full test suite with the beta version number. The installer script, the update channel default and the README check all behave differently for a version with a suffix.
Moving AMD to the single main engine means changing slots, Loop, memory flags and Control together, and needs a real AMD card to test.

In the code: _engine_usable and resolve_runtime in ai_station/engines/strata.py, strata_release in ai_station/engine_releases.py.
