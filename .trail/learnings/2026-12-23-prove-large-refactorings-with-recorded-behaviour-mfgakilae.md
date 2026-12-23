---
title: Prove large refactorings with recorded behaviour and reject truncated shards by size
author: MfgAkilae
date: 2026-12-23
branch: refactor/provisioning-dashboard-tests
cost: { minutes: 53, tokens: 515600 }
id: l-bac3cce4
scope: repo
status: active
src: agent
touches:
  - ai_station/provision.py
  - ai_station/metrics.py
  - ai_station/supervisor.py
  - ai_station/engines/basalt_ista.py
  - ai_station/dashboard.css
  - ai_station/dashboard.js
  - ai_station/dashboard.html
  - ai_station/app.py
  - ".gitattributes"
  - tests/dashboard.py
---

## Decided
Compare the old and the new code on recorded behaviour before splitting a large function. For provisioning, every catalog model was resolved and set up with old and new code across settings, GPUs, plans and cancellation, with downloads and installers replaced by recorders. For the engine metrics, random engine responses were fed to both versions. Both comparisons had to be free of differences before the change counted as done.

A shard that is cut short must be rejected by its byte count. The converter used to slice a memory map, and a slice past the end of a file is silently shorter. When the loss divides evenly by the expert count, the result was a pack with a valid header and shifted experts.

## Tried and ruled out
Starting headless Chrome inside the test isolation: with redirected home folders on Windows it runs but never opens its DevTools port, so every test waited for the timeout. The browser gets the original environment and its own temporary profile instead.

## Watch out
The stand-ins for the Basalt tools prove that our converters are consistent with the pack format as we understand it. They do not prove that a Basalt engine loads the result. Load a real pack after changing a layout.

In the code: tests/basalt_tools, tests/browser.py, raw_bytes in ai_station/engines/basalt_ista.py, _ENGINES in ai_station/provision.py.
