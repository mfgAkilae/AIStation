---
title: Scan sibling model directories once per catalog build to avoid HTTP timeouts
author: MfgAkilae
date: 2026-12-20
branch: feat/automatic-pool-catalog
id: l-99f89657
scope: repo
status: active
src: agent
touches:
  - README.md
  - ai_station/__init__.py
  - ai_station/app.py
  - ai_station/config.py
  - ai_station/dashboard.html
  - ai_station/model_pool.py
  - ai_station/pool_control.py
  - ai_station/provision.py
  - docs/model-pool.md
  - flake.nix
---

## Decided
Share directory discovery across engine probes only for the lifetime of a single catalog build. This bounds filesystem work while keeping newly installed models visible on the next scan.

## Tried and ruled out
Retrying individual HTTP tests masked intermittent timeouts in the full suite. Changing the Python version did not resolve them. Profiling a mock catalog build on Windows showed 418 repeated directory searches and about 35,000 stat calls. One scan per build brought the same catalog down to 0.25 seconds.

## Watch out
A global cache can leak directories between station configurations and miss new installations. Keep the scope local to the operation, including exceptions.

In the code:
- ai_station/config.py catalog_scan
- ai_station/provision.py build_catalog and ai_station/model_pool.py installed_routes
- python -m unittest discover -s tests -v
