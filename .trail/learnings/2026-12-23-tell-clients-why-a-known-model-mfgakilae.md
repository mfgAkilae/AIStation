---
title: "Tell clients why a known model is missing, because an update that raises engine needs looks like a renamed API"
author: MfgAkilae
date: 2026-12-23
branch: main
cost: { minutes: 1, tokens: 3488 }
id: l-3950c6c7
scope: repo
status: active
src: agent
touches:
  - ai_station/model_pool.py
  - ai_station/provision.py
  - ai_station/setup.py
---

## Decided
The pool serves ready models only. An update that requires a newer engine or a local conversion therefore takes installed models out of the API until their setup ran, while clients keep the names. So the error names what is missing and the dashboard offers the setup. The setup never starts on its own, because it downloads files and fills disk space.
Names of replaced models lead to their successor. A list of all released names guards that.

## Tried and ruled out
- A renamed API ID, the first guess. Across 89 releases no published name had disappeared. Installing the old release's files and opening them with the new version showed the real cause quickly.
- Status 503 for a model that needs setup. Clients retry that on their own, although only the user can fix it.

## Watch out
Raising a pinned engine for one platform affects everyone on that platform until they run the setup. Say so in the release notes.
Strata's release number differs from the version inside the engine: 0.2.33 contains 0.1.83. Our checks compare the inner one.

In the code: explain_missing and _resolve_request_locked in ai_station/model_pool.py, setup_needed in ai_station/provision.py, tests/released_models.txt.
