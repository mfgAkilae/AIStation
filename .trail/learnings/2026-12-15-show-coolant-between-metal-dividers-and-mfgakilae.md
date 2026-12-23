---
title: Show coolant between metal dividers and keep inferred motion separate from measured flow
author: MfgAkilae
date: 2026-12-15
branch: feat/water-cooled-gpu
id: l-befabe8f
scope: repo
status: active
src: agent
touches:
  - ai_station/dashboard.html
  - ai_station/cooling.py
---

## Decided
Fill the complete cavity inside the seal because an illuminated cooler photo shows that the silver ridges divide wetted chambers. Leave those lands and the opaque jet cover uncolored.

## Tried and ruled out
Tracing a cyan line along the conspicuous silver perimeter missed the inlet feeding the central jet and made a filled cavity look like tubing. The front views in the Alphacool installation drawings label the left port IN and the right port OUT. They do not establish every concealed streamline.

## Watch out
A loop thermometer can exist without a flow meter. Never interpret an absent flow sample as a stopped pump. Zero is a real measurement and must stop motion.

In the code: ai_station/dashboard.html uses coreCavity and refCavity to mask both waterVolume and flowRoute. Keep renderGpuArt in ai_station/dashboard.js aligned with the corresponding artwork and preserve the distinction between absent and zero flow_lph in ai_station/cooling.py.
