#!/usr/bin/env python3
"""Entrypoint for AI Station (source checkout & PyInstaller executable)."""

from __future__ import annotations

import sys

from ai_station.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
