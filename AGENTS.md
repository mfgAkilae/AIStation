# AGENTS.md — AI Station

- **Project:** Unified pure-Python desktop app & CLI for local LLM engines (Basalt, Strata, q27, llama.cpp), API port `8003`, Dashboard port `8013`, config in `%LOCALAPPDATA%\AIStation` (Windows) / `~/.config/ai-station` (Linux).
- **Zero external Python dependencies:** Keep runtime code Python 3.10+ stdlib-only so PyInstaller (`build-exe.ps1`) and AppImage (`build-linux.py`) builds remain self-contained.
- **Verification:** Run `python -m unittest discover -s tests -v` before committing. Verify engine/VRAM planner changes against `MODELS.md` and `tests/`.
- **Packaging:** Windows installer via `build-exe.ps1`; Linux AppImage via `build-linux.py`; NixOS via `flake.nix`.
- **Zero-copy asset reuse:** Do not silently delete or mutate sibling model folders discovered from scan directories.
