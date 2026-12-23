# AGENTS.md — AI Station

- **Project:** Unified pure-Python desktop app & CLI for local LLM engines (Basalt, Strata, q27, llama.cpp), API port `8003`, Dashboard port `8013`, config in `%LOCALAPPDATA%\AIStation` (Windows) / `~/.config/ai-station` (Linux).
- **Zero external Python dependencies:** Keep runtime code Python 3.10+ stdlib-only so PyInstaller (`build-exe.ps1`) and AppImage (`build-linux.py`) builds remain self-contained.
- **Verification:** Run `python -m tests` (parallel, one process per module) and `uvx ruff@0.17.8 check .` before committing. Verify engine/VRAM planner changes against `MODELS.md` and `tests/`.
- **Dashboard:** `ai_station/dashboard.html`, `.css` and `.js` are served as they are, without a build step. `tests/test_dashboard_browser.py` drives them in headless Chrome or Edge.
- **Skipped tests:** `python -m tests` lists skipped tests with their reason. `--no-skips` turns them into failures. The converter tests need NumPy, which the app itself must not import.
- **Packaging:** Windows installer via `build-exe.ps1`; Linux AppImage via `build-linux.py`; NixOS via `flake.nix`.
- **Zero-copy asset reuse:** Do not silently delete or mutate sibling model folders discovered from scan directories.
- **Autonomous Commit, Push & Release:** After verification passes on user-facing fixes or features, finish by committing, bumping the patch/minor version (`ai_station/__init__.py`, `README.md`, `flake.nix`, `windows/ai-station.iss`) in a `chore(release): bump version to vX.Y.Z` commit, fast-forwarding `main`, tagging `vX.Y.Z`, and pushing `main` + tag to `origin`. Wait for `.github/workflows/ci.yml` and `.github/workflows/release.yml` to succeed and confirm the published GitHub Release assets (`.exe`, `.AppImage`, `.sha256`).
