"""Stand-ins for the proprietary Basalt tools, so the weight-pack converters can run where Basalt is not installed."""

from __future__ import annotations

import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

REAL_TOOLS = Path(r"E:\AIStation\engine\basalt-0.7.3-loop2\tools")
# Top-level module names the converters import from a Basalt `tools` folder or from their own folder.
_TOOL_MODULES = ("model_file", "tokenizer", "ggufq", "basalt_ista")


def install(root: Path) -> Path:
    """Copy the stand-ins into `root`/tools and return `root`, which the converters accept as a Basalt root."""
    tools = root / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    for name in ("model_file.py", "tokenizer.py", "ggufq.py"):
        shutil.copyfile(Path(__file__).parent / name, tools / name)
    return root


@contextmanager
def isolated_imports():
    """Undo every sys.path change and every import of a tool module made inside the block."""
    path = sys.path[:]
    saved = {name: sys.modules.pop(name, None) for name in _TOOL_MODULES}
    try:
        yield
    finally:
        sys.path[:] = path
        for name, module in saved.items():
            sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module
