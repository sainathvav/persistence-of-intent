"""hybrid-intent-drift: where intent lives and why it fades in hybrid agents."""

import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _version() -> str:
    """Git commit of the code (with "-dirty" if tracked files differ from it); "local" outside git."""
    try:
        h = subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=5).stdout.strip()
        if not h:
            return "local"
        dirty = subprocess.run(["git", "-C", str(_ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "local"


CODE_VERSION = _version()
