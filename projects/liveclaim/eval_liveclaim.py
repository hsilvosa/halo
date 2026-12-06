"""Compatibility shim forwarding to `projects.liveclaim.eval.eval_liveclaim`."""

from __future__ import annotations

import projects.liveclaim.eval.eval_liveclaim as _impl
from projects.liveclaim.eval.eval_liveclaim import *  # noqa: F401,F403

# Preserve access to private helpers imported by tests or scripts
for _k in dir(_impl):
    if not _k.startswith("__") and _k not in globals():
        globals()[_k] = getattr(_impl, _k)

if __name__ == "__main__":
    _impl.main()
