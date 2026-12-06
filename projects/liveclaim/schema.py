"""Compatibility shim forwarding to `projects.liveclaim.core.schema`."""

from __future__ import annotations

import projects.liveclaim.core.schema as _impl
from projects.liveclaim.core.schema import *  # noqa: F401,F403

# Preserve access to private helpers imported by tests or scripts
for _k in dir(_impl):
    if not _k.startswith("__") and _k not in globals():
        globals()[_k] = getattr(_impl, _k)
