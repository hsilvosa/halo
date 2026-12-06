"""Compatibility shim forwarding to `projects.liveclaim.modal_jobs.modal_push_checkpoint_hf`."""

from __future__ import annotations

import projects.liveclaim.modal_jobs.modal_push_checkpoint_hf as _impl
from projects.liveclaim.modal_jobs.modal_push_checkpoint_hf import *  # noqa: F401,F403

# Preserve access to private helpers imported by tests or scripts
for _k in dir(_impl):
    if not _k.startswith("__") and _k not in globals():
        globals()[_k] = getattr(_impl, _k)

if __name__ == "__main__":
    _impl.main()
