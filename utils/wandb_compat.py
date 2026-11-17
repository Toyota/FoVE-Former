# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Optional Weights & Biases logging.

``wandb`` is an optional dependency (``uv sync --extra wandb``). When it is not
installed, a no-op stand-in is used so that training and inference run without it.
"""

import warnings
from typing import Any


class _NoOpWandb:
    """Minimal stand-in that accepts the wandb calls used in this repository."""

    def init(self, *args: Any, mode: str = "disabled", **kwargs: Any) -> None:
        if mode != "disabled":
            warnings.warn("wandb is not installed; logging is disabled. "
                          "Install it with `uv sync --extra wandb`.")

    def log(self, *args: Any, **kwargs: Any) -> None:
        return None

    def Image(self, *args: Any, **kwargs: Any) -> None:  # noqa: N802 (mirrors wandb API)
        return None


try:
    import wandb  # type: ignore[import-not-found]
except ImportError:
    wandb = _NoOpWandb()  # type: ignore[assignment]

__all__ = ["wandb"]
