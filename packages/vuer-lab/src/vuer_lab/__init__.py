"""Train policies, and run them in simulated environments.

``unroll`` runs one trial of a policy and ``evaluate`` many. ``agentic`` has the same two
functions for an agent that uses tools.
"""

from .config import Training, configured, sweep

_LAZY = {"Env": "loading", "Policy": "loading", "unroll": "play", "evaluate": "play"}

__all__ = ["Env", "Policy", "Training", "agentic", "configured", "evaluate", "sweep", "unroll"]


def __getattr__(name):
    from importlib import import_module

    if name == "agentic":
        return import_module(".agentic", __name__)
    if name in _LAZY:
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
