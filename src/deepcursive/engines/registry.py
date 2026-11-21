"""Engine lookup by name, with a graceful fallback to mathtext."""

from __future__ import annotations

import sys

from .base import FormulaEngine
from .mathtext import MathtextEngine

ENGINE_NAMES = ("mathtext", "model")


def get_engine(name: str, *, model_options: dict | None = None, **mathtext_options) -> FormulaEngine:
    """Return the formula engine called ``name``.

    ``mathtext_options`` are passed to :class:`MathtextEngine` (also when it
    is only the fallback). ``model_options`` are forwarded to
    :class:`ModelEngine` when ``name == "model"``. The ``model`` engine lives
    in an optional module; if it cannot be imported or fails to load, a
    one-line warning goes to stderr and the mathtext engine is returned
    instead.
    """
    if name == "mathtext":
        return MathtextEngine(**mathtext_options)
    if name == "model":
        try:
            from .model import ModelEngine  # optional, heavy (torch + weights)

            return ModelEngine(**(model_options or {}))
        except Exception as exc:  # noqa: BLE001 - any failure means "not usable"
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            print(
                f"warning: formula engine 'model' is unavailable ({reason}); using 'mathtext'",
                file=sys.stderr,
            )
            return MathtextEngine(**mathtext_options)
    raise ValueError(f"unknown formula engine {name!r}, expected one of {ENGINE_NAMES}")
