"""Interface every formula engine implements.

Two engines exist:

* ``mathtext``: deterministic layout from matplotlib mathtext, each glyph
  replaced by a handwritten symbol from a symbol bank. Always available.
* ``model``: a neural model that writes the whole formula in one go. Falls
  back to ``mathtext`` when it has no weights or cannot handle the input.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..ink import FormulaInk


class UnsupportedFormula(Exception):
    """Raised by an engine that cannot render the given LaTeX."""


@runtime_checkable
class FormulaEngine(Protocol):
    name: str

    def render(self, latex: str, rng: np.random.Generator) -> FormulaInk:
        """Render ``latex`` (math mode content, without ``$``) to ink.

        Must raise :class:`UnsupportedFormula` rather than return garbage when
        the input is outside what the engine supports.
        """
        ...
