"""Core ink types shared by every module.

Conventions (used everywhere unless a function says otherwise):

* A *stroke* is a ``float32`` array of shape ``(N, 2)`` holding ``x, y``.
* ``y`` grows **downwards** (screen / InkML / reMarkable page convention).
  Exporters flip it where the target format needs it (PDF).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Stroke = np.ndarray


@dataclass
class Ink:
    """A list of strokes in writing order, plus free-form annotations."""

    strokes: list[Stroke]
    annotations: dict[str, str] = field(default_factory=dict)

    def bbox(self) -> tuple[float, float, float, float]:
        """Return ``(xmin, ymin, xmax, ymax)`` over all points."""
        if not self.strokes:
            return (0.0, 0.0, 0.0, 0.0)
        pts = np.concatenate(self.strokes, axis=0)
        (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
        return (float(xmin), float(ymin), float(xmax), float(ymax))

    def num_points(self) -> int:
        return int(sum(len(s) for s in self.strokes))


@dataclass
class FormulaInk:
    """Ink of one formula, ready to be placed on a line of text.

    Coordinates are in **em** units (1.0 = nominal font size). The origin is
    the left end of the baseline; ``y`` grows downwards, so parts above the
    baseline have negative ``y``.
    """

    strokes: list[Stroke]
    width: float
    height: float  # extent above the baseline (>= 0)
    depth: float  # extent below the baseline (>= 0)
