"""Ink clearance of tall tables and tall formula lines above the footnote rule.

Random documents (fixed seeds) are laid out in both layouts and the *ink*
is measured, not the layout bookkeeping: no stroke of the body (table or
text) may lie below the footnote rule of its page or closer to it than
``MIN_GAP`` pt, nothing may leave the page and no page may be empty.

``--layout compact`` must also pass: on ``main`` none of these cases cross the
footnote rule or leave an empty page.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.glyphs import GlyphWriter
from deepcursive.layout import DocumentLayout, InkSetter, layout_preset
from deepcursive.render import parse

MIN_GAP = 1.5  # pt between the lowest body ink and the footnote rule
N_TABLES = 14
N_FRACTION_DOCS = 8

_WORDS = (
    "napon struja otpor vodič kondenzator zavojnica energija snaga frekvencija "
    "impedancija faza amplituda signal šum kanal entropija informacija kod "
    "poruka simbol vjerojatnost kapacitet"
).split()
_FRACTIONS = (
    r"\frac{a+%d}{b+%d}",
    r"\frac{x^2+%d}{y^2+%d}",
    r"\frac{\frac{a}{b}+%d}{c+%d}",
    r"\frac{\frac{a}{b}}{\frac{c}{d}+%d}",
)


def _words(rng: random.Random, lo: int, hi: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(lo, hi)))


def _fraction(rng: random.Random) -> str:
    pattern = rng.choice(_FRACTIONS)
    return "$" + pattern.replace("%d", str(rng.randint(1, 9))) + "$"


def _footnote(rng: random.Random) -> str:
    """A footnote of one to five lines, usually with a fraction."""
    text = _words(rng, 8, 70)
    if rng.random() < 0.7:
        text += " uz " + _fraction(rng) + " " + _words(rng, 1, 8)
    return r"\footnote{" + text + "}"


def _tall_table_doc(seed: int) -> str:
    """A table of 25-60 rows with fractions in cells and footnotes in several rows."""
    rng = random.Random(seed)
    nrows = rng.randint(25, 60)
    ncols = rng.choice((2, 3))
    rules = rng.random() < 0.5
    head = "".join(f"Uvodni redak {i} prije tablice.\\\\\n" for i in range(rng.randint(0, 8)))
    lines = []
    for _ in range(nrows):
        cells = []
        for c in range(ncols):
            cell = _fraction(rng) if rng.random() < 0.45 else _words(rng, 1, 2)
            if c == 0 and rng.random() < 0.14:
                cell += _footnote(rng)
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\" + ("\n\\hline" if rules else ""))
    spec = "|" + "|".join("l" * ncols) + "|" if rules else "l" * ncols
    return (
        "\\begin{document}\n"
        + head
        + f"\\begin{{tabular}}{{{spec}}}\n"
        + ("\\hline\n" if rules else "")
        + "\n".join(lines)
        + "\n\\end{tabular}\n"
        + "Tekst poslije tablice.\n"
        + "\\end{document}\n"
    )


def _fraction_doc(seed: int) -> str:
    """Body lines up to the page bottom with a tall fraction right above footnotes."""
    rng = random.Random(10_000 + seed)
    # Four fill depths target the airy page bottom, four target the compact page bottom.
    fill = (9, 10, 11, 12, 22, 24, 26, 28)[seed % 8]
    out = ["Uvodni redak" + _footnote(rng) + r"\\"]
    out.extend(f"Redak teksta broj {i} za provjeru prijeloma.\\\\" for i in range(fill))
    tall = r"\frac{\frac{a}{b}+\frac{c}{d}}{\frac{e}{f}+1}"
    out.append(f"Visoki razlomak ${tall}$ u retku iznad fusnota" + _footnote(rng) + r".\\")
    out.append("Završni redak s još teksta.")
    return "\\begin{document}\n" + "\n".join(out) + "\n\\end{document}\n"


def _lay_out(bank, src: str, layout: str):
    """Pages and, per footnote block, ``(page index, body stroke count)``."""
    opt = layout_preset(layout)
    writer = GlyphWriter(bank, style_seed=0)
    writer.prefer_slant(opt.shear or None)
    eng = MathtextEngine(bank, writer=writer)
    rng = np.random.default_rng([0, 0xD0C])
    setter = InkSetter(writer, eng, eng, opt, rng, warn=lambda m: None)
    dl = DocumentLayout(setter, opt, rng)
    notes: list[tuple[int, int]] = []
    orig = dl.pages._write_notes

    def spy() -> None:
        if dl.pages._notes:
            notes.append((len(dl.pages.pages) - 1, len(dl.pages.pages[-1].strokes)))
        orig()

    dl.pages._write_notes = spy  # type: ignore[method-assign]
    pages = dl.run(parse(src, "latex"))
    return opt, pages, notes


def _problems(opt, pages, notes) -> list[str]:
    found = []
    for k, page in enumerate(pages):
        if not page.strokes:
            found.append(f"page {k} is empty")
            continue
        pts = np.concatenate(page.strokes, axis=0)
        if pts[:, 0].min() < 0 or pts[:, 0].max() > opt.page_width or pts[:, 1].min() < 0 or pts[:, 1].max() > opt.page_height:
            found.append(f"page {k} has ink outside the page")
    for k, body_end in notes:
        strokes = pages[k].strokes
        body, rule = strokes[:body_end], strokes[body_end]
        if not body:
            continue
        gap = float(rule[:, 1].min()) - max(float(s[:, 1].max()) for s in body)
        if gap < MIN_GAP:
            found.append(f"page {k}: body ink {gap:+.1f} pt from the footnote rule")
    return found


def _failures(bank, make, count: int, layout: str) -> list[str]:
    bad = []
    for seed in range(count):
        opt, pages, notes = _lay_out(bank, make(seed), layout)
        problems = _problems(opt, pages, notes)
        if problems:
            bad.append(f"seed {seed}: " + "; ".join(problems))
    return bad


@pytest.mark.parametrize("layout", ["compact", "airy"])
def test_tall_tables_with_footnotes_keep_their_ink_above_the_rule(synthetic_bank, layout):
    bad = _failures(synthetic_bank, _tall_table_doc, N_TABLES, layout)
    assert not bad, f"{len(bad)} of {N_TABLES} tables ({layout}):\n" + "\n".join(bad)


@pytest.mark.parametrize("layout", ["compact", "airy"])
def test_tall_fraction_above_footnotes_keeps_its_ink_above_the_rule(synthetic_bank, layout):
    bad = _failures(synthetic_bank, _fraction_doc, N_FRACTION_DOCS, layout)
    assert not bad, f"{len(bad)} of {N_FRACTION_DOCS} documents ({layout}):\n" + "\n".join(bad)


@pytest.mark.parametrize("layout", ["compact", "airy"])
def test_oversized_block_at_page_top_does_not_leave_an_empty_page(synthetic_bank, layout):
    """If a single box is taller than an empty page, place() must not start a blank page first."""
    from deepcursive.layout import InkBox, PageBuilder

    opt = layout_preset(layout)
    pb = PageBuilder(opt, np.random.default_rng(0))
    tall = np.array([[opt.text_left, -20.0], [opt.text_left, opt.page_height + 20.0]], dtype=np.float32)
    box = InkBox([tall], 10.0, 20.0, opt.page_height + 20.0)
    pb.place(box, 0.0, wobble=False, block=True)
    pages = pb.finish()
    assert len(pages) == 1
    assert pages[0].strokes
