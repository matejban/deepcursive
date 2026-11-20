import numpy as np

from deepcursive.glyphs import TEXT_FONT, GlyphWriter, Jitter, glyph_metrics, placement_mode


def _write(writer, ch, size=10.0, seed=0):
    return writer.write(ord(ch), TEXT_FONT, size, 0.0, 0.0, np.random.default_rng(seed))


def test_placement_modes_follow_the_symbol_kind():
    assert placement_mode("=", 0.6, 0.25) == "width"
    assert placement_mode("-", 0.4, 0.08) == "width"
    assert placement_mode("l", 0.1, 0.76) == "height"
    assert placement_mode("1", 0.4, 0.73) == "height"
    assert placement_mode("(", 0.25, 1.0) == "stretch"


def test_thin_symbols_scaled_by_width_tall_ones_not_squashed(synthetic_bank):
    w = GlyphWriter(synthetic_bank, jitter=Jitter.none())
    x0, y0, x1, y1 = _write(w, "=").bbox
    font = glyph_metrics(TEXT_FONT, ord("="))
    assert abs((x1 - x0) - 10.0 * font.width) < 0.3  # fitted to the width of the font glyph
    assert (x1 - x0) > 1.8 * (y1 - y0)
    x0, y0, x1, y1 = _write(w, "l").bbox
    assert (y1 - y0) > 6.5  # an "l" keeps (nearly) the full ascender height at size 10


def test_caron_and_acute_sit_above_their_letter(synthetic_bank):
    w = GlyphWriter(synthetic_bank, jitter=Jitter.none())
    base = _write(w, "c").bbox
    for ch in "čć":
        placed = _write(w, ch)
        assert w.coverage.how[ord(ch)][0] == "composed"
        letter, mark = placed.strokes[:-1], placed.strokes[-1]
        lx0, ly0, lx1, ly1 = np.concatenate(letter).min(0).tolist() + np.concatenate(letter).max(0).tolist()
        assert mark[:, 1].max() < ly0  # the mark is entirely above the letter
        cx = mark[:, 0].mean()
        assert lx0 - 1.0 < cx < lx1 + 1.0  # and horizontally over it
        assert abs((ly1 - ly0) - (base[3] - base[1])) < 0.5


def test_d_stroke_crosses_the_ascender(synthetic_bank):
    w = GlyphWriter(synthetic_bank, jitter=Jitter.none())
    placed = _write(w, "đ")
    assert w.coverage.how[ord("đ")] == ("composed", "d+dstroke")
    bar = placed.strokes[-1]
    d = np.concatenate(placed.strokes[:-1])
    top, bottom = d[:, 1].min(), d[:, 1].max()
    assert top < bar[:, 1].mean() < top + 0.5 * (bottom - top)  # through the upper half
    assert bar[:, 0].max() > d[:, 0].max() - 0.5  # around the stem on the right


def test_uppercase_diacritics_and_coverage_report(synthetic_bank):
    w = GlyphWriter(synthetic_bank)
    for ch in "ČĆŠŽĐ":
        assert _write(w, ch).strokes
    kinds = w.coverage.by_kind()
    assert set(kinds["composed"]) == {ord(c) for c in "ČĆŠŽĐ"}
    assert "composed" in w.coverage.summary()


def test_missing_glyph_falls_back_to_outline(synthetic_bank):
    w = GlyphWriter(synthetic_bank)
    placed = _write(w, "&")  # not in the synthetic bank
    assert placed.strokes
    assert w.coverage.how[ord("&")][0] == "outline"


def _many_variant_bank(n=12):
    from conftest import _ink_for

    from deepcursive.ink import Ink
    from deepcursive.symbols import SymbolBank

    base = _ink_for("a", 0)
    inks = []
    for i in range(n):
        lean = -0.2 + 0.5 * i / (n - 1)  # different slants: the style's lean picks among them
        strokes = [np.stack([s[:, 0] - lean * s[:, 1], s[:, 1] * (1.0 + 0.02 * i)], axis=1) for s in base.strokes]
        inks.append(Ink(strokes=strokes))
    return SymbolBank.from_inks({"a": inks}, name="many")


def test_variant_pool_is_fixed_by_style_seed():
    bank = _many_variant_bank()

    def pool(seed):
        return tuple(s.source for s in GlyphWriter(bank, style_seed=seed, pool_size=3).pool("a"))

    for seed in (0, 3, 11):
        assert pool(seed) == pool(seed)  # same seed, same hand
        assert len(pool(seed)) == 3
    assert len({pool(seed) for seed in range(12)}) > 1  # the seed does choose the variants


def test_l_pool_prefers_variants_with_a_hook():
    from deepcursive.ink import Ink
    from deepcursive.symbols import SymbolBank

    bar = lambda lean: Ink(strokes=[np.array([[lean, -100.0], [0.0, 0.0]], np.float32)])
    hook = lambda w: Ink(strokes=[np.array([[0.0, -100.0], [0.0, -10.0], [w * 0.5, 0.0], [w, -5.0]], np.float32)])
    inks = [bar(0.0), bar(2.0), bar(-2.0), bar(1.0), bar(3.0), hook(30.0), hook(35.0), hook(40.0)]
    bank = SymbolBank.from_inks({"l": inks, "1": inks[:5]}, name="hooks")
    for seed in range(4):
        writer = GlyphWriter(bank, style_seed=seed, pool_size=2)
        assert all(s.aspect >= 0.25 for s in writer.pool("l"))
        assert all(s.aspect < 0.25 for s in writer.pool("1"))  # other labels: unchanged
