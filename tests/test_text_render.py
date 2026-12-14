"""Tests for ``deepcursive render --text-engine model`` using ``FakeTextBackend``.

Runs completely offline without PyTorch, Scrawler weights, or MathWriting data.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli, render, styles
from deepcursive.doceval.metrics import measure_layout
from deepcursive.layout import layout_preset
from deepcursive.render import parse, render_document, report
from deepcursive.textmodel import (
    DEFAULT_MAX_CER,
    FakeTextBackend,
    RawGeneration,
    TextLine,
    TextRunCache,
    TextStyle,
    TextStyleError,
    WriteResult,
    check_write_result,
    save_text_style,
)
from deepcursive.textmodel.engine import (
    TARGET_X_HEIGHT_EM,
    CursiveTextEngine,
    _estimate_baseline_and_xheight,
    write_result_to_inkbox,
)


def _make_text_style(name: str = "tester") -> TextStyle:
    t = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float32)
    s1 = np.stack([t * 6.0, 10.0 + 5.0 * np.sin(t)], axis=1).astype(np.float32)
    s2 = np.stack([42.0 + t * 5.0, 10.0 + 5.0 * np.cos(t)], axis=1).astype(np.float32)
    ref = TextLine(strokes=[s1, s2], text="Primjer teksta za test", id="p01-001", source="test")
    return TextStyle(name=name, ref_lines=[ref])


class CountingFakeBackend(FakeTextBackend):
    """``FakeTextBackend`` subclass recording every ``generate`` call and supporting fault injection."""

    def __init__(
        self,
        *,
        width_scale: float = 1.0,
        bad_cer_substr: str | None = None,
        drop_word_substr: str | None = None,
        fail_first_seed: bool = False,
        version_tag: str = "v1",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.width_scale = float(width_scale)
        self.bad_cer_substr = bad_cer_substr
        self.drop_word_substr = drop_word_substr
        self.fail_first_seed = fail_first_seed
        self._version_tag = version_tag
        self.calls: list[tuple[str, int, int]] = []
        self._seen_texts: set[str] = set()

    @property
    def model_version(self) -> str:
        return f"counting-fake:{self._version_tag}:w={self.width_scale}"

    def generate(self, text: str, ref_deltas: np.ndarray, ref_text: str = "", *, attempts: int = 4, seed: int = 0) -> RawGeneration:
        self.calls.append((text, attempts, seed))
        raw = super().generate(text, ref_deltas, ref_text, attempts=attempts, seed=seed)
        if self.width_scale != 1.0:
            deltas = raw.deltas.copy()
            deltas[:, 0] *= np.float32(self.width_scale)
            raw.deltas = deltas
        if self.fail_first_seed and text not in self._seen_texts:
            self._seen_texts.add(text)
            raw.cer = 0.45
            raw.attempt_cers = [0.45] * max(1, attempts)
            return raw
        if self.bad_cer_substr and self.bad_cer_substr in text:
            raw.cer = 0.35
            raw.attempt_cers = [0.35] * max(1, attempts)
        if self.drop_word_substr and self.drop_word_substr in text:
            words = raw.rendered_text.split()
            raw.recognized_text = " ".join(words[:-1]) if len(words) > 1 else ""
        return raw


# SHA-256 of the PDF produced on ``main`` (commit c193d48) via ``git archive main``
# for the reference LaTeX document below (formula, diacritics, list, code block, footnote).
_MAIN_C193D48_GLYPHS_PDF_SHA256 = "feff7791a13c9de515341dc0896606db4a3d89332231c1c329f0a9dd78bb5e7b"


def test_glyphs_default_is_byte_identical(synthetic_bank, capsys):
    src = r"""\section*{Naslov}

Entropija $H(X) = -\sum_x p(x) \log_2 p(x)$ i dijakritici čćšžđ ČĆŠŽĐ\footnote{Fusnota s $x^2$.}.

\begin{itemize}
\item prvi redak
\item drugi redak
\end{itemize}

\begin{verbatim}
x = 1 + 2
print(x)
\end{verbatim}
"""
    doc = parse(src, "latex")
    res_default = render_document(doc, seed=11, bank=synthetic_bank)
    res_explicit = render_document(doc, seed=11, bank=synthetic_bank, text_engine="glyphs")
    assert hashlib.sha256(res_default.pdf).hexdigest() == _MAIN_C193D48_GLYPHS_PDF_SHA256
    assert res_default.pdf == res_explicit.pdf
    assert res_default.layout is not None
    kinds = {b.kind for b in res_default.layout.blocks}
    assert {"line", "marker", "code", "footnote"} <= kinds
    assert res_default.text_engine_name == "glyphs"
    assert res_default.text_stats is None
    report(res_default)
    out = capsys.readouterr().err
    assert "text engine:" not in out


def test_model_line_breaking_never_exceeds_right_margin(synthetic_bank):
    long_para = (
        "Entropija mjeri prosječnu nesigurnost slučajne varijable u teoriji informacije, "
        "a svaki redak vezanog rukopisa mora ostati unutar desne margine bez obzira na to "
        "koliko su široka slova ili koliko riječi ima u odlomku."
    )
    doc = parse(long_para, "markdown")
    style = _make_text_style()
    opts = layout_preset("airy")

    # 1. Normal width fake backend
    res = render_document(
        doc,
        seed=3,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    assert res.pdf.startswith(b"%PDF")
    assert res.text_stats is not None
    assert res.text_stats.model_runs >= 3
    assert res.layout is not None
    for blk in res.layout.blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2, f"overflow: {blk.bbox[2]} > {opts.text_right}"
    lm = measure_layout(res.pages, res.layout)
    assert lm.margins.page_edge_violations == 0
    assert lm.ink_overlaps.count == 0

    # 2. Intentionally wide backend (1.75x wider than estimate) forces real reflows
    wide_backend = CountingFakeBackend(width_scale=1.75)
    res_wide = render_document(
        doc,
        seed=3,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=style,
        text_backend=wide_backend,
        text_cache=False,
    )
    assert res_wide.text_stats is not None
    assert res_wide.text_stats.reflows >= 1
    assert res_wide.layout is not None
    for blk in res_wide.layout.blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2, f"wide overflow: {blk.bbox[2]} > {opts.text_right}"
    lm_wide = measure_layout(res_wide.pages, res_wide.layout)
    assert lm_wide.margins.page_edge_violations == 0
    assert lm_wide.ink_overlaps.count == 0


def test_model_mild_scaling_within_five_percent(synthetic_bank):
    # Slightly wider than estimated (1.09x -> after 0.94 fill target, lands around 1.02x avail)
    para = " ".join(["rijec"] * 30)
    doc = parse(para, "markdown")
    opts = layout_preset("airy")
    res = render_document(
        doc,
        seed=1,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=CountingFakeBackend(width_scale=1.09),
        text_cache=False,
    )
    assert res.layout is not None
    for blk in res.layout.blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2
    assert res.strict_failures == []


def test_model_mixed_text_and_inline_formulas_same_baseline(synthetic_bank):
    src = (
        "Vrijedi $0 \\le H(X) \\le \\log_2 |\\mathcal{X}|$, a jednakost na desnoj strani "
        "postiže se samo za $p(x) = \\frac{1}{n}$ uz razdiobu $X$."
    )
    doc = parse(src, "markdown")
    opts = layout_preset("airy")
    res = render_document(
        doc,
        seed=5,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    assert res.unsupported == []
    assert res.strict_failures == []
    assert res.text_stats is not None
    assert res.text_stats.model_runs >= 2
    assert res.layout is not None
    assert len(res.layout.baselines) >= 2
    for blk in res.layout.blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2
    lm = measure_layout(res.pages, res.layout)
    assert lm.margins.page_edge_violations == 0
    assert lm.ink_overlaps.count == 0


def test_model_unknown_chars_and_code_fallback_to_glyphs(synthetic_bank):
    src = """Tekst sa znakovima § i Ω te običnim riječima.

```python
x = 1 + 2
print(x)
```
"""
    doc = parse(src, "markdown")
    res = render_document(
        doc,
        seed=2,
        bank=synthetic_bank,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    stats = res.text_stats
    assert stats is not None
    assert stats.model_runs >= 1
    assert stats.fallback_unknown_chars >= 2  # § and Ω
    assert stats.non_prose_glyphs >= 2  # two code lines
    assert res.strict_failures == []


def test_model_rejected_cer_and_word_count_fallback_to_glyphs(synthetic_bank):
    src = (
        "Dobar prvi odlomak bez greske.\n\n"
        "Ovaj redak ima lose slovo unutra.\n\n"
        "Ovaj redak ima manjka rijeci.\n"
    )
    doc = parse(src, "markdown")
    # Use a 5-char corrupted word ('lose') and a 5-char word ('manjk' -> 'manjka' with subword off)
    # so this test specifically exercises whole-word CER and word_count fallbacks.
    backend = CountingFakeBackend(bad_cer_substr="lose", drop_word_substr="manjka")
    res = render_document(
        doc,
        seed=4,
        bank=synthetic_bank,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=backend,
        text_attempts=2,
        text_max_cer=0.10,
        text_cache=False,
        text_subword_fallback=False,
    )
    stats = res.text_stats
    assert stats is not None
    assert stats.model_runs == 1
    assert stats.fallback_cer == 1
    assert stats.fallback_word_count == 1
    assert res.strict_failures == []
    assert len(res.pages) == 1
    assert len(res.pages[0].strokes) > 20  # fallback content was actually rendered


def test_model_adaptive_retry_recovers_before_fallback(synthetic_bank):
    doc = parse("Kratki test teksta.", "markdown")
    backend = CountingFakeBackend(fail_first_seed=True)
    res = render_document(
        doc,
        seed=9,
        bank=synthetic_bank,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=backend,
        text_attempts=3,
        text_cache=False,
    )
    stats = res.text_stats
    assert stats is not None
    assert stats.model_runs == 1
    assert stats.fallback_cer == 0
    assert len(backend.calls) == 2  # mini-batch 1 failed -> mini-batch 2 succeeded and exited early
    assert backend.calls[0][1] == 2
    assert backend.calls[1][1] == 2


def test_model_reproducibility_and_disk_cache(tmp_path, monkeypatch, synthetic_bank):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))

    src = "Prvi odlomak s formulom $x^2 + 1$ i dijakriticima čćšžđ.\n\nDrugi odlomak istog dokumenta."
    doc = parse(src, "markdown")
    style = _make_text_style("cached_hand")

    b1 = CountingFakeBackend(version_tag="v1")
    r1 = render_document(
        doc,
        seed=42,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b1,
    )
    assert r1.text_stats is not None
    assert r1.text_stats.cache_misses >= 2
    assert r1.text_stats.cache_hits == 0
    assert len(b1.calls) == r1.text_stats.cache_misses
    cache_files = list((data_root / "cache" / "text-model").rglob("*.npz"))
    assert len(cache_files) == r1.text_stats.cache_misses

    # Second run with identical seed: 100% cache hit, zero backend calls, byte-identical PDF!
    b2 = CountingFakeBackend(version_tag="v1")
    r2 = render_document(
        doc,
        seed=42,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b2,
    )
    assert r2.text_stats is not None
    assert r2.text_stats.cache_hits == r1.text_stats.cache_misses
    assert r2.text_stats.cache_misses == 0
    assert len(b2.calls) == 0
    assert r2.pdf == r1.pdf

    # Different seed -> cache miss and different PDF
    b3 = CountingFakeBackend(version_tag="v1")
    r3 = render_document(
        doc,
        seed=43,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b3,
    )
    assert r3.text_stats is not None and r3.text_stats.cache_misses >= 2
    assert r3.pdf != r1.pdf

    # Different model version -> cache miss
    b4 = CountingFakeBackend(version_tag="v2")
    r4 = render_document(
        doc,
        seed=42,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b4,
    )
    assert r4.text_stats is not None and r4.text_stats.cache_misses >= 2


def test_model_works_without_data_dir(tmp_path, monkeypatch, synthetic_bank):
    missing_data = tmp_path / "does_not_exist"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(missing_data))
    doc = parse("Kratki tekst bez mape s podacima.", "markdown")
    style = _make_text_style()

    r1 = render_document(
        doc,
        seed=7,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
    )
    r2 = render_document(
        doc,
        seed=7,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
    )
    assert not missing_data.exists()
    assert r1.pdf == r2.pdf
    assert r1.text_stats is not None
    assert r1.text_stats.cache_hits == 0


def test_model_layout_xheight_and_slant_match_preset(synthetic_bank):
    doc = parse("osnovna razdioba slucajne varijable", "markdown")
    style = _make_text_style()

    res_airy = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        options=layout_preset("airy"),
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    res_compact = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        options=layout_preset("compact"),
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    assert res_airy.layout is not None and res_compact.layout is not None
    h_airy = res_airy.layout.blocks[0].bbox[3] - res_airy.layout.blocks[0].bbox[1]
    h_compact = res_compact.layout.blocks[0].bbox[3] - res_compact.layout.blocks[0].bbox[1]
    assert h_airy > h_compact * 1.15  # 16.0 / 12.5 = 1.28


def test_cli_text_engine_style_resolution_errors_and_strict(tmp_path, monkeypatch, synthetic_bank, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)

    src = tmp_path / "doc.md"
    src.write_text("Pozdrav iz vezanog rukopisa $x^2$.\n", encoding="utf-8")
    out = tmp_path / "doc.pdf"

    # Missing text style -> clear exit code 2 with instructions
    code = cli.main(["render", str(src), "-o", str(out), "--text-engine", "model"])
    assert code == 2
    err = capsys.readouterr().err
    assert "deepcursive style add" in err

    # Save a text style and patch ScrawlerBackend -> FakeTextBackend for offline CLI test
    ts = _make_text_style("mojrukopis")
    save_text_style("mojrukopis", ts.ref_lines, overwrite=True)

    import deepcursive.textmodel.engine as eng_mod

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", lambda **kw: FakeTextBackend())

    # Explicit --text-style with -v
    code = cli.main(
        ["render", str(src), "-o", str(out), "--text-engine", "model", "--text-style", "mojrukopis", "-v"]
    )
    assert code == 0
    assert out.read_bytes().startswith(b"%PDF")
    err = capsys.readouterr().err
    assert "text engine: model" in err and "mojrukopis" in err

    # Auto-pick matching text style when --style NAME also has a text style
    import json
    from deepcursive.symbols import SymbolBank

    pack_dir = data_root / "styles" / "mojrukopis"
    synthetic_bank.save(pack_dir / "bank.npz")
    (pack_dir / "meta.json").write_text(
        json.dumps({"version": 2, "kind": "personal", "name": "mojrukopis", "symbols": 10, "variants": 20}),
        encoding="utf-8",
    )
    out_auto = tmp_path / "auto.pdf"
    code = cli.main(["render", str(src), "-o", str(out_auto), "--style", "mojrukopis", "--text-engine", "model", "-v"])
    assert code == 0
    assert out_auto.read_bytes().startswith(b"%PDF")
    err = capsys.readouterr().err
    assert "text engine: model" in err and "mojrukopis" in err

    # --strict still catches unknown LaTeX commands under --text-engine model
    tex = tmp_path / "bad.tex"
    tex.write_text(r"Tekst \nepoznato{a} kraj.", encoding="utf-8")
    code = cli.main(
        ["render", str(tex), "-o", str(tmp_path / "bad.pdf"), "--text-engine", "model", "--text-style", "mojrukopis", "--strict"]
    )
    assert code == 3


def test_forced_linebreaks_bold_italic_footnotes_and_lists(synthetic_bank):
    tex = (
        r"\section*{Naslov}"
        r"Prvi redak \\ Drugi redak \\\\ Cetvrti redak s \textbf{podebljanim} i \emph{naglasenim} tekstom\footnote{Fusnota tekst}."
        r"\begin{itemize}\item Stavka jedan s $a+b$\item Stavka dva\end{itemize}"
    )
    doc = parse(tex, "latex")
    opts = layout_preset("airy")
    res = render_document(
        doc,
        seed=6,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=_make_text_style(),
        text_backend=FakeTextBackend(),
        text_cache=False,
    )
    assert res.pdf.startswith(b"%PDF")
    assert res.strict_failures == []
    assert res.layout is not None
    kinds = {b.kind for b in res.layout.blocks}
    assert "footnote" in kinds and "line" in kinds and "marker" in kinds
    for blk in res.layout.blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2
    lm = measure_layout(res.pages, res.layout)
    assert lm.margins.page_edge_violations == 0
    assert lm.ink_overlaps.count == 0


# --------------------------------------------------------------------------
# Review-fix tests (points 1-7)
# --------------------------------------------------------------------------


def _make_write_result(
    backend: FakeTextBackend,
    style: TextStyle,
    target_text: str,
    *,
    recognized_text: str,
    cer: float,
) -> WriteResult:
    from deepcursive.textmodel import write_line

    res = write_line(target_text, style, backend=backend, seed=0, return_result=True)
    assert isinstance(res, WriteResult)
    res.recognized_text = recognized_text
    res.cer = cer
    return res


def test_strict_content_check_rejects_single_digit_and_letter_errors():
    assert DEFAULT_MAX_CER == 0.0
    style = _make_text_style()
    backend = FakeTextBackend()

    # 1. Single corrupted digit in a long run (1000 -> 1900, CER ~ 0.03 < 0.10):
    # rejected under default strict threshold AND even under relaxed max_cer=0.10.
    tgt_digit = "Broj uzoraka iznosi tocno 1000 u ovom pokusu."
    hyp_digit = "Broj uzoraka iznosi tocno 1900 u ovom pokusu."
    res_digit = _make_write_result(backend, style, tgt_digit, recognized_text=hyp_digit, cer=1.0 / len(tgt_digit))
    ok_strict, reason_strict = check_write_result(res_digit, tgt_digit, known_chars=backend.known_chars, backend=backend)
    assert not ok_strict and reason_strict == "digits_punct"
    ok_relaxed, reason_relaxed = check_write_result(
        res_digit, tgt_digit, known_chars=backend.known_chars, max_cer=0.10, backend=backend
    )
    assert not ok_relaxed and reason_relaxed == "digits_punct"

    # 2. Single corrupted letter in a long run (prosječnu -> prosjeinu, CER ~ 0.027 < 0.10):
    # rejected under default strict threshold; allowed only when max_cer is explicitly relaxed.
    tgt_letter = "Entropija mjeri prosječnu nesigurnost varijable."
    hyp_letter = "Entropija mjeri prosjeinu nesigurnost varijable."
    res_letter = _make_write_result(backend, style, tgt_letter, recognized_text=hyp_letter, cer=1.0 / len(tgt_letter))
    ok_l, reason_l = check_write_result(res_letter, tgt_letter, known_chars=backend.known_chars, backend=backend)
    assert not ok_l and reason_l == "content_mismatch"
    ok_l_rel, _ = check_write_result(
        res_letter, tgt_letter, known_chars=backend.known_chars, max_cer=0.10, backend=backend
    )
    assert ok_l_rel

    # 3. Single letter swap in a long run (nije -> mije): rejected under default strict threshold.
    tgt_swap = "Ovaj rezultat nije jednak pocetnoj vrijednosti."
    hyp_swap = "Ovaj rezultat mije jednak pocetnoj vrijednosti."
    res_swap = _make_write_result(backend, style, tgt_swap, recognized_text=hyp_swap, cer=1.0 / len(tgt_swap))
    ok_s, reason_s = check_write_result(res_swap, tgt_swap, known_chars=backend.known_chars, backend=backend)
    assert not ok_s and reason_s == "content_mismatch"

    # 4. Punctuation mismatch (comma -> period) rejected with zero tolerance even when max_cer=0.10.
    tgt_punct = "Prvi dio, drugi dio recenice."
    hyp_punct = "Prvi dio. drugi dio recenice."
    res_punct = _make_write_result(backend, style, tgt_punct, recognized_text=hyp_punct, cer=1.0 / len(tgt_punct))
    ok_p, reason_p = check_write_result(
        res_punct, tgt_punct, known_chars=backend.known_chars, max_cer=0.10, backend=backend
    )
    assert not ok_p and reason_p == "digits_punct"

    # 5. Case sensitivity: non-ambiguous letters require exact case; same-shape
    # ambiguous letters (c/o/s/v/w/x/z + č/ć/š/ž) allow case flip only when geometry matches.
    tgt_case_ambig = "Za kanal vrijedi zakon."
    hyp_case_ambig = "za kanal vrijedi zakon."
    res_case_ambig = _make_write_result(
        backend, style, tgt_case_ambig, recognized_text=hyp_case_ambig, cer=1.0 / len(tgt_case_ambig)
    )
    ok_c, _ = check_write_result(res_case_ambig, tgt_case_ambig, known_chars=backend.known_chars, backend=backend)
    assert ok_c

    # Non-ambiguous uppercase 'A' read as lowercase 'a' -> rejected.
    tgt_skup = "Skup A je prazan"
    hyp_skup = "skup a je prazan"
    res_skup = _make_write_result(backend, style, tgt_skup, recognized_text=hyp_skup, cer=2.0 / len(tgt_skup))
    ok_skup, reason_skup = check_write_result(res_skup, tgt_skup, known_chars=backend.known_chars, backend=backend)
    assert not ok_skup and reason_skup == "content_mismatch"

    # Non-ambiguous uppercase 'I' read as lowercase 'i' -> rejected.
    tgt_ivan = "Ivan"
    hyp_ivan = "ivan"
    res_ivan = _make_write_result(backend, style, tgt_ivan, recognized_text=hyp_ivan, cer=1.0 / len(tgt_ivan))
    ok_ivan, reason_ivan = check_write_result(res_ivan, tgt_ivan, known_chars=backend.known_chars, backend=backend)
    assert not ok_ivan and reason_ivan == "content_mismatch"

    # Ambiguous uppercase 'Č' read as 'c' ("Čvor" -> "cvor"): tall first letter accepted, short rejected.
    res_cvor_tall = _make_write_result(backend, style, "Čvor", recognized_text="cvor", cer=1.0 / 4)
    ok_tall, _ = check_write_result(res_cvor_tall, "Čvor", known_chars=backend.known_chars, backend=backend)
    assert ok_tall

    # Build a short-first-letter version of "Čvor" by scaling the first character's y-deltas down to lowercase height.
    res_cvor_short = _make_write_result(backend, style, "Čvor", recognized_text="cvor", cer=1.0 / 4)
    d0 = res_cvor_short.durations[0]
    pts_short = np.cumsum(res_cvor_short.deltas[:, :2], axis=0)
    # A case flip keeps the letter on the baseline (largest y): scale about its bottom.
    c_base = float(np.max(pts_short[:d0, 1]))
    pts_short[:d0, 1] = c_base + 0.55 * (pts_short[:d0, 1] - c_base)
    deltas_short = res_cvor_short.deltas.copy()
    deltas_short[0, :2] = pts_short[0]
    deltas_short[1:, :2] = np.diff(pts_short, axis=0)
    res_cvor_short.deltas = deltas_short
    ok_short, reason_short = check_write_result(res_cvor_short, "Čvor", known_chars=backend.known_chars, backend=backend)
    assert not ok_short and reason_short == "case_geometry"

    # Ambiguous lowercase 'c' read as uppercase 'C' with oversized height -> rejected; normal height -> accepted.
    res_lower_ok = _make_write_result(backend, style, "cvor", recognized_text="Cvor", cer=1.0 / 4)
    ok_low, _ = check_write_result(res_lower_ok, "cvor", known_chars=backend.known_chars, backend=backend)
    assert ok_low

    res_lower_tall = _make_write_result(backend, style, "cvor", recognized_text="Cvor", cer=1.0 / 4)
    d0_l = res_lower_tall.durations[0]
    pts_l = np.cumsum(res_lower_tall.deltas[:, :2], axis=0)
    l_base = float(np.max(pts_l[:d0_l, 1]))
    pts_l[:d0_l, 1] = l_base + 1.65 * (pts_l[:d0_l, 1] - l_base)
    deltas_l = res_lower_tall.deltas.copy()
    deltas_l[0, :2] = pts_l[0]
    deltas_l[1:, :2] = np.diff(pts_l, axis=0)
    res_lower_tall.deltas = deltas_l
    ok_low_tall, reason_low_tall = check_write_result(
        res_lower_tall, "cvor", known_chars=backend.known_chars, backend=backend
    )
    assert not ok_low_tall and reason_low_tall == "case_geometry"

    # Fewer than 3 lowercase body letters ("Ča") falls back to style_x_height.
    res_ca = _make_write_result(backend, style, "Ča", recognized_text="ca", cer=0.5)
    ok_ca, _ = check_write_result(res_ca, "Ča", known_chars=backend.known_chars, style_x_height=0.42, backend=backend)
    assert ok_ca
    ok_ca_fail, reason_ca_fail = check_write_result(
        res_ca, "Ča", known_chars=backend.known_chars, style_x_height=0.60, backend=backend
    )
    assert not ok_ca_fail and reason_ca_fail == "case_geometry"

    # 6. Diacritics are folded ONLY when the recognizer does not know them.
    hr_backend = FakeTextBackend(known_chars=set(backend.known_chars) | set("čćšžđČĆŠŽĐ"))
    tgt_hr = "prosječnu"
    res_hr_miss = _make_write_result(hr_backend, style, tgt_hr, recognized_text="prosjecnu", cer=1.0 / len(tgt_hr))
    ok_hr, reason_hr = check_write_result(res_hr_miss, tgt_hr, known_chars=hr_backend.known_chars, backend=hr_backend)
    assert not ok_hr and reason_hr == "content_mismatch"
    res_ascii_rec = _make_write_result(backend, style, tgt_hr, recognized_text="prosjecnu", cer=0.0)
    ok_ascii_rec, _ = check_write_result(res_ascii_rec, tgt_hr, known_chars=backend.known_chars, backend=backend)
    assert ok_ascii_rec


def test_retry_rounds_and_binary_word_split_and_short_attachment(synthetic_bank):
    style = _make_text_style()

    # 1. Multi-round retry: fails rounds 1 and 2, passes on round 3 -> stops immediately and uses model.
    class FailNRoundsBackend(FakeTextBackend):
        def __init__(self, fail_calls: int) -> None:
            super().__init__()
            self.fail_calls = fail_calls
            self.calls: list[tuple[str, int, int]] = []

        def generate(self, text, ref_deltas, ref_text="", *, attempts=4, seed=0):
            self.calls.append((text, attempts, seed))
            raw = super().generate(text, ref_deltas, ref_text, attempts=attempts, seed=seed)
            if len(self.calls) <= self.fail_calls:
                raw.recognized_text = "x" + raw.rendered_text[1:]
                raw.cer = 1.0 / max(1, len(raw.rendered_text))
            return raw

    b_retry = FailNRoundsBackend(fail_calls=3)  # adaptive=True: mini-batches of 2 -> calls 1..3 fail, call 4 passes
    doc_r = parse("Kratka recenica za provjeru rundi.", "markdown")
    res_r = render_document(
        doc_r,
        seed=2,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b_retry,
        text_attempts=4,
        text_cache=False,
    )
    assert res_r.text_stats is not None
    assert res_r.text_stats.model_runs == 1
    assert res_r.text_stats.total_fallback_runs == 0
    assert len(b_retry.calls) == 4
    assert [c[1] for c in b_retry.calls] == [2, 2, 2, 2]

    # 2. Binary word-splitting: only the single corrupted word falls back to glyphs.
    class CorruptWordBackend(FakeTextBackend):
        def __init__(self, bad_word: str) -> None:
            super().__init__()
            self.bad_word = bad_word

        def generate(self, text, ref_deltas, ref_text="", *, attempts=4, seed=0):
            raw = super().generate(text, ref_deltas, ref_text, attempts=attempts, seed=seed)
            if self.bad_word in raw.rendered_text:
                raw.recognized_text = raw.rendered_text.replace(self.bad_word, "z" * len(self.bad_word))
                raw.cer = len(self.bad_word) / max(1, len(raw.rendered_text))
            return raw

    doc_s = parse("Prva druga treca pokvarena peta sesta.", "markdown")
    res_s = render_document(
        doc_s,
        seed=3,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=CorruptWordBackend("pokvarena"),
        text_attempts=2,
        text_cache=False,
        text_subword_fallback=False,
    )
    st = res_s.text_stats
    assert st is not None
    assert st.split_model_runs >= 2
    assert st.fallback_content == 1
    assert st.model_char_share > 0.70

    # 2b. With subword_fallback=True (default), a failing long word is rescued by syllable chunks.
    res_sub = render_document(
        doc_s,
        seed=3,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=CorruptWordBackend("pokvarena"),
        text_attempts=2,
        text_cache=False,
        text_subword_fallback=True,
    )
    st_sub = res_sub.text_stats
    assert st_sub is not None
    assert st_sub.subword_model_words == 1
    assert st_sub.fallback_content == 0
    assert st_sub.model_char_share == pytest.approx(1.0)

    # 3. Short words (<3 chars) and punctuation adjacent to formulas attach to neighboring prose runs.
    doc_a = parse("Vrijedi $x=1$, a jednakost se postiže za $y=2$ s razdiobom.", "markdown")
    b_attach = CountingFakeBackend()
    res_a = render_document(
        doc_a,
        seed=5,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b_attach,
        text_cache=False,
    )
    assert res_a.text_stats is not None
    assert res_a.text_stats.model_char_share >= 0.95
    called_texts = [t for t, _, _ in b_attach.calls]
    assert any(", a jednakost" in t for t in called_texts)
    assert any("s razdiobom" in t for t in called_texts)


def test_cache_get_handles_corrupt_and_empty_files(tmp_path, monkeypatch, synthetic_bank):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))

    manual_dir = tmp_path / "manual_cache"
    manual_dir.mkdir()
    cache = TextRunCache(root=manual_dir, enabled=True)
    assert cache.enabled
    k_bad = cache.make_key(text="a", style_fp="fp", seed=0, params={}, model_version="v1")
    p_bad = cache._entry_path(k_bad)
    p_bad.parent.mkdir(parents=True, exist_ok=True)
    p_bad.write_bytes(b"not a valid npz zip archive at all!!!")
    assert cache.get(k_bad) is None

    k_empty = cache.make_key(text="b", style_fp="fp", seed=0, params={}, model_version="v1")
    p_empty = cache._entry_path(k_empty)
    p_empty.parent.mkdir(parents=True, exist_ok=True)
    p_empty.write_bytes(b"")
    assert cache.get(k_empty) is None

    # Full render recovers seamlessly when existing cache entries are corrupted or empty.
    doc = parse("Prvi redak u predmemoriji.\n\nDrugi redak u predmemoriji.", "markdown")
    style = _make_text_style("recover_hand")
    r1 = render_document(
        doc,
        seed=8,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
    )
    npz_files = sorted((data_root / "cache" / "text-model").rglob("*.npz"))
    assert len(npz_files) == 2
    npz_files[0].write_bytes(b"corrupt zip bytes")
    npz_files[1].write_bytes(b"")

    r2 = render_document(
        doc,
        seed=8,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
    )
    assert r2.pdf == r1.pdf
    assert r2.text_stats is not None
    assert r2.text_stats.cache_misses >= 2


def test_cache_key_includes_gen_path_and_device(tmp_path, monkeypatch, synthetic_bank):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))

    style = _make_text_style("key_hand")

    class BatchFakeBackend(FakeTextBackend):
        def __init__(self, device: str = "cpu") -> None:
            super().__init__()
            self._device = device
            self.batch_calls = 0
            self.single_calls = 0

        @property
        def device(self) -> str:
            return self._device

        def generate(self, text, ref_deltas, ref_text="", *, attempts=4, seed=0):
            self.single_calls += 1
            return super().generate(text, ref_deltas, ref_text, attempts=attempts, seed=seed)

        def generate_batch(self, items, ref_deltas, ref_text="", *, attempts=1):
            self.batch_calls += 1
            return [super(BatchFakeBackend, self).generate(t, ref_deltas, ref_text, attempts=attempts, seed=s) for t, s in items]

    e_cpu_batch = CursiveTextEngine(style, backend=BatchFakeBackend("cpu"), batch_size=4)
    e_cpu_single = CursiveTextEngine(style, backend=BatchFakeBackend("cpu"), batch_size=1)
    e_mps_batch = CursiveTextEngine(style, backend=BatchFakeBackend("mps"), batch_size=4)

    k_batch = e_cpu_batch.cache.make_key(
        text="test", style_fp=e_cpu_batch._style_fp, seed=0, params=e_cpu_batch._cache_params(gen_path="batch"), model_version=e_cpu_batch.model_version
    )
    k_single = e_cpu_single.cache.make_key(
        text="test", style_fp=e_cpu_single._style_fp, seed=0, params=e_cpu_single._cache_params(gen_path="single"), model_version=e_cpu_single.model_version
    )
    k_mps = e_mps_batch.cache.make_key(
        text="test", style_fp=e_mps_batch._style_fp, seed=0, params=e_mps_batch._cache_params(gen_path="batch"), model_version=e_mps_batch.model_version
    )
    assert len({k_batch, k_single, k_mps}) == 3

    # Running a 2-line paragraph with batch_size=4 vs batch_size=1 must not reuse each other's cache entries.
    para = " ".join(["rijec"] * 18)
    doc = parse(para, "markdown")
    b_batch = BatchFakeBackend("cpu")
    r_batch = render_document(doc, seed=1, bank=synthetic_bank, text_engine="model", text_style=style, text_backend=b_batch)
    assert b_batch.batch_calls >= 1

    # Second identical batch run -> 100% cache hit.
    b_batch2 = BatchFakeBackend("cpu")
    r_batch2 = render_document(doc, seed=1, bank=synthetic_bank, text_engine="model", text_style=style, text_backend=b_batch2)
    assert b_batch2.batch_calls == 0 and b_batch2.single_calls == 0
    assert r_batch2.pdf == r_batch.pdf

    # Same text on a different device -> cache miss (no cross-device reuse).
    b_mps = BatchFakeBackend("mps")
    render_document(doc, seed=1, bank=synthetic_bank, text_engine="model", text_style=style, text_backend=b_mps)
    assert b_mps.batch_calls >= 1


def test_per_line_xheight_normalization_and_line_fill(synthetic_bank):
    style = _make_text_style()
    opts = layout_preset("airy")
    size = opts.font_size
    target_xh = TARGET_X_HEIGHT_EM * size

    # Backend that varies vertical scale across runs (0.55x vs 1.45x raw height).
    class VaryingYBackend(FakeTextBackend):
        def __init__(self) -> None:
            super().__init__()
            self._idx = 0

        def generate(self, text, ref_deltas, ref_text="", *, attempts=4, seed=0):
            raw = super().generate(text, ref_deltas, ref_text, attempts=attempts, seed=seed)
            factor = 0.55 if (self._idx % 2 == 0) else 1.45
            self._idx += 1
            deltas = raw.deltas.copy()
            deltas[:, 1] *= np.float32(factor)
            raw.deltas = deltas
            return raw

    vb = VaryingYBackend()
    from deepcursive.textmodel import write_line

    for sample in ("osnovna razdioba slucajne", "jednolika mjera entropije"):
        wr = write_line(sample, style, backend=vb, seed=0, return_result=True)
        assert isinstance(wr, WriteResult)
        _, raw_xh = _estimate_baseline_and_xheight(wr, 0.42)
        assert raw_xh is not None
        box = write_result_to_inkbox(wr, size, opts, style_x_height=0.42)
        lo_heights = [
            float(np.percentile(s[:, 1], 95) - np.percentile(s[:, 1], 5))
            for ch, s in zip(wr.rendered_text, box.strokes)
            if ch in "acemnorsuvwxz"
        ]
        assert lo_heights
        med_h = float(np.median(lo_heights))
        assert abs(med_h - target_xh) / target_xh <= 0.15, f"x-height {med_h:.2f} too far from {target_xh:.2f}"

    # Narrow backend (actual width 0.65x of initial estimate): calibration + pull-forward
    # keeps non-final lines well filled (median fill >= 0.78) without overflowing right margin.
    para = (
        "Entropija mjeri prosjecnu nesigurnost slucajne varijable u teoriji informacije "
        "a svaki redak vezanog rukopisa mora dobro popuniti sirinu stranice bez prelaska "
        "desne margine cak i kad su slova uza od pocetne procjene."
    )
    doc = parse(para, "markdown")
    res_narrow = render_document(
        doc,
        seed=4,
        bank=synthetic_bank,
        options=opts,
        text_engine="model",
        text_style=style,
        text_backend=CountingFakeBackend(width_scale=0.65),
        text_cache=False,
    )
    assert res_narrow.layout is not None
    avail = opts.text_right - opts.text_left
    line_blocks = [b for b in res_narrow.layout.blocks if b.kind == "line"]
    assert len(line_blocks) >= 2
    for blk in line_blocks:
        assert blk.bbox[2] <= opts.text_right + 1e-2
    non_final_fills = [(b.bbox[2] - b.bbox[0]) / avail for b in line_blocks[:-1]]
    assert float(np.median(non_final_fills)) >= 0.78, f"low line fills: {non_final_fills}"


def test_eval_script_supports_text_engine_without_changing_defaults(tmp_path, monkeypatch, synthetic_bank):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)

    ts = _make_text_style("evalhand")
    save_text_style("evalhand", ts.ref_lines, overwrite=True)

    import deepcursive.textmodel.engine as eng_mod

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", lambda **kw: FakeTextBackend())

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "eval.py"
    spec = importlib.util.spec_from_file_location("deepcursive_eval_text_test", eval_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    doc_file = tmp_path / "sample.md"
    doc_file.write_text("# Naslov\n\nKratki odlomak teksta s formulom $x^2 + 1$.\n", encoding="utf-8")

    out_model = tmp_path / "eval_model"
    rc = eval_mod.main(
        [
            str(doc_file),
            "--out",
            str(out_model),
            "--seeds",
            "0",
            "--text-engine",
            "model",
            "--text-style",
            "evalhand",
        ]
    )
    assert rc == 0
    import json

    rep = json.loads((out_model / "report.json").read_text(encoding="utf-8"))
    assert rep["text_engine"] == "model"
    assert rep["text_style"] == "evalhand"
    assert rep["hard_passed"] is True

    # Default invocation (no --text-engine) still uses glyphs.
    out_def = tmp_path / "eval_default"
    rc_def = eval_mod.main([str(doc_file), "--out", str(out_def), "--seeds", "0"])
    assert rc_def == 0
    rep_def = json.loads((out_def / "report.json").read_text(encoding="utf-8"))
    assert rep_def["text_engine"] == "glyphs"
    assert rep_def["text_style"] is None


def test_text_device_resolution_and_cli_flag(tmp_path, monkeypatch, synthetic_bank):
    from deepcursive.textmodel import resolve_text_device

    assert resolve_text_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="text device"):
        resolve_text_device("tpu")

    import deepcursive.textmodel.backend as bmod

    monkeypatch.setattr(bmod, "_probe_mps", lambda _t: False)
    assert resolve_text_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_text_device("mps")

    monkeypatch.setattr(bmod, "_probe_mps", lambda _t: True)
    assert resolve_text_device("auto") == "mps"
    assert resolve_text_device("mps") == "mps"

    # CLI accepts --text-device {cpu,mps,auto} and forwards it to render_file.
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)
    ts = _make_text_style("devhand")
    save_text_style("devhand", ts.ref_lines, overwrite=True)

    seen_devices: list[str] = []
    import deepcursive.textmodel.engine as eng_mod

    def _fake_scrawler(**kw):
        seen_devices.append(str(kw.get("device")))
        return FakeTextBackend()

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", _fake_scrawler)
    src = tmp_path / "d.md"
    src.write_text("Test uredjaja za tekst.\n", encoding="utf-8")
    out = tmp_path / "d.pdf"
    assert cli.main(["render", str(src), "-o", str(out), "--text-engine", "model", "--text-style", "devhand", "--text-device", "cpu"]) == 0
    assert seen_devices == ["cpu"]


def test_document_wide_prefetch_batches_across_paragraphs(synthetic_bank):
    style = _make_text_style()

    class RecordingBatchBackend(FakeTextBackend):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def generate_batch(self, items, ref_deltas, ref_text="", *, attempts=1):
            self.batch_sizes.append(len(items))
            return [super(RecordingBatchBackend, self).generate(t, ref_deltas, ref_text, attempts=attempts, seed=s) for t, s in items]

    src = "# Naslov dokumenta\n\nPrvi kratki odlomak.\n\nDrugi kratki odlomak.\n\nTreci kratki odlomak.\n\nCetvrti kratki odlomak.\n"
    doc = parse(src, "markdown")
    b = RecordingBatchBackend()
    res = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=b,
        text_cache=False,
        text_batch_size=16,
        text_doc_prefetch=True,
    )
    assert res.pdf.startswith(b"%PDF")
    # All 5 short single-line paragraphs are batched together in ONE cross-document call.
    assert any(sz >= 5 for sz in b.batch_sizes), f"expected cross-paragraph batch >= 5, got {b.batch_sizes}"


def test_style_selection_prefers_cos_and_target_slant_and_subword_chunks():
    from deepcursive.textmodel.backend import _pick_best_attempt
    from deepcursive.textmodel.engine import split_word_chunks

    # Style cosine & slant ranking among strict-matching attempts.
    # Candidate 0: low cos (0.30); Candidate 1: high cos (0.78), both CER == 0.
    cers = np.array([0.0, 0.0, 0.05], dtype=np.float32)
    coss = np.array([0.30, 0.78, 0.95], dtype=np.float32)
    pick = _pick_best_attempt("rijec", ["rijec", "rijec", "riiec"], cers, coss, 0.02)
    assert pick == 1

    # Croatian syllable / 3-5 char chunker preserves punctuation and keeps chunks 3-5 chars.
    for word in ("bezserifnim", "Buckinghamov", "induktivitet).", "bezdimenzionalnih"):
        chunks = split_word_chunks(word)
        assert len(chunks) >= 2
        assert "".join(chunks) == word
        for ch in chunks:
            alnum = sum(c.isalnum() for c in ch)
            assert 3 <= alnum <= 5, f"chunk {ch!r} from {word!r} has {alnum} alnum chars"
    assert split_word_chunks("kratk") == ["kratk"]


# --------------------------------------------------------------------------
# Second-reader, diacritics alignment/geometry, and minor review-fix tests
# --------------------------------------------------------------------------


def test_diacritic_alignment_and_overlay_geometry():
    from deepcursive.textmodel import write_line
    from deepcursive.textmodel.diacritics import (
        check_diacritic_overlay_geometry,
        check_diacritic_text_alignment,
    )

    # Exact Croatian diacritics pass.
    assert check_diacritic_text_alignment("kočnica i kuća", "kočnica i kuća") == (True, "")
    # Caron on wrong letter rejected.
    ok_wrong_pos, r1 = check_diacritic_text_alignment("kočnica", "kocniča")
    assert not ok_wrong_pos and r1 == "diacritic_mismatch"
    # Caron vs acute swap rejected.
    ok_swap, r2 = check_diacritic_text_alignment("kuća", "kuča")
    assert not ok_swap and r2 == "diacritic_mismatch"
    # Missing đ rejected.
    ok_d, r3 = check_diacritic_text_alignment("nepredviđena situacija", "nepredvidena situacija")
    assert not ok_d and r3 == "diacritic_mismatch"
    # Ambiguous case on Č/č tolerated (geometry verifies case), exact diacritic preserved.
    assert check_diacritic_text_alignment("Čvor", "čvor") == (True, "")
    # Non-ambiguous Đ vs đ requires exact case.
    ok_cap_d, _ = check_diacritic_text_alignment("Đak", "đak")
    assert not ok_cap_d

    # Geometric diacritic placement check without Qwen: centered passes, shifted fails.
    style = _make_text_style()
    backend = FakeTextBackend()
    res = write_line("kočnica", style, backend=backend, seed=0, return_result=True)
    assert isinstance(res, WriteResult)
    ok_g, _ = check_diacritic_overlay_geometry(
        res.strokes,
        res.deltas,
        res.durations,
        "kočnica",
        res.rendered_text,
        known_chars=backend.known_chars,
        diacritics_applied=res.diacritics_applied,
    )
    assert ok_g

    # Shift the overlaid caron stroke far to the right (over another letter) -> rejected.
    shifted_strokes = [s.copy() for s in res.strokes]
    shifted_strokes[-1] = shifted_strokes[-1] + np.array([[5.0, 0.0]], dtype=np.float32)
    ok_bad, reason_bad = check_diacritic_overlay_geometry(
        shifted_strokes,
        res.deltas,
        res.durations,
        "kočnica",
        res.rendered_text,
        known_chars=backend.known_chars,
        diacritics_applied=res.diacritics_applied,
    )
    assert not ok_bad and reason_bad == "diacritic_geometry"


def test_second_reader_gate_retries_caching_short_skip_and_warning(tmp_path, monkeypatch, synthetic_bank):
    from deepcursive.eval.text_judges import FakeTextJudge

    style = _make_text_style()
    cache_dir = tmp_path / "text-cache"

    # 1. Second reader rejects first round, accepts second round -> retries and uses model.
    judge_retry = FakeTextJudge(["potpuno krivo", "Kratka recenica za test."], name="fake-vision")
    doc = parse("Kratka recenica za test.", "markdown")
    res = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_attempts=2,
        text_cache=False,
        text_second_reader="vision",
        text_second_reader_judge=judge_retry,
    )
    assert res.text_stats is not None
    assert res.text_stats.model_runs == 1
    assert res.text_stats.second_reader_rejected >= 1
    assert sum(judge_retry.call_sizes) == 2

    # 2. Second reader persistent rejection -> falls back to glyphs.
    judge_fail = FakeTextJudge("posve drugaciji tekst", name="fake-vision")
    res_fb = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_attempts=2,
        text_cache=False,
        text_subword_fallback=False,
        text_second_reader="vision",
        text_second_reader_judge=judge_fail,
    )
    assert res_fb.text_stats is not None
    assert res_fb.text_stats.model_runs == 0
    assert res_fb.text_stats.fallback_content >= 1

    # 3. Short segments (<= 4 chars) skip the second reader completely.
    judge_short = FakeTextJudge("NEISPRAVNO", name="fake-vision")
    doc_short = parse("test", "markdown")
    res_short = render_document(
        doc_short,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
        text_second_reader="vision",
        text_second_reader_judge=judge_short,
    )
    assert res_short.text_stats is not None
    assert res_short.text_stats.model_runs == 1
    assert judge_short.call_sizes == []

    # 4. Warm disk cache reuses cached second_reader_reads without calling the judge again.
    judge_cold = FakeTextJudge("Kratka recenica za test.", name="fake-vision")
    eng1 = CursiveTextEngine(
        style,
        backend=FakeTextBackend(),
        use_cache=True,
        cache_dir=cache_dir,
        second_reader="vision",
        second_reader_judge=judge_cold,
    )
    out1 = eng1._generate_many([("Kratka recenica za test.", 42)])
    assert out1[("Kratka recenica za test.", 42)] is not None
    assert sum(judge_cold.call_sizes) == 1

    judge_warm = FakeTextJudge(lambda _: (_ for _ in ()).throw(AssertionError("should not invoke judge on warm cache")), name="fake-vision")
    eng2 = CursiveTextEngine(
        style,
        backend=FakeTextBackend(),
        use_cache=True,
        cache_dir=cache_dir,
        second_reader="vision",
        second_reader_judge=judge_warm,
    )
    out2 = eng2._generate_many([("Kratka recenica za test.", 42)])
    assert out2[("Kratka recenica za test.", 42)] is not None
    ok_warm, _ = eng2._verify_result(out2[("Kratka recenica za test.", 42)], "Kratka recenica za test.")
    assert ok_warm
    assert eng2.stats.cache_hits == 1
    assert eng2.stats.second_reader_cache_hits >= 1
    assert judge_warm.call_sizes == []

    # 5. Qwen diacritic mismatch catches caron/acute swaps even when base letters match.
    judge_qwen_bad = FakeTextJudge("kočnica i kuča", name="fake-qwen")
    doc_hr = parse("kočnica i kuća", "markdown")
    res_hr = render_document(
        doc_hr,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
        text_subword_fallback=False,
        text_second_reader="qwen",
        text_second_reader_judge=judge_qwen_bad,
    )
    assert res_hr.text_stats is not None
    assert res_hr.text_stats.model_runs == 0

    # 6. Unavailable second reader in 'auto' mode emits ONE warning and continues;
    # explicit 'vision'/'qwen' raises SecondReaderUnavailableError.
    import deepcursive.eval.text_judges as tj_mod
    from deepcursive.textmodel.engine import SecondReaderUnavailableError

    class _SupportsSRBackend(FakeTextBackend):
        @property
        def supports_second_reader(self) -> bool:
            return True

    monkeypatch.setattr(tj_mod, "apple_vision_available", lambda *a, **k: False)
    monkeypatch.setattr(tj_mod, "qwen_vl_available", lambda *a, **k: False)
    warnings: list[str] = []
    eng_warn = CursiveTextEngine(
        style,
        backend=_SupportsSRBackend(),
        use_cache=False,
        second_reader="auto",
        warn=warnings.append,
    )
    assert len(warnings) == 1
    assert "unavailable" in warnings[0].lower()
    assert eng_warn.stats.second_reader_active == "off"

    with pytest.raises(SecondReaderUnavailableError):
        CursiveTextEngine(style, backend=FakeTextBackend(), use_cache=False, second_reader="vision")
    with pytest.raises(SecondReaderUnavailableError):
        CursiveTextEngine(style, backend=FakeTextBackend(), use_cache=False, second_reader="qwen")


def test_cache_diacritics_version_and_stale_tmp_cleanup(tmp_path):
    import os

    from deepcursive.textmodel.diacritics import DIACRITICS_CODE_VERSION

    cdir = tmp_path / "cache"
    sub = cdir / "ab"
    sub.mkdir(parents=True)
    stale = sub / ".tmp-stale.npz"
    stale.write_bytes(b"partial")
    old_ts = 1_000_000.0
    os.utime(stale, (old_ts, old_ts))

    cache = TextRunCache(root=cdir, enabled=True)
    assert not stale.exists()

    style = _make_text_style()
    eng = CursiveTextEngine(style, backend=FakeTextBackend(), use_cache=False)
    params = eng._cache_params(gen_path="single")
    assert params["diacritics_version"] == DIACRITICS_CODE_VERSION


def test_mps_fallback_process_wide_and_formula_engine_keeps_device(monkeypatch, synthetic_bank):
    import os
    from types import SimpleNamespace

    import torch

    from deepcursive.engines.model import ModelEngine, resolve_device
    from deepcursive.model.inkcode import InkCodec
    from deepcursive.model.latex_tokens import SPECIALS, LatexVocab
    from deepcursive.model.train import pick_device
    from deepcursive.textmodel import backend as backend_mod
    from deepcursive.textmodel.backend import enable_mps_fallback_for_process

    # No fake local scope wrapper.
    assert not hasattr(backend_mod, "_mps_fallback_scope")

    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    # Default glyphs engine and CPU text-engine do NOT touch PYTORCH_ENABLE_MPS_FALLBACK.
    doc = parse("Kratki tekst $x^2$.", "markdown")
    render_document(doc, seed=0, bank=synthetic_bank, text_engine="glyphs")
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ

    style = _make_text_style()
    render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_device="cpu",
        text_cache=False,
    )
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
    assert not enable_mps_fallback_for_process("cpu")

    # --text-engine model on MPS sets PYTORCH_ENABLE_MPS_FALLBACK=1 process-wide.
    class _FakeMpsBackend(FakeTextBackend):
        @property
        def device(self) -> str:
            return "mps"

    render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=_FakeMpsBackend(),
        text_device="mps",
        text_cache=False,
    )
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

    # In the SAME process after the text model on MPS, the formula ModelEngine still
    # honors its requested device (default 'cpu' and explicit device selection).
    seen_latex_devices: list[str] = []
    codec = InkCodec()
    vocab = LatexVocab(list(SPECIALS) + list("x^2"))
    s1 = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    s2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    toks = codec.encode([s1, s2]).tolist()

    class _RecordingFormulaModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(max_latex_len=16)
            self._param = torch.zeros(1, device="cpu")

        def parameters(self):
            return iter([self._param])

        def generate(self, latex, source=None, max_len=1024, temperature=0.7, top_p=0.95, generator=None):
            del source, max_len, temperature, top_p, generator
            seen_latex_devices.append(latex.device.type)
            return [list(toks) for _ in range(int(latex.shape[0]))]

    assert resolve_device(None) == "cpu"
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"
    assert pick_device(resolve_device(None)).type == "cpu"

    feng = ModelEngine(
        model=_RecordingFormulaModel(),
        codec=codec,
        vocab=vocab,
        device=None,
        verify="off",
        samples=1,
        use_cache=False,
    )
    assert feng.device_name == "cpu"
    ink = feng.render("x^2", np.random.default_rng(0))
    assert ink.strokes
    assert seen_latex_devices == ["cpu"]


def test_scrawler_glyph_source_second_reader_gate(tmp_path, synthetic_bank):
    from deepcursive.eval.judges import FakeJudge
    from deepcursive.eval.text_judges import FakeTextJudge
    from deepcursive.scrawler_glyphs import ScrawlerGlyphSource, _qwen_accepts_glyph

    # Unit checks on _qwen_accepts_glyph (catches bad b->6/26+1, i->-i, \ge->3, \mu->M).
    assert not _qwen_accepts_glyph("b", "2 b + 1", "6", "2b+1")
    assert not _qwen_accepts_glyph("b", "2 b + 1", "b", "26+1")
    assert _qwen_accepts_glyph("b", "2 b + 1", "b", "2b+1")
    assert not _qwen_accepts_glyph("i", "2 i + 1", "-i", "2i+1")
    assert _qwen_accepts_glyph("i", "2 i + 1", "i", "2i+1")
    assert not _qwen_accepts_glyph(r"\ge", r"a \ge b", "3", "a 3 b")
    assert _qwen_accepts_glyph(r"\ge", r"a \ge b", "≥", r"$ a \geq b $")
    assert not _qwen_accepts_glyph(r"\mu", r"2 \mu + 1", "M", "2μ+1")
    assert _qwen_accepts_glyph(r"\mu", r"2 \mu + 1", "μ", "2μ+1")
    assert _qwen_accepts_glyph("l", "2 l + 1", "ℓ", "2l+1")

    # End-to-end ScrawlerGlyphSource integration with FakeJudge + FakeTextJudge.
    class TinyGlyphModel:
        classes = ["b", "x"]

        def sample(self, labels, style_row, rng):
            return [{"strokes": [[[0.0, 0.0], [0.5, 1.0], [1.0, 0.2]]]} for _ in labels]

    class TinyPicker:
        index = {"b": 0, "x": 1}

        def pick(self, cands, cls, rel_height, force=False):
            return 0 if cands else None

    src = ScrawlerGlyphSource(
        glyph_model=TinyGlyphModel(),
        glyph_picker=TinyPicker(),
        style_row=np.zeros(4, dtype=np.float32),
        cache_dir=tmp_path / "gcache",
        carrier_bank=synthetic_bank,
        judge=FakeJudge(lambda _: "2 b + 1", name="fake-tt"),
        second_reader_judge=FakeTextJudge(lambda _: "6", name="qwen3vl"),
        candidates=2,
        retries=0,
    )
    assert src.judge_tag == "fake-tt+qwen3vl"
    # TexTeller passes "2 b + 1", but Qwen reads isolated "6" -> candidate rejected!
    assert src.variants("b") == []
    assert src.stats["second_reader_candidates_rejected"] >= 1
    src.close()


def _scale_char_slice_y(res: WriteResult, char_idx: int, factor: float) -> WriteResult:
    """Return a copy of ``res`` with character ``char_idx`` scaled vertically by ``factor``.

    The letter keeps standing on the baseline (its bottom, the largest y), as a
    letter written in the wrong case does.
    """
    starts = np.cumsum([0] + [max(1, int(d)) for d in res.durations])
    p0, p1 = int(starts[char_idx]), int(starts[char_idx + 1])
    pts = np.cumsum(res.deltas[:, :2], axis=0)
    base = float(np.max(pts[p0:p1, 1]))
    pts[p0:p1, 1] = base + float(factor) * (pts[p0:p1, 1] - base)
    deltas = res.deltas.copy()
    deltas[0, :2] = pts[0]
    deltas[1:, :2] = np.diff(pts, axis=0)
    return WriteResult(
        strokes=list(res.strokes),
        deltas=deltas,
        text=res.text,
        rendered_text=res.rendered_text,
        durations=list(res.durations),
        cer=res.cer,
        cos=res.cos,
        attempt_cers=list(res.attempt_cers),
        attempt_cos=list(res.attempt_cos),
        diacritics_applied=res.diacritics_applied,
        recognized_text=res.recognized_text,
        second_reader_reads=dict(res.second_reader_reads),
    )


def test_ambiguous_case_geometry_all_letters_and_length_mismatch():
    from deepcursive.textmodel.backend import check_ambiguous_case_geometry

    style = _make_text_style()
    backend = FakeTextBackend()

    # 1. 'varijable' with 'v' 2.8x taller than other lowercase letters, read as 'varijable' -> rejected.
    res_var_ok = _make_write_result(backend, style, "varijable", recognized_text="varijable", cer=0.0)
    ok_v, _ = check_write_result(res_var_ok, "varijable", known_chars=backend.known_chars, backend=backend)
    assert ok_v

    res_var_tall = _scale_char_slice_y(res_var_ok, 0, 2.8)
    ok_vt, reason_vt = check_ambiguous_case_geometry(
        res_var_tall.deltas,
        res_var_tall.rendered_text,
        res_var_tall.durations,
        "varijable",
        "varijable",
        style_x_height=backend.default_x_height,
    )
    assert not ok_vt and reason_vt == "case_geometry"
    ok_vt_chk, reason_vt_chk = check_write_result(
        res_var_tall, "varijable", known_chars=backend.known_chars, backend=backend
    )
    assert not ok_vt_chk and reason_vt_chk == "case_geometry"

    # 2. 'ovo je' with tall 'o' (read as 'ovo je') -> rejected; normal 'ovo je' -> accepted.
    # Also verifies style_x_height fallback because < 3 non-ambiguous lowercase body letters exist ('e' only).
    res_ovo_ok = _make_write_result(backend, style, "ovo je", recognized_text="ovo je", cer=0.0)
    ok_o, _ = check_write_result(res_ovo_ok, "ovo je", known_chars=backend.known_chars, backend=backend)
    assert ok_o

    res_ovo_tall = _scale_char_slice_y(res_ovo_ok, 0, 2.0)
    ok_ot, reason_ot = check_write_result(res_ovo_tall, "ovo je", known_chars=backend.known_chars, backend=backend)
    assert not ok_ot and reason_ot == "case_geometry"

    # 3. 'Skup' with short 'S' (read as 'Skup') -> rejected; normal tall 'S' -> accepted.
    res_skup_ok = _make_write_result(backend, style, "Skup", recognized_text="Skup", cer=0.0)
    ok_s, _ = check_write_result(res_skup_ok, "Skup", known_chars=backend.known_chars, backend=backend)
    assert ok_s

    res_skup_short = _scale_char_slice_y(res_skup_ok, 0, 0.55)
    ok_ss, reason_ss = check_write_result(res_skup_short, "Skup", known_chars=backend.known_chars, backend=backend)
    assert not ok_ss and reason_ss == "case_geometry"

    # 4. Ambiguous lowercase letters must NOT enter the reference median (otherwise inflating it).
    res_infl = _make_write_result(backend, style, "cosvwx aen", recognized_text="cosvwx aen", cer=0.0)
    for idx in range(6):  # scale all 6 ambiguous letters c,o,s,v,w,x to 2.0x while keeping a,e,n normal
        res_infl = _scale_char_slice_y(res_infl, idx, 2.0)
    ok_infl, reason_infl = check_write_result(res_infl, "cosvwx aen", known_chars=backend.known_chars, backend=backend)
    assert not ok_infl and reason_infl == "case_geometry"

    # 5. Finding 6: length mismatch between rendered_text and target_text returns (False, "case_geometry").
    ok_len, reason_len = check_ambiguous_case_geometry(
        res_var_ok.deltas,
        res_var_ok.rendered_text[:-1],
        res_var_ok.durations[:-1],
        "varijable",
        "varijable",
        style_x_height=backend.default_x_height,
    )
    assert not ok_len and reason_len == "case_geometry"


def test_second_reader_errors_short_preds_warnings_explicit_and_strict(tmp_path, monkeypatch, synthetic_bank, capsys):
    from deepcursive.eval.text_judges import FakeTextJudge
    from deepcursive.textmodel import write_line

    style = _make_text_style()
    backend = FakeTextBackend()

    # (a) & (c): Vision fails -> stats.second_reader_active updates from 'vision+qwen' to 'qwen',
    # then Qwen ALSO fails -> separate warning emitted for Qwen, stats.second_reader_active becomes 'off'.
    class _CrashJudge:
        def __init__(self, name: str) -> None:
            self.name = name
            self.version_tag = f"crash:{name}"

        def read(self, images):
            raise RuntimeError(f"{self.name} boom")

    warnings: list[str] = []
    eng_dual = CursiveTextEngine(
        style,
        backend=backend,
        use_cache=False,
        second_reader="auto",
        second_reader_judge=_CrashJudge("vision"),
        qwen_judge=_CrashJudge("qwen"),
        warn=warnings.append,
    )
    assert eng_dual.stats.second_reader_active == "vision+qwen"

    r_plain = write_line("Obicna recenica", style, backend=backend, seed=1, return_result=True)
    r_hr = write_line("Čista rečenica", style, backend=backend, seed=2, return_result=True)
    assert isinstance(r_plain, WriteResult) and isinstance(r_hr, WriteResult)

    # First batch triggers Vision failure only.
    outcomes1 = eng_dual._verify_candidates_batch([("Obicna recenica", r_plain)])
    assert outcomes1 == [(True, "")]
    assert eng_dual.stats.second_reader_active == "qwen"
    assert eng_dual.stats.second_reader_disabled == ["vision"]
    assert eng_dual.stats.accepted_without_second_reader == 1
    assert len(warnings) == 1 and "vision" in warnings[0].lower()

    # Second batch triggers Qwen failure -> independent warning (not suppressed by Vision's warning).
    outcomes2 = eng_dual._verify_candidates_batch([("Čista rečenica", r_hr)])
    assert outcomes2 == [(True, "")]
    assert eng_dual.stats.second_reader_active == "off"
    assert eng_dual.stats.second_reader_disabled == ["vision", "qwen"]
    assert eng_dual.stats.accepted_without_second_reader == 2
    assert len(warnings) == 2 and "qwen" in warnings[1].lower()
    summary = eng_dual.stats.summary()
    assert "second_reader=off" in summary
    assert "disabled=vision+qwen" in summary
    assert "2 accepted_without_second_reader" in summary

    # Subsequent long segment while readers are disabled is also counted; short (< 5 chars) is NOT.
    r_after = write_line("Naknadni tekst", style, backend=backend, seed=3, return_result=True)
    r_short = write_line("test", style, backend=backend, seed=4, return_result=True)
    assert isinstance(r_after, WriteResult) and isinstance(r_short, WriteResult)
    assert eng_dual._verify_result(r_after, "Naknadni tekst") == (True, "")
    assert eng_dual._verify_result(r_short, "test") == (True, "")
    assert eng_dual.stats.accepted_without_second_reader == 3
    assert len(warnings) == 2  # still no duplicate warnings

    # (b) Fewer predictions than images -> treated as exception: reader disabled, no partial caching,
    # both items counted in accepted_without_second_reader.
    class _ShortBatchJudge:
        name = "short-vision"
        version_tag = "short:vision"

        def read(self, images):
            return ["Prva recenica"]  # returns 1 prediction for 2 images

    short_warns: list[str] = []
    eng_short = CursiveTextEngine(
        style,
        backend=backend,
        use_cache=False,
        second_reader="vision",
        second_reader_judge=_ShortBatchJudge(),
        warn=short_warns.append,
    )
    r1 = write_line("Prva recenica", style, backend=backend, seed=10, return_result=True)
    r2 = write_line("Druga recenica", style, backend=backend, seed=11, return_result=True)
    assert isinstance(r1, WriteResult) and isinstance(r2, WriteResult)
    out_short = eng_short._verify_candidates_batch([("Prva recenica", r1), ("Druga recenica", r2)])
    assert out_short == [(True, ""), (True, "")]
    assert eng_short.stats.second_reader_active == "off"
    assert eng_short.stats.accepted_without_second_reader == 2
    assert r1.second_reader_reads == {} and r2.second_reader_reads == {}
    assert len(short_warns) == 1

    # (d) Explicit CLI --second-reader vision / qwen unavailable -> non-zero exit code with clear error.
    import deepcursive.eval.text_judges as tj_mod
    import deepcursive.textmodel.engine as eng_mod

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)
    save_text_style("mojrukopis", style.ref_lines, overwrite=True)
    monkeypatch.setattr(eng_mod, "ScrawlerBackend", lambda **kw: FakeTextBackend())
    monkeypatch.setattr(tj_mod, "apple_vision_available", lambda *a, **k: False)
    monkeypatch.setattr(tj_mod, "qwen_vl_available", lambda *a, **k: False)

    src = tmp_path / "doc.md"
    src.write_text("Kratka recenica za provjeru drugog citaca.\n", encoding="utf-8")
    out_pdf = tmp_path / "out.pdf"

    for explicit_mode in ("vision", "qwen"):
        code = cli.main(
            [
                "render",
                str(src),
                "-o",
                str(out_pdf),
                "--text-engine",
                "model",
                "--text-style",
                "mojrukopis",
                "--second-reader",
                explicit_mode,
            ]
        )
        assert code != 0
        err = capsys.readouterr().err
        assert "error:" in err.lower() and "unavailable" in err.lower()

    # --strict fails (RenderResult.strict_failures & CLI exit code 3) when a reader fails mid-render.
    doc = parse("Kratka recenica za provjeru strogog nacina.", "markdown")
    res_strict = render_document(
        doc,
        seed=0,
        bank=synthetic_bank,
        text_engine="model",
        text_style=style,
        text_backend=FakeTextBackend(),
        text_cache=False,
        text_second_reader="vision",
        text_second_reader_judge=_CrashJudge("vision"),
        warn=lambda _: None,
    )
    assert res_strict.text_stats is not None
    assert res_strict.text_stats.accepted_without_second_reader >= 1
    assert res_strict.text_stats.second_reader_active == "off"
    assert any(i.kind == "second_reader" for i in res_strict.strict_failures)

    monkeypatch.setattr(tj_mod, "apple_vision_available", lambda *a, **k: True)
    monkeypatch.setattr(tj_mod, "AppleVisionTextJudge", lambda *a, **k: _CrashJudge("vision"))
    code_strict = cli.main(
        [
            "render",
            str(src),
            "-o",
            str(out_pdf),
            "--text-engine",
            "model",
            "--text-style",
            "mojrukopis",
            "--second-reader",
            "vision",
            "--strict",
        ]
    )
    assert code_strict == 3
    err_strict = capsys.readouterr().err
    assert "second_reader" in err_strict or "second-reader" in err_strict


def test_scrawler_glyph_source_warns_and_counts_without_second_reader(tmp_path, monkeypatch, synthetic_bank):
    import deepcursive.eval.text_judges as tj_mod
    from deepcursive.eval.judges import FakeJudge
    from deepcursive.scrawler_glyphs import ScrawlerGlyphSource

    monkeypatch.setattr(tj_mod, "qwen_vl_available", lambda *a, **k: False)

    class TinyGlyphModel:
        classes = ["b", "x"]

        def sample(self, labels, style_row, rng):
            return [{"strokes": [[[0.0, 0.0], [0.5, 1.0], [1.0, 0.2]]]} for _ in labels]

    class TinyPicker:
        index = {"b": 0, "x": 1}

        def pick(self, cands, cls, rel_height, force=False):
            return 0 if cands else None

    warnings: list[str] = []
    # Return matching expression for either 'b' or 'x'.
    src = ScrawlerGlyphSource(
        glyph_model=TinyGlyphModel(),
        glyph_picker=TinyPicker(),
        style_row=np.zeros(4, dtype=np.float32),
        cache_dir=tmp_path / "gcache_no_qwen",
        carrier_bank=synthetic_bank,
        judge=FakeJudge(lambda _: "2 b + 1", name="fake-tt"),
        second_reader="qwen",
        warn=warnings.append,
        candidates=2,
        retries=0,
    )
    assert len(warnings) == 1
    assert "qwen" in warnings[0].lower() and "unavailable" in warnings[0].lower()
    assert src.judge_tag == "fake-tt"
    assert len(src.variants("b")) >= 1
    assert src.stats["glyphs_without_second_reader"] == 1
    summary = src.summary_stats()
    assert summary["glyphs_without_second_reader"] == 1
    assert summary["second_reader_active"] == "off"
    assert len(warnings) == 1
    src.close()


def test_second_reader_cache_key_hashes_raster_config(tmp_path, monkeypatch):
    import deepcursive.eval.text_judges as tj_mod
    from deepcursive.eval.text_judges import FakeTextJudge, raster_cfg_fingerprint

    style = _make_text_style()
    backend = FakeTextBackend()
    monkeypatch.setattr(tj_mod, "apple_vision_available", lambda *a, **k: True)
    monkeypatch.setattr(tj_mod, "qwen_vl_available", lambda *a, **k: True)

    class _SupportsSRBackend(FakeTextBackend):
        @property
        def supports_second_reader(self) -> bool:
            return True

    eng1 = CursiveTextEngine(style, backend=_SupportsSRBackend(), use_cache=False, second_reader="auto")
    vkey1 = eng1._vision_cache_key
    qkey1 = eng1._qwen_cache_key
    assert ":v1:" not in vkey1 and ":v1:" not in qkey1
    assert raster_cfg_fingerprint(tj_mod.VISION_RASTER_CFG) in vkey1
    assert raster_cfg_fingerprint(tj_mod.QWEN_RASTER_CFG) in qkey1

    # Changing raster cfg values without changing VISION_RASTER_NAME / QWEN_RASTER_NAME changes both keys.
    monkeypatch.setitem(tj_mod.VISION_RASTER_CFG, "line_width", 3.5)
    monkeypatch.setitem(tj_mod.QWEN_RASTER_CFG, "height", 256)
    eng2 = CursiveTextEngine(style, backend=_SupportsSRBackend(), use_cache=False, second_reader="auto")
    assert eng2._vision_cache_key != vkey1
    assert eng2._qwen_cache_key != qkey1
    assert eng2._cache_params(gen_path="single")["second_reader"] != eng1._cache_params(gen_path="single")["second_reader"]

    # Warm disk cache invalidates cached second-reader reads when raster settings change.
    cache_dir = tmp_path / "sr-raster-cache"
    monkeypatch.setitem(tj_mod.VISION_RASTER_CFG, "line_width", 2.0)
    judge1 = FakeTextJudge("Kratka recenica za test.", name="fake-vision")
    e_cold = CursiveTextEngine(
        style,
        backend=backend,
        use_cache=True,
        cache_dir=cache_dir,
        second_reader="vision",
        second_reader_judge=judge1,
    )
    out1 = e_cold._generate_many([("Kratka recenica za test.", 7)])
    assert out1[("Kratka recenica za test.", 7)] is not None
    assert sum(judge1.call_sizes) == 1

    monkeypatch.setitem(tj_mod.VISION_RASTER_CFG, "line_width", 3.0)
    judge2 = FakeTextJudge("Kratka recenica za test.", name="fake-vision")
    e_changed = CursiveTextEngine(
        style,
        backend=backend,
        use_cache=True,
        cache_dir=cache_dir,
        second_reader="vision",
        second_reader_judge=judge2,
    )
    out2 = e_changed._generate_many([("Kratka recenica za test.", 7)])
    assert out2[("Kratka recenica za test.", 7)] is not None
    assert sum(judge2.call_sizes) == 1



