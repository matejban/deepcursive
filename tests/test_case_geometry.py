"""Calibrated case-geometry check for same-shape letters (``c o s v w x z č ć š ž``).

The ink here is synthetic: every character is one slice of points whose top
and bottom are set in units of the lowercase body height (x-height), so each
test states exactly how tall a letter is relative to its segment. The default
body height (0.36 model units) matches the stock Scrawler model; the engine's
layout x-height prior (``DEFAULT_STYLE_X_HEIGHT``, 0.255) is deliberately
different, which is the situation that made short words fail before.
"""

from __future__ import annotations

import numpy as np
import pytest

from deepcursive.textmodel.backend import (
    AMBIGUOUS_LOWER_MAX_RATIO,
    AMBIGUOUS_MIN_REF_CHARS,
    AMBIGUOUS_UPPER_MIN_RATIO,
    SCRAWLER_CASE_BODY_HEIGHT,
    check_ambiguous_case_geometry,
    measure_ambiguous_letters,
)
from deepcursive.textmodel.diacritics import fold_croatian
from deepcursive.textmodel.engine import DEFAULT_STYLE_X_HEIGHT

BODY = 0.36  # model units, stock Scrawler body height
PTS = 40  # points per character

# (rise above the baseline, depth below the baseline) in body heights
LOWER_BODY = (1.0, 0.0)
ASCENDER = (2.1, 0.0)
DESCENDER = (1.0, 1.1)
UPPER = (2.1, 0.0)
_ASC = set("bdfhklt")
_DESC = set("gjpqy")


def _default_geom(ch: str) -> tuple[float, float]:
    if ch.isupper() or ch.isdigit():
        return UPPER
    if ch in _ASC:
        return ASCENDER
    if ch in _DESC:
        return DESCENDER
    return LOWER_BODY


def _synth(
    text: str,
    overrides: dict[int, tuple[float, float]] | None = None,
    *,
    body: float = BODY,
    baseline: float = 0.8,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, str, list[int]]:
    """Return ``(deltas, rendered_text, durations)`` for ``text`` (diacritics folded like stock Scrawler).

    ``overrides`` maps a character index of the rendered text to its
    ``(rise, depth)`` in body heights. ``jitter`` adds relative noise to every
    letter's rise to mimic handwriting variation.
    """
    rendered, _ = fold_croatian(text)
    rng = np.random.default_rng(seed)
    overrides = overrides or {}
    pts: list[np.ndarray] = []
    x = 0.0
    t = np.linspace(0.0, 2.0 * np.pi, PTS)
    for i, ch in enumerate(rendered):
        if ch == " ":
            xs = np.linspace(x, x + 0.3, PTS)
            pts.append(np.stack([xs, np.full(PTS, baseline - 0.5 * body)], axis=1))
            x += 0.35
            continue
        rise, depth = overrides.get(i, _default_geom(ch))
        if jitter:
            rise *= float(1.0 + rng.normal(0.0, jitter))
        top = baseline - rise * body  # y grows downwards, as in model output
        bottom = baseline + depth * body
        mid, amp = 0.5 * (top + bottom), 0.5 * (bottom - top)
        ys = mid - amp * np.cos(t)
        xs = x + np.linspace(0.0, 0.4, PTS)
        pts.append(np.stack([xs, ys], axis=1))
        x += 0.45
    p = np.concatenate(pts, axis=0)
    deltas = np.zeros((len(p), 3), dtype=np.float32)
    deltas[0, :2] = p[0]
    deltas[1:, :2] = np.diff(p, axis=0)
    return deltas, rendered, [PTS] * len(rendered)


def _check(
    text: str,
    overrides=None,
    *,
    style_x_height: float = DEFAULT_STYLE_X_HEIGHT,
    body_prior: float | None = SCRAWLER_CASE_BODY_HEIGHT,
    **kw,
) -> tuple[bool, str]:
    deltas, rendered, durations = _synth(text, overrides, **kw)
    return check_ambiguous_case_geometry(
        deltas, rendered, durations, text, style_x_height=style_x_height, body_prior=body_prior
    )


def _measures(
    text: str,
    overrides=None,
    *,
    style_x_height: float = DEFAULT_STYLE_X_HEIGHT,
    body_prior: float | None = SCRAWLER_CASE_BODY_HEIGHT,
    **kw,
):
    deltas, rendered, durations = _synth(text, overrides, **kw)
    return measure_ambiguous_letters(
        deltas, rendered, durations, text, style_x_height=style_x_height, body_prior=body_prior
    )


def test_thresholds_leave_a_dead_zone_between_cases():
    assert 1.0 < AMBIGUOUS_UPPER_MIN_RATIO < AMBIGUOUS_LOWER_MAX_RATIO < 2.0
    assert AMBIGUOUS_MIN_REF_CHARS == 3


# --- v6 false rejections: normal lowercase words must pass, long and short ---

V6_FALSE_REJECTIONS = [
    "prosječnu",
    "varijable",
    "desnoj",
    "strani",
    "postiže",
    "samo",
    "Uzajamna",
    "informacija",
    "nezavisne",
    "pojasa",
    "vrijedi",
    "Shannonova",
    "šuma",
    "šuma,",
]


@pytest.mark.parametrize("word", V6_FALSE_REJECTIONS)
def test_normal_words_from_v6_rejections_are_accepted(word):
    ok, reason = _check(word)
    assert ok, (word, reason, _measures(word))


@pytest.mark.parametrize("word", V6_FALSE_REJECTIONS)
def test_normal_words_pass_with_natural_height_variation(word):
    # Lowercase letters rise 0.8-1.3 body heights in real model output; with
    # 8 % noise on every letter no normal word may be rejected.
    for seed in range(20):
        ok, reason = _check(word, jitter=0.08, seed=seed)
        assert ok, (word, seed, reason)


def test_letter_with_a_rising_exit_stroke_or_descender_loop_is_lowercase():
    # 'v' ending in a connecting stroke up to 1.4x body, and a cursive 'z' with
    # a loop below the baseline: tall ink, but the top stays near the x-line.
    assert _check("varijable", {0: (1.4, 0.0)})[0]
    assert _check("Uzajamna", {1: (1.1, 1.2)})[0]
    assert _check("zbroj", {0: (1.05, 1.3)})[0]


# --- every ambiguous letter, both cases, long segments (>= 3 reference letters) ---

AMBIGUOUS_LOWER = list("cosvwxzčćšž")


@pytest.mark.parametrize("ch", AMBIGUOUS_LOWER)
def test_each_ambiguous_letter_lower_and_upper_case_long_segment(ch):
    lower = f"{ch}aman"
    upper = f"{ch.upper()}aman"
    # correct case passes
    assert _check(lower)[0]
    assert _check(upper)[0]
    # lowercase target written uppercase-tall -> rejected
    ok, reason = _check(lower, {0: UPPER})
    assert not ok and reason == "case_geometry"
    # uppercase target written at body height -> rejected
    ok, reason = _check(upper, {0: LOWER_BODY})
    assert not ok and reason == "case_geometry"


@pytest.mark.parametrize("ch", AMBIGUOUS_LOWER)
def test_each_ambiguous_letter_mid_word_and_short_word(ch):
    for word, idx in ((f"na{ch}e", 2), (f"o{ch}", 1), (f"{ch}", 0)):
        assert _check(word)[0], word
        ok, reason = _check(word, {idx: UPPER})
        assert not ok and reason == "case_geometry", word


# --- short segments (< 3 reference letters) ---


@pytest.mark.parametrize(
    ("word", "n_ref"),
    [("samo", 2), ("vrijedi", 2), ("postiže", 1), ("pojasa", 2), ("desnoj", 2), ("Ča", 1), ("ovo", 0), ("SOS", 0)],
)
def test_short_segments_use_available_reference_letters(word, n_ref):
    ms = _measures(word)
    assert ms is not None and ms
    assert {m.n_ref for m in ms} == {n_ref}
    ok, reason = _check(word)
    assert ok, (word, reason, ms)


@pytest.mark.parametrize("prior", [0.20, DEFAULT_STYLE_X_HEIGHT, 0.34, 0.42])
def test_short_words_do_not_depend_on_the_layout_x_height(prior):
    # The layout x-height the engine passes in can be anywhere in its
    # clipping range; the check must not turn it into a 1.4x shift.
    for word in ("samo", "postiže", "pojasa", "vrijedi", "desnoj", "Samo", "Zvuk"):
        ok, reason = _check(word, style_x_height=prior)
        assert ok, (word, prior, reason)


@pytest.mark.parametrize(
    ("word", "idx", "geom"),
    [
        ("samo", 0, UPPER),  # lowercase s written as capital
        ("samo", 3, UPPER),  # lowercase o written as capital
        ("postiže", 2, UPPER),
        ("vrijedi", 0, UPPER),
        ("Samo", 0, LOWER_BODY),  # capital S written lowercase
        ("Vrijedi", 0, LOWER_BODY),
        ("Ča", 0, LOWER_BODY),
        ("Zvuk", 0, LOWER_BODY),
    ],
)
def test_short_segments_still_catch_case_flips(word, idx, geom):
    ok, reason = _check(word, {idx: geom})
    assert not ok and reason == "case_geometry", (word, _measures(word, {idx: geom}))


def test_all_ambiguous_segments_compare_letters_with_each_other():
    # No reference letters at all: a segment of only ambiguous letters.
    assert _check("ovo")[0]
    assert _check("SOS")[0]
    assert _check("SVD")[0]
    assert not _check("ovo", {1: UPPER})[0]
    assert not _check("SOS", {1: LOWER_BODY})[0]


def test_reference_median_excludes_checked_letters():
    # Six oversized ambiguous letters must not inflate the reference made of 'a e n'.
    over = {i: UPPER for i in range(6)}
    ok, reason = _check("cosvwx aen", over)
    assert not ok and reason == "case_geometry"


def test_length_mismatch_and_bad_input_are_rejected():
    deltas, rendered, durations = _synth("varijable")
    assert check_ambiguous_case_geometry(deltas, rendered[:-1], durations[:-1], "varijable") == (
        False,
        "case_geometry",
    )
    assert check_ambiguous_case_geometry(deltas, rendered, durations[:-1], "varijable") == (False, "case_geometry")
    assert check_ambiguous_case_geometry(np.zeros((0, 3)), rendered, durations, "varijable") == (
        False,
        "case_geometry",
    )
    # no ambiguous letters -> nothing to check
    d2, r2, du2 = _synth("Hipoteza"[:4])
    assert check_ambiguous_case_geometry(d2, r2, du2, "Hipo") == (True, "")


def test_measure_reports_rise_and_reference_count():
    ms = _measures("prosječnu")
    assert ms is not None
    assert [m.char for m in ms] == ["o", "s", "c"]
    assert all(not m.is_upper for m in ms)
    assert all(m.n_ref == 4 for m in ms)  # r, e, n, u
    for m in ms:
        assert m.rise == pytest.approx(1.0, abs=0.05)
    caps = _measures("Shannon")
    assert caps is not None and caps[0].is_upper
    assert caps[0].rise == pytest.approx(UPPER[0], abs=0.1)


def test_engine_check_takes_the_prior_from_the_backend():
    from deepcursive.textmodel import FakeTextBackend, TextLine, TextStyle, write_line
    from deepcursive.textmodel.engine import WriteResult, check_write_result

    class _BodyBackend(FakeTextBackend):
        @property
        def case_body_height(self) -> float:
            return 0.43  # FakeTextBackend writes a body 0.43 high

    t = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float32)
    ref = TextLine(strokes=[np.stack([t, np.sin(t)], axis=1)], text="ref", id="r", source="test")
    style = TextStyle(name="t", ref_lines=[ref])
    for backend, ok_expected in ((FakeTextBackend(), False), (_BodyBackend(), True)):
        res = write_line("Ča", style, backend=backend, seed=0, return_result=True)
        assert isinstance(res, WriteResult)
        res.recognized_text, res.cer = "ca", 0.5
        # A layout x-height far from the model's body: only the backend prior saves "Ča".
        ok, reason = check_write_result(
            res, "Ča", known_chars=backend.known_chars, style_x_height=0.60, backend=backend
        )
        assert ok is ok_expected, reason


def test_scrawler_backend_exposes_its_body_prior():
    from deepcursive.textmodel.backend import ScrawlerBackend

    assert ScrawlerBackend.case_body_height.fget(None) == SCRAWLER_CASE_BODY_HEIGHT
    # The layout x-height prior is not in the same units; it must not be mistaken for it.
    assert SCRAWLER_CASE_BODY_HEIGHT > DEFAULT_STYLE_X_HEIGHT * 1.2


def test_scrawler_attempt_selection_uses_the_body_prior():
    # ScrawlerBackend picks among its attempts with ``_is_strict_match``; a
    # normal short word must count as a strict match there too.
    from deepcursive.textmodel.backend import _is_strict_match

    for word in ("samo", "pojasa", "desnoj", "vrijedi", "postize"):
        deltas, rendered, durations = _synth(word)
        assert _is_strict_match(rendered, rendered, 0.0, deltas=deltas, durations=durations), word
        first = next(i for i, ch in enumerate(word) if ch in "cosvwxz")
        tall, _, _ = _synth(word, {first: UPPER})
        assert not _is_strict_match(rendered, rendered, 0.0, deltas=tall, durations=durations), word


def test_dead_zone_lowercase_read_as_capital_is_rejected():
    # 'cija' from v7: lowercase c rising 1.37 body heights, recogniser read 'Cija'.
    deltas, rendered, durations = _synth("cija", {0: (1.45, 0.0)})
    kw = dict(body_prior=SCRAWLER_CASE_BODY_HEIGHT)
    assert check_ambiguous_case_geometry(deltas, rendered, durations, "cija", "cija", **kw) == (True, "")
    assert check_ambiguous_case_geometry(deltas, rendered, durations, "cija", "Cija", **kw) == (False, "case_geometry")
    # Below the dead zone the recogniser's case reading does not matter.
    deltas, rendered, durations = _synth("cija", {0: (1.2, 0.0)})
    assert check_ambiguous_case_geometry(deltas, rendered, durations, "cija", "Cija", **kw) == (True, "")
    # Capitals are not tie-broken by the recogniser (it often reads them lowercase).
    deltas, rendered, durations = _synth("Samo", {0: (1.5, 0.0)})
    assert check_ambiguous_case_geometry(deltas, rendered, durations, "Samo", "samo", **kw) == (True, "")
    # An unaligned hypothesis is ignored.
    deltas, rendered, durations = _synth("cija", {0: (1.45, 0.0)})
    assert check_ambiguous_case_geometry(deltas, rendered, durations, "cija", "Cijaa", **kw) == (True, "")
