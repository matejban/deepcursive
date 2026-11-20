"""Unit and dataset tests for stratified evaluation set construction."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from deepcursive import mathwriting
from deepcursive.eval.sets import (
    QUARTILES,
    build_eval_set,
    format_eval_set,
    load_eval_set,
    write_eval_set,
)
from deepcursive.paths import REPO_ROOT


def _write_synthetic_split(root: Path, split: str, labels: list[str]) -> None:
    from .conftest import fake_strokes, inkml

    rng = np.random.default_rng(123)
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for idx, label in enumerate(labels):
        (split_dir / f"s{idx:04d}.inkml").write_text(
            inkml(label, fake_strokes("short", rng)), encoding="utf-8"
        )


def test_build_eval_set_reproducible_and_stratified(tmp_path: Path):
    # Construct 40 formulas across clearly distinct token lengths (1..40).
    labels = ["+".join(["x"] * k) for k in range(1, 41)]
    _write_synthetic_split(tmp_path, "valid", labels)

    set_a = build_eval_set("valid", per_quartile=3, seed=0, root=tmp_path)
    set_b = build_eval_set("valid", per_quartile=3, seed=0, root=tmp_path)
    set_c = build_eval_set("valid", per_quartile=3, seed=7, root=tmp_path)

    assert len(set_a) == 12
    assert format_eval_set(set_a) == format_eval_set(set_b)
    assert [it.sample_id for it in set_a.items] != [it.sample_id for it in set_c.items]
    assert set_a.quartile_mode == "quantile"

    # Exactly 3 items per quartile, all unique IDs, round-robin order.
    counts = Counter(it.quartile for it in set_a.items)
    assert counts == {q: 3 for q in QUARTILES}
    assert len({it.sample_id for it in set_a.items}) == 12
    assert [it.quartile for it in set_a.items[:4]] == ["q1", "q2", "q3", "q4"]

    # Round-trip write/load preserves headers and items.
    out = write_eval_set(set_a, tmp_path / "devset.txt")
    loaded = load_eval_set(out)
    assert loaded.split == "valid"
    assert loaded.seed == 0
    assert loaded.items == set_a.items
    for q in QUARTILES:
        assert q in loaded.headers and "tokens" in loaded.headers[q]


def test_build_eval_set_rank_fallback_on_identical_lengths(tmp_path: Path):
    # All labels have identical length -> falls back cleanly to rank partitioning.
    _write_synthetic_split(tmp_path, "valid", ["a+b"] * 12)
    eval_set = build_eval_set("valid", per_quartile=2, seed=0, root=tmp_path)
    assert eval_set.quartile_mode == "rank"
    assert len(eval_set) == 8
    assert Counter(it.quartile for it in eval_set.items) == {q: 2 for q in QUARTILES}


def test_build_eval_set_errors_when_too_small(tmp_path: Path):
    _write_synthetic_split(tmp_path, "valid", ["x", "y", "z"])
    with pytest.raises(ValueError, match="need at least"):
        build_eval_set("valid", per_quartile=2, seed=0, root=tmp_path)


def test_committed_eval_sets_format_and_counts():
    dev = load_eval_set(REPO_ROOT / "eval" / "formula_devset.txt")
    test = load_eval_set(REPO_ROOT / "eval" / "formula_testset.txt")

    assert dev.split == "valid"
    assert dev.seed == 0
    assert len(dev) == 200
    assert Counter(it.quartile for it in dev.items) == {q: 50 for q in QUARTILES}

    assert test.split == "test"
    assert test.seed == 0
    assert len(test) == 500
    assert Counter(it.quartile for it in test.items) == {q: 125 for q in QUARTILES}


@pytest.mark.data
@pytest.mark.skipif(not mathwriting.is_available(), reason="MathWriting dataset not available")
def test_committed_eval_sets_match_regeneration():
    for split, per_q, filename in (
        ("valid", 50, "formula_devset.txt"),
        ("test", 125, "formula_testset.txt"),
    ):
        expected = format_eval_set(build_eval_set(split, per_quartile=per_q, seed=0))
        actual = (REPO_ROOT / "eval" / filename).read_text(encoding="utf-8")
        assert actual == expected
