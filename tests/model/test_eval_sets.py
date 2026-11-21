"""Unit and dataset tests for stratified evaluation set construction."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import re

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

_DEVSET_SHA256 = "c1a808bcdfa5e75eb2484301a7e0ead07067289cf868aae30096a4788841af10"
_TESTSET_SHA256 = "c146433652294638293f9559e6faa273d0b8ef8fdc2d018396ac7d0e991fbc0a"
_TOKEN_RANGE_RE = re.compile(r"^tokens (\d+\.\.\d+)\b")
_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _load_make_eval_sets_module():
    script_path = REPO_ROOT / "scripts" / "make_eval_sets.py"
    spec = importlib.util.spec_from_file_location("make_eval_sets", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_build_eval_set_exclude_ids_disjoint_reproducible_and_same_boundaries(tmp_path: Path):
    # 80 formulas with distinct token lengths (1..80 -> 20 per quartile).
    labels = ["+".join(["x"] * k) for k in range(1, 81)]
    _write_synthetic_split(tmp_path, "valid", labels)

    dev = build_eval_set("valid", per_quartile=3, seed=0, root=tmp_path)
    dev_ids = {it.sample_id for it in dev.items}

    # Also explicitly exclude the shortest and longest formulas to verify quartile
    # boundaries remain anchored to the full split rather than shifting.
    extra_excluded = dev_ids | {"s0000", "s0079"}
    val_a = build_eval_set(
        "valid", per_quartile=5, seed=1, root=tmp_path, exclude_ids=extra_excluded
    )
    val_b = build_eval_set(
        "valid", per_quartile=5, seed=1, root=tmp_path, exclude_ids=extra_excluded
    )

    assert format_eval_set(val_a) == format_eval_set(val_b)
    assert len(val_a) == 20
    assert Counter(it.quartile for it in val_a.items) == {q: 5 for q in QUARTILES}
    assert {it.sample_id for it in val_a.items}.isdisjoint(extra_excluded)
    assert val_a.quartile_mode == dev.quartile_mode == "quantile"
    assert [(s.min_tokens, s.max_tokens) for s in val_a.quartiles] == [
        (s.min_tokens, s.max_tokens) for s in dev.quartiles
    ]
    assert val_a.headers["excluded"] == str(len(extra_excluded))

    # Excluding too many items from one quartile raises ValueError rather than shifting boundaries.
    q1_ids = [f"s{idx:04d}" for idx in range(18)]
    with pytest.raises(ValueError, match="after excluding"):
        build_eval_set("valid", per_quartile=5, seed=1, root=tmp_path, exclude_ids=q1_ids)


def test_make_eval_sets_script_writes_and_checks_all_three_sets(tmp_path: Path):
    labels = ["+".join(["x"] * k) for k in range(1, 61)]
    data_root = tmp_path / "data"
    out_dir = tmp_path / "eval"
    _write_synthetic_split(data_root, "valid", labels)
    _write_synthetic_split(data_root, "test", labels)

    mod = _load_make_eval_sets_module()
    argv = [
        "--out-dir",
        str(out_dir),
        "--data-root",
        str(data_root),
        "--dev-per-quartile",
        "2",
        "--val-per-quartile",
        "4",
        "--test-per-quartile",
        "3",
    ]
    assert mod.main(argv) == 0

    dev_path = out_dir / "formula_devset.txt"
    val_path = out_dir / "formula_valset_1000.txt"
    test_path = out_dir / "formula_testset.txt"
    dev_bytes = dev_path.read_bytes()
    val_bytes = val_path.read_bytes()
    test_bytes = test_path.read_bytes()

    dev = load_eval_set(dev_path)
    val = load_eval_set(val_path)
    test = load_eval_set(test_path)
    assert dev.seed == 0 and len(dev) == 8
    assert val.seed == 1 and len(val) == 16
    assert test.seed == 0 and len(test) == 12
    assert {it.sample_id for it in val.items}.isdisjoint({it.sample_id for it in dev.items})
    assert Counter(it.quartile for it in val.items) == {q: 4 for q in QUARTILES}
    for q in QUARTILES:
        assert _TOKEN_RANGE_RE.match(val.headers[q]).group(1) == _TOKEN_RANGE_RE.match(
            dev.headers[q]
        ).group(1)

    # Re-running is deterministic and --check passes.
    assert mod.main(argv) == 0
    assert dev_path.read_bytes() == dev_bytes
    assert val_path.read_bytes() == val_bytes
    assert test_path.read_bytes() == test_bytes
    assert mod.main([*argv, "--check"]) == 0


def test_committed_eval_sets_format_and_counts():
    dev_path = REPO_ROOT / "eval" / "formula_devset.txt"
    val_path = REPO_ROOT / "eval" / "formula_valset_1000.txt"
    test_path = REPO_ROOT / "eval" / "formula_testset.txt"

    # Existing devset and testset must remain byte-identical.
    assert hashlib.sha256(dev_path.read_bytes()).hexdigest() == _DEVSET_SHA256
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == _TESTSET_SHA256

    dev = load_eval_set(dev_path)
    val = load_eval_set(val_path)
    test = load_eval_set(test_path)

    assert dev.split == "valid"
    assert dev.seed == 0
    assert len(dev) == 200
    assert Counter(it.quartile for it in dev.items) == {q: 50 for q in QUARTILES}

    assert val.split == "valid"
    assert val.seed == 1
    assert len(val) == 1000
    assert Counter(it.quartile for it in val.items) == {q: 250 for q in QUARTILES}
    assert [it.quartile for it in val.items[:8]] == ["q1", "q2", "q3", "q4", "q1", "q2", "q3", "q4"]
    assert {it.sample_id for it in val.items}.isdisjoint({it.sample_id for it in dev.items})
    assert all(_ID_RE.match(it.sample_id) for it in val.items)
    for q in QUARTILES:
        val_range = _TOKEN_RANGE_RE.match(val.headers[q])
        dev_range = _TOKEN_RANGE_RE.match(dev.headers[q])
        assert val_range is not None and dev_range is not None
        assert val_range.group(1) == dev_range.group(1)

    assert test.split == "test"
    assert test.seed == 0
    assert len(test) == 500
    assert Counter(it.quartile for it in test.items) == {q: 125 for q in QUARTILES}


@pytest.mark.data
@pytest.mark.skipif(not mathwriting.is_available(), reason="MathWriting dataset not available")
def test_committed_eval_sets_match_regeneration():
    dev_set = build_eval_set("valid", per_quartile=50, seed=0)
    dev_ids = {it.sample_id for it in dev_set.items}
    val_set_a = build_eval_set("valid", per_quartile=250, seed=1, exclude_ids=dev_ids)
    val_set_b = build_eval_set("valid", per_quartile=250, seed=1, exclude_ids=dev_ids)
    test_set = build_eval_set("test", per_quartile=125, seed=0)

    assert format_eval_set(val_set_a) == format_eval_set(val_set_b)
    assert {it.sample_id for it in val_set_a.items}.isdisjoint(dev_ids)

    for eval_set, filename in (
        (dev_set, "formula_devset.txt"),
        (val_set_a, "formula_valset_1000.txt"),
        (test_set, "formula_testset.txt"),
    ):
        expected = format_eval_set(eval_set)
        actual = (REPO_ROOT / "eval" / filename).read_text(encoding="utf-8")
        assert actual == expected
