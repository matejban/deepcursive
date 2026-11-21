"""Style pack from mined symbols: format, review sheets and style-prune."""

from __future__ import annotations

import json

import numpy as np
import pytest

from deepcursive.cli import main
from deepcursive.mined_style import (
    build_mined_pack,
    label_slug,
    mine_alignments,
    parse_reject,
    prune_style,
    rank_variants,
    read_mined,
    write_review,
)
from deepcursive.styles import load_pack, load_style
from deepcursive.symbol_mining import ShapeReference, symbol_from_strokes
from notes_sim import write_formula

FORMULAS = [r"x_i=a+b", r"y=ax+b", r"p(x)=1-p", r"H(x)=x+1", r"\alpha+x=y", r"a+b=b+a"]


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture()
def mined(synthetic_bank, tmp_path):
    rng = np.random.default_rng(0)
    formulas = []
    for k in range(4):
        for j, latex in enumerate(FORMULAS):
            sim = write_formula(latex, synthetic_bank, rng, origin=(40.0, 60.0 + 40 * j))
            formulas.append({"id": f"p{k + 1:02d}-c{j:03d}", "page": k + 1, "bbox": [0, 0, 1, 1],
                             "latex": latex, "strokes": sim.strokes})
    out = tmp_path / "mine"
    res = mine_alignments(formulas, out, reference=synthetic_bank,
                          shape_reference=ShapeReference(synthetic_bank))
    assert res["formulas"] == len(formulas)
    return out / "mined.jsonl"


def test_mined_records(mined):
    recs = read_mined(mined)
    assert len(recs) > 50
    r = recs[0]
    assert set(r) >= {"id", "formula", "page", "label", "latex", "status", "strokes", "cost", "shape_rank"}
    assert ":" not in r["id"]  # a ':' in a source would read as a habit variant in StyleWriter
    summary = json.loads((mined.parent / "alignment.json").read_text())
    assert summary["summary"]["status"].get("full", 0) >= len(FORMULAS)


def test_pack_has_the_build_style_format(mined, data_dir):
    rep = build_mined_pack(mined, "mine")
    d = data_dir / "styles" / "mine"
    assert {p.name for p in d.iterdir()} >= {"bank.npz", "meta.json", "report.json", "variants.json"}
    meta = json.loads((d / "meta.json").read_text())
    assert meta["kind"] == "personal" and meta["name"] == "mine"
    bank = load_pack("mine")
    assert len(bank) == meta["variants"] == rep["variants"]
    assert {"x", "a", "b", "=", "+"} <= set(bank.labels())
    info = json.loads((d / "variants.json").read_text())
    assert len(info) == len(bank)
    for lab in bank.labels():
        nums = [v["number"] for v in info if v["label"] == lab]
        assert nums == list(range(1, len(nums) + 1))  # numbered in sheet order
        flagged = [v["flags"] != [] for v in info if v["label"] == lab]
        assert flagged == sorted(flagged)  # flagged ones last
    writer = load_style("mine", warn=lambda m: None)
    assert writer.origin_of("x") == "mine"


def test_rank_variants_flags_outliers(synthetic_bank):
    recs, syms = [], []
    for k in range(6):
        v = synthetic_bank.variants("x")[k % 2]
        syms.append(v)
        recs.append({"status": "full", "shape_rank": 1})
    odd = synthetic_bank.variants(r"\alpha")[0]
    syms.append(odd)
    recs.append({"status": "partial", "shape_rank": 30, "shape_top": [r"\alpha"]})
    ranks = rank_variants(recs, syms)
    assert not any(r["flags"] for r in ranks[:6])
    assert ranks[6]["flags"] and ranks[6]["excluded"]
    assert ranks[6]["score"] > max(r["score"] for r in ranks[:6])


def test_few_variants_need_a_matching_reference_shape(synthetic_bank):
    x = synthetic_bank.variants("x")
    syms = [x[0], x[1], x[0]]
    recs = [{"status": "full", "shape_rank": 1}, {"status": "full", "shape_rank": 9},
            {"status": "full", "shape_rank": 0}]
    ranks = rank_variants(recs, syms)
    assert [r["excluded"] for r in ranks] == [False, True, True]
    assert any("no reference" in f for f in ranks[2]["reasons"])
    # Without any reference reading (no shape_rank at all) nothing is dropped for it.
    assert not any(r["excluded"] for r in rank_variants([{"status": "full"}] * 3, syms))


def test_rare_labels_are_always_flagged(synthetic_bank):
    syms = synthetic_bank.variants("x")[:2]
    ranks = rank_variants([{"status": "full", "shape_rank": 1}] * 2, syms)
    assert all(r["flags"] and not r["excluded"] for r in ranks)
    assert ranks[0]["flags"][-1] == "only 2 variants"


def test_a_dash_read_as_cdot_is_dropped(synthetic_bank):
    dash = synthetic_bank.variants("x")[0]  # any mark larger than a dot
    rec = {"status": "full", "label": r"\cdot", "em_pt": dash.source_size}  # 1.0 em
    assert rank_variants([rec], [dash])[0]["excluded"]
    rec["em_pt"] = dash.source_size * 20  # 0.05 em: a real dot
    assert not rank_variants([rec], [dash])[0]["excluded"]


def test_rank_variants_counts_kept_after_exclusion(synthetic_bank):
    x = synthetic_bank.variants("x")
    # 2 raw candidates, 1 excluded -> surviving variant must say "only 1 variant", not "only 2 variants".
    recs = [{"status": "full", "shape_rank": 1}, {"status": "full", "shape_rank": 20}]
    ranks = rank_variants(recs, [x[0], x[1]])
    assert [r["excluded"] for r in ranks] == [False, True]
    assert "only 1 variant" in ranks[0]["flags"]
    assert "only 2 variants" not in ranks[0]["flags"]

    # 5 raw candidates, 3 outliers excluded -> 2 surviving variants must be flagged "only 2 variants".
    others = [synthetic_bank.variants(lab)[0] for lab in (r"\alpha", "+", "=")]
    recs5 = [
        {"status": "full", "shape_rank": 1},
        {"status": "full", "shape_rank": 2},
        {"status": "partial", "shape_rank": 20},
        {"status": "partial", "shape_rank": 25},
        {"status": "partial", "shape_rank": 30},
    ]
    ranks5 = rank_variants(recs5, [x[0], x[1], *others])
    kept5 = [r for r in ranks5 if not r["excluded"]]
    assert len(kept5) == 2
    assert all("only 2 variants" in r["flags"] for r in kept5)


def test_rank_variants_personal_habit_dots_and_confirmed_rare(synthetic_bank):
    # Dots are exempt from shape_rank, FEW_MAX_RANK, and small-size penalties.
    dot = symbol_from_strokes([np.array([[10.0, 10.0]])], ".")
    big_dot = symbol_from_strokes([np.array([[10.0, 10.0], [11.0, 11.0]])], ".")
    dot_recs = [
        {"status": "full", "label": ".", "em_pt": 20.0, "shape_rank": 40, "shape_top": [","]},
        {"status": "full", "label": ".", "em_pt": 20.0, "shape_rank": 35, "shape_top": [","]},
    ]
    dot_ranks = rank_variants(dot_recs, [dot, dot])
    assert not any(r["excluded"] for r in dot_ranks)
    assert not any("shape closer" in f for r in dot_ranks for f in r["reasons"])

    # Clean zero-size dot among slightly larger dots is not penalized for being smaller than median.
    mixed_dot_recs = [{"status": "full", "label": ".", "em_pt": 20.0}] * 5
    mixed_ranks = rank_variants(mixed_dot_recs, [dot, big_dot, big_dot, big_dot, big_dot])
    assert not any("size" in f for f in mixed_ranks[0]["reasons"])

    # Consistent personal habit (n >= 4, low typicality) is not orange-flagged just for high shape_rank.
    one = synthetic_bank.variants("x")[0]
    habit_recs = [{"status": "full", "shape_rank": 12, "shape_top": [r"\Lambda"]} for _ in range(6)]
    habit_ranks = rank_variants(habit_recs, [one] * 6)
    assert not any(r["excluded"] for r in habit_ranks)
    assert not any(r["flags"] for r in habit_ranks)

    # Human-confirmed rare symbol (status=="full", transcribed) tolerates shape_rank up to 15.
    x = synthetic_bank.variants("x")
    rare_recs = [
        {"status": "full", "shape_rank": 10, "transcribed": "L1"},
        {"status": "full", "shape_rank": 10},  # not confirmed: still dropped
    ]
    rare_ranks = rank_variants(rare_recs, [x[0], x[1]])
    assert [r["excluded"] for r in rare_ranks] == [False, True]


def test_transcription_check_drops_contradicted_symbols():
    from deepcursive.mined_style import check_with_transcription, label_in_text

    assert label_in_text(r"\rightarrow", "a \u2192 b") and label_in_text(r"\alpha", "$\\alpha$")
    assert label_in_text(r"\mu", "\u03bc = 0") and not label_in_text(r"\in", "$\\infty$")
    # Letters: only inside the formulas of a line that has any, not in command names.
    assert not label_in_text("n", "dimensions $x_m$") and label_in_text("y", "sum $xy$")
    assert not label_in_text("n", "$\\infty$") and label_in_text("n", "some dimension")
    lines = [{"id": "L1", "page": 1, "bbox": [0, 0, 100, 10]}, {"id": "L2", "page": 1, "bbox": [0, 20, 100, 30]},
             {"id": "L3", "page": 1, "bbox": [0, 40, 100, 50]}, {"id": "L4", "page": 1, "bbox": [0, 60, 100, 70]}]
    texts = {"L1": "$x_1 = 0$", "L2": "sum $x$"}

    def rec(label, y):
        return {"id": f"{label}{y}", "page": 1, "label": label, "strokes": [[[10, y], [12, y + 5]]]}

    recs = [rec("x", 2), rec("X", 2), rec("1", 22), rec("x", 42), rec("y", 62), rec("z", 90)]
    kept, stats = check_with_transcription(recs, lines, texts, skipped=["L4"])
    assert [r["id"] for r in kept] == ["x2", "x42", "z90"]  # L3 not transcribed, z90 in no line
    assert kept[0]["transcribed"] == "L1"
    assert stats == {"confirmed": 1, "contradicted": 2, "not transcribed": 1, "line skipped": 1, "no line": 1}


def test_label_in_text_synonyms_display_math_and_text_macros():
    from deepcursive.mined_style import check_with_transcription, label_in_text

    # LaTeX command synonyms in both directions and Unicode equivalents.
    assert label_in_text(r"\ne", r"$a \neq 0$")
    assert label_in_text(r"\neq", r"$a \ne 0$")
    assert label_in_text(r"\le", r"$x \leq 1$")
    assert label_in_text(r"\leq", r"$x \le 1$")
    assert label_in_text(r"\ge", r"$x \geq 1$")
    assert label_in_text(r"\rightarrow", r"$A \to B$")
    assert label_in_text(r"\to", r"$A \rightarrow B$")
    assert label_in_text(r"\epsilon", r"$\varepsilon > 0$")
    assert label_in_text(r"\phi", r"$\varphi = 0$")
    assert label_in_text(r"\le", "x \u2264 1")
    assert label_in_text(r"\ne", "a \u2260 0")

    # Display math $$...$$ must not yield empty spans.
    assert label_in_text("x", "$$x+y$$")
    assert label_in_text("y", "note: $$x+y$$")
    assert not label_in_text("n", "note: $$x+y$$")

    # Environment names and \text{...} / \mathrm{...} arguments do not count as math letters.
    assert not label_in_text("c", r"$\begin{cases} 1, & x>0 \\ 0, & \text{otherwise} \end{cases}$")
    assert not label_in_text("e", r"$\begin{cases} 1, & \mathrm{else} \end{cases}$")
    assert label_in_text("x", r"$\begin{cases} x, & \text{otherwise} \end{cases}$")

    # Non-math heading/prose lines in a $-delimited transcription drop hallucinated symbols.
    lines = [{"id": "L1", "page": 1, "bbox": [0, 0, 100, 10]}, {"id": "L2", "page": 1, "bbox": [0, 20, 100, 30]}]
    texts = {"L1": "$x = 1$", "L2": "EXAMPLE HEADING"}
    recs = [
        {"id": "x1", "page": 1, "label": "x", "strokes": [[[10, 2], [12, 7]]]},
        {"id": "E2", "page": 1, "label": "E", "strokes": [[[10, 22], [12, 27]]]},
    ]
    kept, stats = check_with_transcription(recs, lines, texts)
    assert [r["id"] for r in kept] == ["x1"]
    assert stats["confirmed"] == 1 and stats.get("prose line", 0) + stats.get("contradicted", 0) == 1


def test_review_sheets_and_prune(mined, data_dir, tmp_path, capsys):
    build_mined_pack(mined, "mine")
    review = tmp_path / "review"
    index = write_review("mine", review)
    bank = load_pack("mine")
    for lab in bank.labels():
        assert (review / f"{label_slug(lab)}.png").is_file()
    html = index.read_text()
    assert "style-prune mine" in html and "x" in html
    reject = review / "reject.txt"
    assert reject.read_text().startswith("#")
    (review / "cap-Q.png").write_bytes(b"")  # sheet of a label a rebuilt pack no longer has
    write_review("mine", review)
    assert not (review / "cap-Q.png").exists() and (review / f"{label_slug('x')}.png").is_file()
    n_x = len(bank.variants("x"))
    reject.write_text(reject.read_text() + "x:1\nx:2\n=:1\n# comment\n")
    assert main(["style-prune", "mine", "--reject", str(reject)]) == 0
    after = load_pack("mine")
    assert len(after.variants("x")) == n_x - 2
    assert len(after) == len(bank) - 3
    info = json.loads((data_dir / "styles" / "mine" / "variants.json").read_text())
    assert {v["number"] for v in info if v["label"] == "x"} == set(range(3, n_x + 1))  # numbers kept
    rep = json.loads((data_dir / "styles" / "mine" / "report.json").read_text())
    assert len(rep["pruned"]) == 3
    # Again with the same list: nothing more is removed, the numbers are reported.
    res = prune_style("mine", reject)
    assert res["removed"] == 0 and res["unknown"] == ["=:1", "x:1", "x:2"]
    assert len(load_pack("mine")) == len(after)


def test_prune_cli_errors(mined, data_dir, tmp_path):
    build_mined_pack(mined, "mine")
    bad = tmp_path / "bad.txt"
    bad.write_text("x-1\n")
    assert main(["style-prune", "mine", "--reject", str(bad)]) == 2
    assert main(["style-prune", "mine", "--reject", str(tmp_path / "missing.txt")]) == 2
    assert main(["style-prune", "nope", "--reject", str(bad)]) == 2


def test_parse_reject():
    text = "# c\n\nx:12\n\\alpha:3\n::2\n  (:1 \n"
    assert parse_reject(text) == [("x", 12), (r"\alpha", 3), (":", 2), ("(", 1)]
    with pytest.raises(ValueError):
        parse_reject("x\n")


def test_label_slugs_are_unique_on_case_insensitive_file_systems(synthetic_bank):
    labels = synthetic_bank.labels()
    slugs = [label_slug(lab).lower() for lab in labels]
    assert len(set(slugs)) == len(labels)
    assert label_slug("X") != label_slug("x")
    assert "/" not in "".join(label_slug(lab) for lab in labels)


def test_symbol_from_strokes():
    sym = symbol_from_strokes([np.array([[0, 0], [10, 0]]), np.array([[0, 4], [10, 4]])], "=")
    assert sym.label == "=" and len(sym.strokes) == 2
    assert symbol_from_strokes([], "x") is None


def test_mine_from_transcriptions_recovers_and_deduplicates(synthetic_bank):
    from deepcursive.mined_style import mine_from_transcriptions
    from deepcursive.notes import FORMULA

    rng = np.random.default_rng(11)
    # 1. Single formula chunk that the judge missed, transcription has $\alpha+\beta=\sigma$.
    sim1 = write_formula(r"\alpha+\beta=\sigma", synthetic_bank, rng, size=22.0, origin=(40.0, 60.0))
    pts1 = np.concatenate(sim1.strokes)
    box1 = [float(pts1[:, 0].min()), float(pts1[:, 1].min()), float(pts1[:, 0].max()), float(pts1[:, 1].max())]

    # 2. A formula split across two chunks on one line: "x" and "+y" with a wide gap.
    sim2 = write_formula(r"x+y=1", synthetic_bank, rng, size=22.0, origin=(40.0, 140.0))
    pts2 = np.concatenate(sim2.strokes)
    box2 = [float(pts2[:, 0].min()), float(pts2[:, 1].min()), float(pts2[:, 0].max()), float(pts2[:, 1].max())]
    n1 = len(sim1.strokes)
    n2 = len(sim2.strokes)
    mid = n2 // 2

    # 3. Matrix cell expression: chunk writes "1-\alpha" while transcription has a pmatrix.
    sim3 = write_formula(r"1-\alpha", synthetic_bank, rng, size=22.0, origin=(40.0, 220.0))
    pts3 = np.concatenate(sim3.strokes)
    box3 = [float(pts3[:, 0].min()), float(pts3[:, 1].min()), float(pts3[:, 0].max()), float(pts3[:, 1].max())]
    n3_start = n1 + n2

    page_strokes = {0: list(sim1.strokes) + list(sim2.strokes) + list(sim3.strokes)}
    segments = [
        {"page": 1, "chunk": 0, "kind": FORMULA, "strokes": list(range(n1)), "bbox": box1, "unit": 12.0},
        {"page": 1, "chunk": 1, "kind": FORMULA, "strokes": list(range(n1, n1 + mid)),
         "bbox": [box2[0], box2[1], 0.5 * (box2[0] + box2[2]), box2[3]], "unit": 12.0},
        {"page": 1, "chunk": 2, "kind": FORMULA, "strokes": list(range(n1 + mid, n1 + n2)),
         "bbox": [0.5 * (box2[0] + box2[2]), box2[1], box2[2], box2[3]], "unit": 12.0},
        {"page": 1, "chunk": 3, "kind": FORMULA, "strokes": list(range(n3_start, n3_start + len(sim3.strokes))),
         "bbox": box3, "unit": 12.0},
    ]
    lines = [
        {"id": "p01-001", "page": 1, "bbox": box1},
        {"id": "p01-002", "page": 1, "bbox": box2},
        {"id": "p01-003", "page": 1, "bbox": box3},
    ]
    texts = {
        "p01-001": r"Note: $\alpha+\beta=\sigma$",
        "p01-002": r"$x+y=1$",
        "p01-003": r"$\begin{pmatrix} 1-\alpha & \alpha \\ 0 & 1 \end{pmatrix}$",
    }
    # Pretend the judge already mined the first symbol of sim1 (should not be duplicated).
    first_strokes = [sim1.strokes[k] for k in range(len(sim1.strokes)) if sim1.symbol_of[k] == 0]
    existing = [{"id": "p01-c000-s00", "page": 1, "label": sim1.labels[0],
                 "strokes": [np.round(s, 2).tolist() for s in first_strokes]}]
    added, stats = mine_from_transcriptions(
        page_strokes, segments, lines, texts,
        existing=existing, reference=synthetic_bank, shape_reference=ShapeReference(synthetic_bank),
    )
    labels = [r["label"] for r in added]
    assert r"\beta" in labels and r"\sigma" in labels
    assert "x" in labels and "y" in labels
    assert r"\alpha" in labels  # from line 3 (and/or line 1 if not first)
    assert all(r["judge"] == "transcription" and r.get("transcribed") for r in added)
    # The already-mined first symbol of sim1 must not be duplicated.
    assert not any(r["page"] == 1 and r["transcribed"] == "p01-001" and r["label"] == sim1.labels[0] for r in added)
    assert stats["symbols"] == len(added)


def test_mine_notes_script_is_generic(synthetic_bank, data_dir, tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    from test_remarkable import make_pdf

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "mine_notes.py"
    spec = importlib.util.spec_from_file_location("mine_notes_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Create a tiny PDF with one formula written as vector strokes (no hardcoded device page size).
    rng = np.random.default_rng(7)
    sim = write_formula("a+b=1", synthetic_bank, rng, size=22.0, origin=(40.0, 100.0))
    ops = ["1.27 w 0 0 0 RG"]
    page_h = 500.0
    for st in sim.strokes:
        pts = [(float(x), page_h - float(y)) for x, y in st]
        ops.append(f"{pts[0][0]:.2f} {pts[0][1]:.2f} m " + " ".join(f"{x:.2f} {y:.2f} l" for x, y in pts[1:]) + " S")
    pdf = tmp_path / "someone.pdf"
    pdf.write_bytes(make_pdf([{"contents": [("\n".join(ops).encode("ascii"), False)],
                               "attrs": f"/MediaBox [0 0 400 {int(page_h)}]"}]))

    # Self-contained transcriptions JSON (no retci.json / transkripcija.json needed).
    all_pts = np.concatenate(sim.strokes)
    bbox = [float(all_pts[:, 0].min()) - 2, float(all_pts[:, 1].min()) - 2,
            float(all_pts[:, 0].max()) + 2, float(all_pts[:, 1].max()) + 2]
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps([{"id": "L1", "page": 1, "bbox": bbox, "text": "$a+b=1$"}]), encoding="utf-8")

    # Works with ONLY --pdf, --name, --transcriptions, --no-judge (no --out, no --lines).
    assert mod.main(["--pdf", str(pdf), "--name", "alice", "--transcriptions", str(tr), "--no-judge"]) == 0
    bank = load_pack("alice")
    assert {"a", "+", "b", "=", "1"} <= set(bank.labels())
    # Default --out landed under DEEPCURSIVE_DATA/alice.
    assert (data_dir / "alice" / "mined.jsonl").is_file()

    # Staleness warning when judge.jsonl is newer than mined.jsonl during --stages pack.
    import os
    judge_p = data_dir / "alice" / "judge.jsonl"
    judge_p.write_text("", encoding="utf-8")
    mined_p = data_dir / "alice" / "mined.jsonl"
    t = mined_p.stat().st_mtime
    os.utime(judge_p, (t + 60, t + 60))
    capsys.readouterr()
    assert mod.main(["--pdf", str(pdf), "--name", "alice", "--stages", "pack", "--no-judge"]) == 0
    assert "newer than" in capsys.readouterr().err.lower()
