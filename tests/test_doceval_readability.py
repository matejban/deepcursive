"""Tests for Groups 2, 3 and the Group 5 reference of whole-document evaluation.

No judge weights and no personal data: formula and text readers are fakes,
documents are the public examples or inline snippets, and calibration lines
are synthetic strokes.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcursive import inkprobe, render
from deepcursive.doceval.config import (
    DEFAULT_TARGETS_PATH,
    EvalTargets,
    load_targets,
    readability_baseline,
    resolve_reference_source,
)
from deepcursive.doceval.readability import (
    JudgeStrokeReader,
    DiacriticMergeReader,
    extract_formulas,
    extract_text_runs,
    measure_formula_readability,
    measure_text_readability,
    merge_diacritics,
    score_text,
)
from deepcursive.doceval.report import render_markdown, report_to_dict
from deepcursive.doceval.runner import evaluate_document, evaluate_suite
from deepcursive.eval.judges import FakeJudge, JudgeError
from deepcursive.render import kind_of, parse, render_document

REPO_ROOT = Path(__file__).resolve().parents[1]
RASTER = {"height": 64, "padding": 0.12, "line_width": None, "max_width": None, "smooth": True}

DOC_MD = (
    "# Naslov\n\n"
    "Prvi odlomak s formulom $a + b = c$ i riječima šuma, žaba, čaša.\n\n"
    "$$x^2 + y^2 = z^2$$\n\n"
    "Drugi odlomak bez formula, ali s ćelijom i đakom.\n"
)


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"deepcursive_{name}_script", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reader(answer="x", name="fake") -> JudgeStrokeReader:
    return JudgeStrokeReader(FakeJudge(answer, name=name), dict(RASTER), name=name)


def _render_probed(text: str, bank, seed: int = 0, kind: str = "markdown"):
    doc = parse(text, kind)
    with inkprobe.probing() as probe:
        res = render_document(doc, seed=seed, bank=bank, warn=lambda m: None)
    return res, probe


@pytest.fixture
def fake_default_bank(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


# --------------------------------------------------------------------------
# Provenance tags
# --------------------------------------------------------------------------


def test_probe_is_noop_outside_and_keeps_pdf_byte_identical(synthetic_bank):
    doc = parse(DOC_MD, "markdown")
    plain = render_document(doc, seed=0, bank=synthetic_bank, warn=lambda m: None)
    assert all(inkprobe.tag_of(s) is None for p in plain.pages for s in p.strokes)
    probed, probe = _render_probed(DOC_MD, synthetic_bank)
    assert probed.pdf == plain.pdf
    assert inkprobe.active() is None
    tagged = sum(inkprobe.tag_of(s) is not None for p in probed.pages for s in p.strokes)
    total = sum(len(p.strokes) for p in probed.pages)
    assert tagged > 0.9 * total
    # Tag values do not change the numbers.
    for a, b in zip(plain.pages[0].strokes, probed.pages[0].strokes):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_formulas_and_text_runs_are_cut_from_the_page(synthetic_bank):
    res, probe = _render_probed(DOC_MD, synthetic_bank)
    formulas = extract_formulas(res.pages, probe)
    sources = [f.latex for f in formulas]
    assert "a + b = c" in sources and "x^2 + y^2 = z^2" in sources
    for f in formulas:
        page_ids = {id(s) for s in res.pages[f.page].strokes}
        assert f.strokes and all(len(s) > 0 for s in f.strokes)
        assert len(page_ids) >= len(f.strokes)
    runs = extract_text_runs(res.pages, probe)
    texts = [r.text for r in runs]
    joined = " ".join(texts)
    assert "Naslov" in texts
    assert "šuma," in joined and "đakom." in joined
    # A run never contains formula source and is broken at the inline formula.
    assert not any("a + b" in t for t in texts)
    assert any(t.endswith("formulom") for t in texts)


def test_tag_survives_wobble_rebuild():
    probe_strokes = [np.zeros((3, 2), np.float32)]
    with inkprobe.probing() as probe:
        tagged = inkprobe.tag_strokes(probe_strokes, "formula", "x+y")
        rebuilt = inkprobe.carry(np.stack([tagged[0][:, 0], tagged[0][:, 1] + 1], axis=1), tagged[0])
        shifted = tagged[0] + np.array([1.0, 2.0], np.float32)
    assert inkprobe.tag_of(rebuilt) == inkprobe.tag_of(shifted) == 1
    assert probe.items[1].source == "x+y"
    assert inkprobe.tag_strokes(probe_strokes, "word", "a") is probe_strokes  # no-op outside


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def test_formula_readability_known_answers(synthetic_bank):
    res, probe = _render_probed(DOC_MD, synthetic_bank)
    judged = [f for f in extract_formulas(res.pages, probe) if f.tokens >= 3]
    perfect = measure_formula_readability(res.pages, probe, _reader([f.latex for f in judged]))
    assert perfect.cer == 0.0 and perfect.exprate == 1.0 and perfect.judged == len(judged) >= 2
    wrong = measure_formula_readability(res.pages, probe, _reader(""))
    assert wrong.cer == pytest.approx(1.0) and wrong.exprate == 0.0
    # Formulas under min_tokens are not judged.
    res2, probe2 = _render_probed("Samo $x$ i $y$ ovdje.\n", synthetic_bank)
    short = measure_formula_readability(res2.pages, probe2, _reader("x"))
    assert short.judged == 0 and short.too_short == 2 and short.cer is None


ALIGN_TEX = (
    "\\documentclass{article}\n\\begin{document}\n"
    "\\begin{align}\na &= b + c \\\\\nd &= e + f + g\n\\end{align}\n"
    "\\[ x^2 + y^2 = z^2 \\]\n\\end{document}\n"
)


def test_align_row_is_one_formula_without_alignment_markers(synthetic_bank):
    res, probe = _render_probed(ALIGN_TEX, synthetic_bank, kind="latex")
    sources = [f.latex for f in extract_formulas(res.pages, probe)]
    assert "a = b + c" in sources and "d = e + f + g" in sources
    assert "x^2 + y^2 = z^2" in sources  # a single formula is unchanged
    assert not any("&" in t or t.startswith("{}") for t in sources)
    # Every row's strokes were tagged once, as a whole (no per-cell fragments).
    assert len(sources) == 3


def test_align_row_judged_with_all_cell_strokes_together(synthetic_bank):
    res, probe = _render_probed(ALIGN_TEX, synthetic_bank, kind="latex")
    items = {f.latex: f for f in extract_formulas(res.pages, probe)}
    row = items["d = e + f + g"]
    assert len(row.strokes) > 3
    judged = [f for f in extract_formulas(res.pages, probe) if f.tokens >= 3]
    perfect = measure_formula_readability(res.pages, probe, _reader([f.latex for f in judged]))
    assert perfect.cer == 0.0 and perfect.exprate == 1.0 and perfect.judged == 3
    wrong = measure_formula_readability(res.pages, probe, _reader(""))
    assert wrong.cer == pytest.approx(1.0) and wrong.judged == 3


def test_align_probe_keeps_pdf_byte_identical(synthetic_bank):
    doc = parse(ALIGN_TEX, "latex")
    plain = render_document(doc, seed=0, bank=synthetic_bank, warn=lambda m: None)
    probed, _ = _render_probed(ALIGN_TEX, synthetic_bank, kind="latex")
    assert probed.pdf == plain.pdf


def test_text_scores_count_diacritic_errors():
    sc = score_text("čaša i žaba", "casa i žaba")
    assert sc.diacritics == 3 and sc.diacritic_errors == 2 and sc.edits == 2
    assert score_text("Đak – ćuk", "Đak - ćuk").edits == 0  # dash normalization
    assert score_text("šuma", "").diacritic_errors == 1


def test_merge_diacritics_takes_marks_from_second_reader_only():
    assert merge_diacritics("Casa i zaba", "čaša i žaba") == "Čaša i žaba"
    # Different base letters stay from the line reader.
    assert merge_diacritics("kuca", "šuma") == "kuca"
    assert merge_diacritics("ćelija", "celija") == "celija"
    assert merge_diacritics("tekst", "") == "tekst"


def test_text_readability_with_merge_reader(synthetic_bank):
    res, probe = _render_probed(DOC_MD, synthetic_bank)
    runs = extract_text_runs(res.pages, probe)
    folded = [r.text.translate(str.maketrans("čćđšžČĆĐŠŽ", "ccdszCCDSZ")) for r in runs]
    line_only = measure_text_readability(res.pages, probe, _reader(folded, name="line"))
    assert line_only.cer > 0 and line_only.diacritic_errors == line_only.diacritics > 0
    merged = measure_text_readability(
        res.pages, probe,
        DiacriticMergeReader(_reader(folded, name="line"), _reader([r.text for r in runs], name="acc")),
    )
    assert merged.cer == 0.0 and merged.diacritic_errors == 0 and merged.reader == "line+acc"


# --------------------------------------------------------------------------
# Thresholds and runner integration
# --------------------------------------------------------------------------


def _targets(**extra) -> EvalTargets:
    base = load_targets(DEFAULT_TARGETS_PATH)
    return EvalTargets(**{**base.__dict__, **extra})


def test_readability_baseline_lookup():
    cfg = {"baselines": {"doc": {"0": 0.1, 1: 0.2}}}
    assert readability_baseline(cfg, "doc", 0) == 0.1
    assert readability_baseline(cfg, "doc", 1) == 0.2
    assert readability_baseline(cfg, "other", 0) is None
    assert readability_baseline({"baselines": {"glyphs": {"doc": {"0": 0.3}}}}, "doc", 0, config_key="glyphs") == 0.3


def test_group2_hard_threshold_from_baseline(tmp_path, synthetic_bank):
    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    fr = dict(load_targets(DEFAULT_TARGETS_PATH).formula_readability)
    fr["baselines"] = {"dokument": {"0": 0.5}}
    rep = evaluate_document(path, targets=_targets(formula_readability=fr), seeds=(0,), bank=synthetic_bank,
                            formula_reader=_reader(""))
    check = next(c for c in rep.seeds[0].checks if c.key == "formula_readability.cer")
    assert check.kind == "hard" and check.passed is False and check.value == pytest.approx(1.0)
    assert rep.hard_passed is False

    fr["baselines"] = {"dokument": {"0": 0.99}}
    rep_ok = evaluate_document(path, targets=_targets(formula_readability=fr), seeds=(0,), bank=synthetic_bank,
                               formula_reader=_reader(""))
    assert next(c for c in rep_ok.seeds[0].checks if c.key == "formula_readability.cer").passed is True

    # Other renderer configuration: baseline does not apply, no hard check.
    rep_other = evaluate_document(path, targets=_targets(formula_readability=fr), seeds=(0,), bank=synthetic_bank,
                                  formula_reader=_reader(""), engine="mathtext", style="generic",
                                  name="drugo-ime")
    c_other = next(c for c in rep_other.seeds[0].checks if c.key == "formula_readability.cer")
    assert c_other.kind == "info" and rep_other.hard_passed is True


def test_group3_is_informative_unless_targets_make_it_hard(tmp_path, synthetic_bank):
    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    targets = load_targets(DEFAULT_TARGETS_PATH)
    assert targets.text_readability["status"] == "info"
    rep = evaluate_document(path, targets=targets, seeds=(0,), bank=synthetic_bank, text_reader=_reader(""))
    c = next(c for c in rep.seeds[0].checks if c.key == "text_readability.cer")
    assert c.kind == "info" and rep.hard_passed is True

    tr = dict(targets.text_readability, status="hard", baselines={"glyphs": {"dokument": {"0": 0.5}}})
    rep_h = evaluate_document(path, targets=_targets(text_readability=tr), seeds=(0,), bank=synthetic_bank,
                              text_reader=_reader(""))
    c_h = next(c for c in rep_h.seeds[0].checks if c.key == "text_readability.cer")
    assert c_h.kind == "hard" and c_h.passed is False


def test_skipped_groups_report_reason_and_fail_require_all(tmp_path, synthetic_bank):
    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    targets = load_targets(DEFAULT_TARGETS_PATH)
    suite = evaluate_suite([path], targets=targets, seeds=(0,), bank=synthetic_bank,
                           formula_skip_reason="sudac formula (TexTeller) nije instaliran")
    assert suite.exit_code == 0
    ph = next(c for c in suite.documents[0].seeds[0].checks if c.group == 2)
    assert ph.kind == "unmeasured" and "nije instaliran" in ph.detail
    data = report_to_dict(suite)
    g2 = data["documents"][0]["seeds"][0]["groups"]["2_formula_readability"]
    assert g2["label"] == "nije mjereno" and "nije instaliran" in g2["note"]

    strict = evaluate_suite([path], targets=targets, seeds=(0,), bank=synthetic_bank, require_all=True,
                            formula_skip_reason="sudac formula (TexTeller) nije instaliran")
    assert strict.exit_code == 1 and strict.missing_groups
    assert "Nemjerene skupine" in render_markdown(strict)

    measured = evaluate_suite([path], targets=targets, seeds=(0,), bank=synthetic_bank, require_all=True,
                              formula_reader=_reader("x"))
    assert measured.exit_code == 0 and not measured.missing_groups


def test_crashing_judge_becomes_skipped(tmp_path, synthetic_bank):
    class Broken:
        name = "broken"

        def read_strokes(self, items):
            raise JudgeError("worker died")

    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    suite = evaluate_suite([path], targets=load_targets(DEFAULT_TARGETS_PATH), seeds=(0,), bank=synthetic_bank,
                           formula_reader=Broken(), require_all=True)
    fr = suite.documents[0].seeds[0].formula_readability
    assert fr.status == "skipped" and "worker died" in fr.note
    assert suite.exit_code == 1


def test_non_judge_error_becomes_skipped_and_fails_require_all(tmp_path, synthetic_bank):
    class Crashy:
        name = "crashy"

        def read_strokes(self, items):
            raise RuntimeError("reader returned 1 answers for 2 items")

    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    targets = load_targets(DEFAULT_TARGETS_PATH)
    suite = evaluate_suite([path], targets=targets, seeds=(0,), bank=synthetic_bank,
                           formula_reader=Crashy(), text_reader=Crashy())
    sr = suite.documents[0].seeds[0]
    for res in (sr.formula_readability, sr.text_readability):
        assert res.status == "skipped"
        assert "RuntimeError" in res.note and "reader returned 1 answers" in res.note
    assert suite.exit_code == 0
    strict = evaluate_suite([path], targets=targets, seeds=(0,), bank=synthetic_bank,
                            formula_reader=Crashy(), require_all=True)
    assert strict.exit_code == 1
    assert any("reader returned 1 answers" in m for m in strict.missing_groups)


def test_group6_timing_is_the_plain_render(tmp_path, synthetic_bank, monkeypatch):
    from deepcursive.doceval import runner

    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def perf_counter():
            return clock["t"]

    real = runner.render_document

    def slow_when_tagged(*a, **kw):
        clock["t"] += 100.0 if inkprobe.active() is not None else 1.0
        return real(*a, **kw)

    monkeypatch.setattr(runner, "time", FakeTime)
    monkeypatch.setattr(runner, "render_document", slow_when_tagged)
    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    targets = load_targets(DEFAULT_TARGETS_PATH)
    probed = evaluate_document(path, targets=targets, seeds=(0,), bank=synthetic_bank,
                               formula_reader=_reader("x"))
    plain = evaluate_document(path, targets=targets, seeds=(0,), bank=synthetic_bank)
    assert probed.seeds[0].repro_speed.render_seconds == 1.0
    assert plain.seeds[0].repro_speed.render_seconds == 1.0


def test_reference_source_resolves_through_local_mapping(tmp_path):
    targets = load_targets(DEFAULT_TARGETS_PATH)
    name = targets.appearance_reference["source"]
    assert name == "reference-notes"
    assert resolve_reference_source(targets, data_root=tmp_path) is None  # no mapping
    (tmp_path / "eval-docs.yaml").write_text(
        f"documents:\n  - path: raw/x.pdf\n    name: {name}\n", encoding="utf-8")
    assert resolve_reference_source(targets, data_root=tmp_path) is None  # file missing
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "x.pdf").write_bytes(b"%PDF")
    assert resolve_reference_source(targets, data_root=tmp_path) == tmp_path / "raw" / "x.pdf"


def test_group5_reference_from_targets_is_used_by_default(tmp_path, synthetic_bank):
    targets = load_targets(DEFAULT_TARGETS_PATH)
    ref = targets.appearance_reference
    assert ref is not None and len(ref["pages"]) == 6
    assert all(isinstance(p, int) for p in ref["pages"])
    path = tmp_path / "dokument.md"
    path.write_text(DOC_MD, encoding="utf-8")
    rep = evaluate_document(path, targets=targets, seeds=(0,), bank=synthetic_bank)
    sr = rep.seeds[0]
    assert set(sr.reference_distances) == set(ref["metrics"])
    assert all(c.kind == "soft" for c in sr.checks if c.group == 5)


def test_targets_hold_numbers_only():
    """eval/targets.yaml must not carry text from personal documents: only numbers and config words."""
    targets = load_targets(DEFAULT_TARGETS_PATH)

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield str(k)
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
        elif isinstance(x, str):
            yield x

    for section in (targets.formula_readability, targets.text_readability, targets.appearance_reference):
        for s in walk(section):
            assert len(s) <= 40 and "\\" not in s and "$" not in s, s


# --------------------------------------------------------------------------
# Invariance: name and paragraph order (decision: code must not recognise documents)
# --------------------------------------------------------------------------


def test_invariance_to_name_and_paragraph_order_for_groups_2_and_3(tmp_path, synthetic_bank):
    orig_path = REPO_ROOT / "examples" / "primjer.md"
    orig_text = orig_path.read_text(encoding="utf-8")
    renamed = tmp_path / "nepoznati_dokument_5531.md"
    renamed.write_text(orig_text, encoding="utf-8")
    parts = orig_text.split("\n## ")
    assert len(parts) >= 4
    reordered = tmp_path / "permutirani_dokument_5531.md"
    reordered.write_text(parts[0] + "\n## " + "\n## ".join([parts[3], parts[1], parts[2], *parts[4:]]),
                         encoding="utf-8")
    targets = load_targets(DEFAULT_TARGETS_PATH)

    def ink_dependent(img):  # reads the image: identical ink -> identical answer
        return "x" * (1 + img.size[0] % 5)

    def run(path, judge_answer, text_answer):
        return evaluate_document(path, targets=targets, seeds=(0, 1), bank=synthetic_bank,
                                 formula_reader=_reader(judge_answer), text_reader=_reader(text_answer))

    a = run(orig_path, ink_dependent, ink_dependent)
    b = run(renamed, ink_dependent, ink_dependent)
    for sa, sb in zip(a.seeds, b.seeds):
        assert sa.formula_readability.cer == sb.formula_readability.cer
        assert sa.formula_readability.exprate == sb.formula_readability.exprate
        assert sa.text_readability.cer == sb.text_readability.cer
        assert sa.text_readability.diacritic_errors == sb.text_readability.diacritic_errors
        # Scores of every check are equal; pass/fail may differ only where a per-document
        # baseline (keyed by document name in eval/targets.yaml) turns a check hard.
        def scores(sr):
            return [(c.key, c.value) for c in sr.checks if c.key != "speed.seconds_per_page"]  # wall clock

        assert scores(sa) == scores(sb)

    # Reordered paragraphs change the ink (the hand draws in another order), so
    # readers that ignore the image make the comparison meaningful: scores may
    # depend only on the multiset of formulas and on the text, never on order.
    c = run(orig_path, "x + 1", "")
    d = run(reordered, "x + 1", "")
    for sc, sd in zip(c.seeds, d.seeds):
        fc, fd = sc.formula_readability, sd.formula_readability
        assert sorted(s.latex for s in fc.samples) == sorted(s.latex for s in fd.samples)
        assert fc.cer == pytest.approx(fd.cer) and fc.exprate == fd.exprate
        tc, td = sc.text_readability, sd.text_readability
        assert tc.cer == pytest.approx(td.cer) == 1.0
        assert tc.diacritics == td.diacritics and tc.diacritic_errors == td.diacritic_errors


# --------------------------------------------------------------------------
# CLI and calibration script
# --------------------------------------------------------------------------


def test_eval_cli_with_fake_judge_reports_group2(tmp_path, fake_default_bank):
    eval_mod = _load_script("eval")
    doc = tmp_path / "biljeska.md"
    doc.write_text(DOC_MD, encoding="utf-8")
    out = tmp_path / "out"
    code = eval_mod.main([str(doc), "--out", str(out), "--seeds", "0", "--formula-judge", "fake",
                          "--require-all"])
    assert code == 0
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    g2 = data["documents"][0]["seeds"][0]["groups"]["2_formula_readability"]
    assert g2["status"] == "measured" and g2["judged"] >= 2 and g2["judge"] == "fake"
    assert data["documents"][0]["seeds"][0]["groups"]["3_text_readability"]["label"] == "nije mjereno"
    assert "(appearance_reference)" in data["reference_stats_path"]


def test_eval_cli_require_all_fails_without_formula_judge(tmp_path, fake_default_bank, capsys):
    eval_mod = _load_script("eval")
    doc = tmp_path / "biljeska.md"
    doc.write_text(DOC_MD, encoding="utf-8")
    code = eval_mod.main([str(doc), "--out", str(tmp_path / "o"), "--seeds", "0", "--formula-judge", "none",
                          "--require-all"])
    assert code == 1
    assert "nemjereno uz --require-all" in capsys.readouterr().err


def test_calibration_helpers_on_synthetic_lines(tmp_path, monkeypatch):
    cal = _load_script("calibrate_text_readers")
    assert cal.is_prose("Ovo je redak teksta")
    assert not cal.is_prose("H(X) = -\\sum p")
    assert not cal.is_prose("1 2 3")
    root = tmp_path / "data"
    stroke = [[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]]
    lines = [{"id": "p01-001", "page": 1, "n": 1, "bbox": [0, 0, 10, 3], "strokes": [stroke]},
             {"id": "p01-002", "page": 1, "n": 2, "bbox": [0, 0, 10, 3], "strokes": [stroke]}]
    tr = {"lines": {"p01-001": "neki redak $x$ teksta", "p01-002": "y = x^2"}, "skip": []}
    for folder in (root / "tinf", root / "biljeske" / "a", root / "biljeske" / "a-kopija"):
        folder.mkdir(parents=True)
        (folder / "retci.json").write_text(json.dumps(lines), encoding="utf-8")
        (folder / "transkripcija.json").write_text(json.dumps(tr), encoding="utf-8")
    docs = cal.discover_docs(root)
    assert list(docs) == ["tinf"]  # identical copies are read once
    prose = cal.load_prose_lines(root / "tinf")
    assert [p["text"] for p in prose] == ["neki redak x teksta"]

    class FakeLineReader:
        name = "vision-cs"

        def read_strokes(self, items):
            return ["neki redak x teksta"] * len(items)

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(root))
    monkeypatch.setattr(cal, "build_text_reader", lambda name: (FakeLineReader(), ""))
    out = tmp_path / "cal"
    assert cal.main(["--per-doc", "0", "--readers", "vision", "--out", str(out)]) == 0
    res = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert res["readers"]["vision-cs"]["overall"]["cer"] == 0.0
    assert res["readers"]["vision-cs"]["overall"]["usable"] is True
