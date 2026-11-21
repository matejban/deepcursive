"""Tests for deepcursive.textmodel (pure NumPy + FakeTextBackend; no weights or GPU needed)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_remarkable import make_pdf

from deepcursive import cli
from deepcursive.textmodel import (
    FakeTextBackend,
    TextLine,
    TextStyle,
    TextStyleError,
    add_style_from_file,
    apply_diacritic_overlay,
    ascii_fold_text,
    deltas_to_strokes,
    edit_distance_rate,
    extract_diacritic_marks,
    fold_croatian,
    is_clean_prose,
    list_text_styles,
    load_dataset,
    load_lines_from_file,
    load_text_style,
    reorder_delayed_diacritics,
    save_text_style,
    select_reference_lines,
    strokes_to_deltas,
    write_line,
)


@pytest.fixture
def data_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


def _sample_strokes(offset_x: float = 0.0, offset_y: float = 0.0, height: float = 20.0) -> list[np.ndarray]:
    """Generate two simple cursive-like strokes in arbitrary page units."""
    t = np.linspace(0.0, 2.0 * np.pi, 24, dtype=np.float32)
    s1 = np.stack([offset_x + t * 5.0, offset_y + 0.5 * height * (1.0 + np.sin(t))], axis=1)
    s2 = np.stack([offset_x + 35.0 + t * 4.0, offset_y + 0.5 * height * (1.0 - np.cos(t))], axis=1)
    return [s1.astype(np.float32), s2.astype(np.float32)]


def test_strokes_deltas_roundtrip():
    raw = _sample_strokes(offset_x=100.0, offset_y=50.0, height=30.0)
    deltas = strokes_to_deltas(raw, step=0.05, height_norm=True)
    assert deltas.ndim == 2 and deltas.shape[1] == 3
    assert deltas.dtype == np.float32
    assert np.allclose(deltas[0, :2], 0.0)
    assert int((deltas[:, 2] > 0.5).sum()) == 2
    assert deltas[-1, 2] == 1.0

    recovered = deltas_to_strokes(deltas)
    assert len(recovered) == 2
    pts = np.concatenate(recovered, axis=0)
    # Unit height preserved after round-trip.
    assert np.isclose(pts[:, 1].max() - pts[:, 1].min(), 1.0, atol=0.03)


def test_strokes_to_deltas_edge_cases():
    with pytest.raises(ValueError, match="no strokes"):
        strokes_to_deltas([])
    flat = [np.array([[0.0, 5.0], [10.0, 5.0]], dtype=np.float32)]
    with pytest.raises(ValueError, match="degenerate"):
        strokes_to_deltas(flat, height_norm=True)
    # Single-point stroke + multi-point stroke works.
    dot = np.array([[5.0, 1.0]], dtype=np.float32)
    stem = np.array([[5.0, 3.0], [5.0, 13.0]], dtype=np.float32)
    d = strokes_to_deltas([dot, stem], step=0.2)
    assert int((d[:, 2] > 0.5).sum()) == 2
    assert deltas_to_strokes(np.zeros((0, 3), dtype=np.float32)) == []


def test_reorder_delayed_diacritics():
    # Two long strokes (x in [0, 30] and [35, 70]), then a delayed caron over x=12.
    w1 = np.array([[0.0, 10.0], [15.0, 30.0], [30.0, 10.0]], dtype=np.float32)
    w2 = np.array([[35.0, 10.0], [50.0, 30.0], [70.0, 10.0]], dtype=np.float32)
    caron = np.array([[10.0, 5.0], [12.0, 8.0], [14.0, 5.0]], dtype=np.float32)
    reordered = reorder_delayed_diacritics([w1, w2, caron])
    assert len(reordered) == 3
    # Delayed caron should now sit right after w1 (before w2).
    assert np.allclose(reordered[0], w1)
    assert np.allclose(reordered[1], caron)
    assert np.allclose(reordered[2], w2)


def test_fold_croatian_and_diacritic_overlay():
    text = "Šećer, đak, žaba, čvor, ćup"
    folded, specs = fold_croatian(text)
    assert folded == "Secer, dak, zaba, cvor, cup"
    assert ascii_fold_text(text) == folded
    assert [(s.original_char, s.base_char, s.kind, s.is_upper) for s in specs] == [
        ("Š", "S", "caron", True),
        ("ć", "c", "acute", False),
        ("đ", "d", "bar", False),
        ("ž", "z", "caron", False),
        ("č", "c", "caron", False),
        ("ć", "c", "acute", False),
    ]

    # When a fine-tuned model already knows Croatian chars, fold_croatian leaves them untouched.
    folded_native, specs_native = fold_croatian(text, known_chars=set(text))
    assert folded_native == text
    assert specs_native == []

    # Overlay adds exactly one stroke per diacritic mark above/across the target character.
    backend = FakeTextBackend()
    ref_line = TextLine(strokes=_sample_strokes(), text="Primjer teksta za stil")
    res = write_line(text, ref_line, backend=backend, attempts=2, seed=7, diacritics="overlay", return_result=True)
    assert res.diacritics_applied == 6
    base_strokes = deltas_to_strokes(res.deltas)
    assert len(res.strokes) == len(base_strokes) + 6

    # Compare with ascii mode (no overlay strokes) and drop mode (drops unknown Croatian chars).
    res_ascii = write_line(text, ref_line, backend=backend, diacritics="ascii", return_result=True)
    assert res_ascii.diacritics_applied == 0
    assert res_ascii.rendered_text == "Secer, dak, zaba, cvor, cup"

    res_drop = write_line(text, ref_line, backend=backend, diacritics="drop", return_result=True)
    assert res_drop.rendered_text == "eer, ak, aba, vor, up"


def test_extract_diacritic_marks_and_overlay_with_writer_marks():
    # Build a synthetic line with text "čćđ" and three base strokes + floating caron, acute, bar.
    s_c1 = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 10.0]], dtype=np.float32)
    caron = np.array([[3.0, 2.0], [5.0, 5.0], [7.0, 2.0]], dtype=np.float32)
    s_c2 = np.array([[15.0, 10.0], [20.0, 20.0], [25.0, 10.0]], dtype=np.float32)
    acute = np.array([[22.0, 2.0], [18.0, 6.0]], dtype=np.float32)
    s_d = np.array([[30.0, 2.0], [30.0, 20.0], [38.0, 16.0]], dtype=np.float32)
    bar = np.array([[27.0, 6.0], [35.0, 5.5]], dtype=np.float32)
    ln = TextLine(strokes=[s_c1, caron, s_c2, acute, s_d, bar], text="čćđ", id="syn-1")
    marks = extract_diacritic_marks([ln])
    assert len(marks["caron"]) >= 1
    assert len(marks["acute"]) >= 1
    assert len(marks["bar"]) >= 1

    # Ensure overlay uses writer marks without error.
    backend = FakeTextBackend()
    style = TextStyle(name="syn", ref_lines=[ln], diacritic_marks=marks)
    strokes = write_line("čćđ", style, backend=backend, seed=1)
    assert isinstance(strokes, list) and len(strokes) >= 6


def test_multidoc_dataset_loading_and_reference_selection(tmp_path):
    # Create two separate documents (JSON list + JSONL) and two transcription files.
    doc1 = tmp_path / "doc1.json"
    doc2 = tmp_path / "doc2.jsonl"
    tr1 = tmp_path / "tr1.json"
    tr2 = tmp_path / "tr2.jsonl"

    doc1.write_text(
        json.dumps(
            [
                {"id": "d1-1", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "d1-2", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=40.0)]},
            ]
        ),
        encoding="utf-8",
    )
    doc2.write_text(
        json.dumps(
            {
                "id": "d2-1",
                "page": 2,
                "text": "Kratki čvorovi čuvaju važnu poruku u bilješkama",
                "strokes": [s.tolist() for s in _sample_strokes(offset_y=80.0)],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tr1.write_text(
        json.dumps(
            {
                "lines": {
                    "d1-1": "Model komunikacijskog sustava u praksi",
                    "d1-2": "$H(X) = -\\sum p \\log p$",
                }
            }
        ),
        encoding="utf-8",
    )
    tr2.write_text("", encoding="utf-8")

    all_lines = load_dataset([doc1, doc2], transcriptions=[tr1, tr2])
    assert len(all_lines) == 3
    prose = load_dataset([doc1, doc2], transcriptions=[tr1, tr2], prose_only=True)
    assert [ln.id for ln in prose] == ["d1-1", "d2-1"]
    assert not is_clean_prose("$H(X) = 1$")
    assert is_clean_prose("Model komunikacijskog sustava")

    refs = select_reference_lines(all_lines, max_refs=2)
    assert len(refs) == 2
    assert {r.id for r in refs} == {"d1-1", "d2-1"}

    # Loading a directory reads all supported files.
    sub = tmp_path / "corpus"
    sub.mkdir()
    (sub / "a.jsonl").write_text(doc2.read_text(encoding="utf-8"), encoding="utf-8")
    (sub / "b.json").write_text(doc1.read_text(encoding="utf-8"), encoding="utf-8")
    dir_lines = load_lines_from_file(sub)
    assert len(dir_lines) == 3


def test_style_store_and_cli_style_add(data_tmp, tmp_path, capsys):
    # 1. Test adding style from a reMarkable-like vector PDF via CLI `deepcursive style add`.
    pen = (
        b"1.27 w "
        b"10 80 m 40 70 l 70 85 l 120 72 l S "
        b"130 80 m 170 70 l 210 85 l S "
        b"10 30 m 50 20 l 90 35 l 140 22 l S"
    )
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(pen, False)]}]))

    assert cli.main(["style", "add", str(pdf), "--name", "ana"]) == 0
    err = capsys.readouterr().err
    assert "wrote text style 'ana'" in err

    # Re-adding without --force fails cleanly.
    assert cli.main(["style", "add", str(pdf), "--name", "ana"]) == 1
    assert "--force" in capsys.readouterr().err

    # Re-adding with --force succeeds.
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--force"]) == 0
    capsys.readouterr()

    # Style directory contains expected files under $DEEPCURSIVE_DATA/styles/ana/.
    sdir = data_tmp / "styles" / "ana"
    assert (sdir / "text_style.json").is_file()
    assert (sdir / "ref_lines.jsonl").is_file()
    assert (sdir / "ref_primary.npy").is_file()

    # `deepcursive styles` lists the new text style.
    assert cli.main(["styles"]) == 0
    out = capsys.readouterr().out
    assert "ana" in out and "text" in out

    # `write_line` works with installed style name using FakeTextBackend.
    loaded = load_text_style("ana")
    assert loaded.name == "ana"
    assert len(list_text_styles()) == 1
    strokes = write_line("Šećer i čvor", "ana", backend=FakeTextBackend(), seed=0)
    assert len(strokes) > 5

    # Missing file returns exit code 2; invalid name returns 1.
    assert cli.main(["style", "add", str(tmp_path / "nope.pdf"), "--name", "bob"]) == 2
    assert cli.main(["style", "add", str(pdf), "--name", "generic"]) == 1


def test_edit_distance_rate_and_save_validation(data_tmp):
    assert edit_distance_rate("abc", "abc") == 0.0
    assert edit_distance_rate("abcd", "abxd") == pytest.approx(0.25)
    assert edit_distance_rate("", "") == 0.0
    with pytest.raises(TextStyleError):
        save_text_style("generic", [TextLine(strokes=_sample_strokes())])
    with pytest.raises(TextStyleError):
        load_text_style("does-not-exist")


def test_training_helpers_x0_and_ctc_forced_align():
    from deepcursive.textmodel.training import (
        ADVANCE,
        SCALE_X,
        SCALE_Y,
        ctc_forced_align,
        deltas_to_x0,
        proportional_durations,
    )

    # 1. Exact inverse of Scrawler's coordinate mapping.
    raw = _sample_strokes(height=25.0)
    deltas = strokes_to_deltas(raw, step=0.1)
    x0, pen_bin = deltas_to_x0(deltas)
    assert x0.shape == deltas.shape
    assert pen_bin.shape == (len(deltas),)
    idx = np.arange(len(deltas), dtype=np.float32)
    pts_rec = np.stack([x0[:, 0] * SCALE_X + ADVANCE * idx, x0[:, 1] * SCALE_Y], axis=1)
    pts_orig = np.cumsum(deltas[:, :2], axis=0)
    assert np.allclose(pts_rec, pts_orig, atol=1e-5)
    assert np.allclose((x0[:, 2] > 0).astype(np.float32), pen_bin)

    # 2. CTC Viterbi forced alignment recovers exact durations on clean emissions.
    T, V = 30, 6
    lp = np.full((T, V), -10.0, dtype=np.float64)
    # Token 1 for frames 0..7 (8), blank 8..9, token 2 for 10..19 (10), token 3 for 20..29 (10)
    lp[0:8, 1] = -0.05
    lp[8:10, 0] = -0.05
    lp[10:20, 2] = -0.05
    lp[20:30, 3] = -0.05
    durs = ctc_forced_align(lp, [1, 2, 3], blank_id=0)
    assert sum(durs) == T
    assert len(durs) == 3
    assert all(d >= 1 for d in durs)
    assert durs[0] >= 8 and durs[1] >= 8 and durs[2] >= 8

    # 3. Degenerate short sequence falls back cleanly to proportional_durations.
    durs_short = ctc_forced_align(lp[:2], [1, 2, 3, 4], blank_id=0)
    assert durs_short == [1, 1, 1, 1]
    assert sum(proportional_durations(25, 4)) == 25


def test_finetune_script_parser_multidoc(tmp_path):
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_text.py"
    spec = importlib.util.spec_from_file_location("finetune_text", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.build_parser().parse_args(
        [
            "--name", "matej",
            "--lines", str(tmp_path / "doc1.pdf"), str(tmp_path / "doc2.json"),
            "--transcriptions", str(tmp_path / "t1.json"), str(tmp_path / "t2.jsonl"),
            "--replay-lines", str(tmp_path / "replay.jsonl"),
            "--replay-ratio", "0.5",
            "--train-mode", "adapter",
            "--steps", "100",
            "--resume",
            "--device", "cpu",
        ]
    )
    assert args.name == "matej"
    assert len(args.lines) == 2
    assert len(args.transcriptions) == 2
    assert args.replay_ratio == pytest.approx(0.5)
    assert args.train_mode == "adapter"
    assert args.resume is True


