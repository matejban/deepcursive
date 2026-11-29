"""Tests for deepcursive.textmodel (pure NumPy + FakeTextBackend; no weights or GPU needed)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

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
    assert [ln.id for ln in prose] == ["doc1:d1-1", "doc2:d2-1"]
    assert not is_clean_prose("$H(X) = 1$")
    assert is_clean_prose("Model komunikacijskog sustava")

    refs = select_reference_lines(all_lines, max_refs=2)
    assert len(refs) == 2
    assert {r.id for r in refs} == {"doc1:d1-1", "doc2:d2-1"}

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
    assert "style 'ana'" in err and "text style 'ana'" in err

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


def test_ctc_forced_align_gives_blank_run_to_the_following_character():
    """Scrawler's recogniser emits a one-frame spike at the END of each character
    (measured on lines Scrawler generated with known durations: median 90% into
    the character), with blanks over the character body. The blank run before a
    spike is that character's ink. Assigning it to the previous character shifts
    every boundary by about one character and makes fine-tuning destroy legibility.
    """
    from deepcursive.textmodel.training import ctc_forced_align

    true = [8, 10, 12, 6]
    T = sum(true)
    lp = np.full((T, 6), -12.0)
    lp[:, 0] = -0.01  # blank everywhere ...
    for k, end in enumerate(np.cumsum(true)):
        lp[end - 1, 0] = -12.0
        lp[end - 1, k + 1] = -0.01  # ... except a spike on the last point of each character
    assert ctc_forced_align(lp, [1, 2, 3, 4], blank_id=0) == true

    # Trailing blanks after the last spike stay with the last character.
    lp_tail = np.concatenate([lp, np.tile(lp[:1], (5, 1))])
    assert ctc_forced_align(lp_tail, [1, 2, 3, 4], blank_id=0) == [8, 10, 12, 11]


def test_prepare_samples_folds_unknown_croatian_letters_instead_of_dropping(tmp_path, monkeypatch):
    import sys

    from deepcursive.textmodel.training import prepare_samples

    s_dir = _write_fake_scrawler_pkg(tmp_path / "fake_scrawler")
    monkeypatch.syspath_prepend(str(s_dir))
    for name in [k for k in sys.modules if k == "scrawler" or k.startswith("scrawler.")]:
        monkeypatch.delitem(sys.modules, name)
    from scrawler.site_model import SiteModel

    model = SiteModel()
    line = TextLine(strokes=_sample_strokes(), text="čaša žuta", id="l1")
    (sample,) = prepare_samples([line], model, reorder_diacritics=False)
    assert sample.text == "casa zuta"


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
            "--name", "writer-a",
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
    assert args.name == "writer-a"
    assert len(args.lines) == 2
    assert len(args.transcriptions) == 2
    assert args.replay_ratio == pytest.approx(0.5)
    assert args.train_mode == "adapter"
    assert args.resume is True


def test_multidoc_pdf_transcriptions_do_not_bleed_by_suffix(tmp_path):
    pen = (
        b"1.27 w "
        b"10 80 m 40 70 l 70 85 l 120 72 l S "
        b"130 80 m 170 70 l 210 85 l S"
    )
    doc1 = tmp_path / "doc1.pdf"
    doc2 = tmp_path / "doc2.pdf"
    doc1.write_bytes(make_pdf([{"contents": [(pen, False)]}]))
    doc2.write_bytes(make_pdf([{"contents": [(pen, False)]}]))

    tr1 = tmp_path / "tr1.json"
    tr2 = tmp_path / "tr2.json"
    tr1.write_text(json.dumps({"lines": {"p01-001": "Prvi dokument ima svoj tekst"}}), encoding="utf-8")
    tr2.write_text(json.dumps({"lines": {"p01-001": "Drugi dokument ima sasvim drugi tekst"}}), encoding="utf-8")

    # 1. Paired transcription files: each PDF gets its own p01-001 transcription.
    lines = load_dataset([doc1, doc2], transcriptions=[tr1, tr2])
    by_id = {ln.id: ln.text for ln in lines}
    assert by_id["doc1:p01-001"] == "Prvi dokument ima svoj tekst"
    assert by_id["doc2:p01-001"] == "Drugi dokument ima sasvim drugi tekst"

    # 2. Single unprefixed transcription file with multiple PDFs must not assign
    #    the same unprefixed p01-001 text to all documents by suffix.
    lines_single_tr = load_dataset([doc1, doc2], transcriptions=tr1)
    texts = [ln.text for ln in lines_single_tr]
    assert not (texts[0] == "Prvi dokument ima svoj tekst" and texts[1] == "Prvi dokument ima svoj tekst")


def test_holdout_ids_matches_pdf_prefixed_line_ids(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    pen = (
        b"1.27 w "
        b"10 80 m 40 70 l 70 85 l 120 72 l S "
        b"10 30 m 50 20 l 90 35 l 140 22 l S"
    )
    pdf = tmp_path / "predavanja.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(pen, False)]}]))
    tr = tmp_path / "tr.json"
    tr.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Prvi redak za trening modela rukopisa",
                    "p01-002": "Drugi redak koji mora biti u holdout skupu",
                }
            }
        ),
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_text.py"
    spec = importlib.util.spec_from_file_location("finetune_text", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    captured: list[TextLine] = []

    def fake_finetune(target_lines, cfg, **kwargs):
        captured.extend(target_lines)
        return {"ok": True}

    monkeypatch.setattr(mod, "finetune_scrawler", fake_finetune)
    rc = mod.main(
        [
            "--name", "test-writer",
            "--lines", str(pdf),
            "--transcriptions", str(tr),
            "--holdout-ids", "p01-002",
            "--steps", "1",
        ]
    )
    assert rc == 0
    assert [ln.id for ln in captured] == ["predavanja:p01-001"]


def test_load_lines_from_directory_with_transcription_json(tmp_path):
    corpus = tmp_path / "syn_dir"
    corpus.mkdir()
    (corpus / "l.json").write_text(
        json.dumps([{"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]}]),
        encoding="utf-8",
    )
    (corpus / "tr.json").write_text(
        json.dumps({"lines": {"p01-001": "Transkripcija u istoj mapi kao i retci"}}),
        encoding="utf-8",
    )
    lines = load_lines_from_file(corpus)
    assert len(lines) == 1
    assert lines[0].id == "p01-001"


def _write_fake_scrawler_pkg(root):
    pkg = root / "scrawler"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "style_encoder.py").write_text(
        "import torch\n"
        "def style_vector(style_net, deltas):\n"
        "    return torch.zeros(1, 16, dtype=torch.float32)\n",
        encoding="utf-8",
    )
    (pkg / "text_model.py").write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "ALPHA_BAR = torch.linspace(0.99, 0.01, 100, dtype=torch.float32)\n"
        "def _plan(char_ids, durations):\n"
        "    ch, pr, nx, ph, prog, dur = [], [], [], [], [], []\n"
        "    for i, (c, d) in enumerate(zip(char_ids, durations)):\n"
        "        p_c = char_ids[i - 1] if i > 0 else 0\n"
        "        n_c = char_ids[i + 1] if i + 1 < len(char_ids) else 0\n"
        "        for k in range(d):\n"
        "            ch.append(c); pr.append(p_c); nx.append(n_c); ph.append(0)\n"
        "            prog.append(k / max(1, d)); dur.append(float(d))\n"
        "    return ch, pr, nx, ph, prog, dur\n"
        "class Planner(nn.Module):\n"
        "    def __init__(self, vocab_size=64):\n"
        "        super().__init__()\n"
        "        self.emb = nn.Embedding(vocab_size, 8)\n"
        "        self.head = nn.Linear(8, 1)\n"
        "    def forward(self, tok, tmask, sv):\n"
        "        return self.head(self.emb(tok)).squeeze(-1)\n",
        encoding="utf-8",
    )
    (pkg / "site_model.py").write_text(
        "import numpy as np\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from .text_model import Planner\n"
        "class _Enc(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(3, 8)\n"
        "    def forward(self, x):\n"
        "        return self.lin(x), None\n"
        "class SiteDenoiser(nn.Module):\n"
        "    def __init__(self, vocab_size=64):\n"
        "        super().__init__()\n"
        "        self.ec = nn.Embedding(vocab_size + 1, 8)\n"
        "        self.ep = nn.Embedding(vocab_size + 1, 8)\n"
        "        self.en = nn.Embedding(vocab_size + 1, 8)\n"
        "        self.semb_proj = nn.Linear(16, 8)\n"
        "        self.src_emb = nn.Parameter(torch.zeros(2, 8))\n"
        "        self.enc = _Enc()\n"
        "        self.head = nn.Linear(8, 3)\n"
        "    def forward(self, z, t_idx, cond, style_vec, self_cond, keys):\n"
        "        h = self.ec(cond['char']) + style_vec[:, None, :]\n"
        "        out = self.head(h)\n"
        "        return out[..., :2], out[..., 2]\n"
        "class _Rec(nn.Module):\n"
        "    def __init__(self, vocab_size=64):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(4, vocab_size)\n"
        "    def forward(self, x):\n"
        "        return self.lin(x)\n"
        "class SiteModel:\n"
        "    def __init__(self, kind='bilingual'):\n"
        "        chars = [''] + list(' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,-')\n"
        "        self.itos = chars\n"
        "        self.stoi = {c: i for i, c in enumerate(chars)}\n"
        "        self.null_token = len(chars)\n"
        "        self.net = SiteDenoiser(len(chars))\n"
        "        self.planner = Planner(len(chars))\n"
        "        self.style_net = nn.Linear(3, 16)\n"
        "        self.recognisers = {'any': _Rec(len(chars))}\n"
        "    def clean(self, text):\n"
        "        return ''.join(c for c in text if c in self.stoi)\n"
        "    def read(self, deltas):\n"
        "        return 'test'\n"
        "    def reference(self, deltas, text):\n"
        "        return {'deltas': deltas, 'text': text}\n"
        "    def write(self, text, ref, attempts=1, seed=0):\n"
        "        return {'lines': [ref['deltas']], 'cer': [0.0], 'cos': [0.9], 'pick': 0, 'text': text, 'durations': [5]*max(1, len(text))}\n",
        encoding="utf-8",
    )
    return root


def test_finetune_resume_planner_rng_missing_state_and_loss_log(data_tmp, tmp_path):
    import torch
    from deepcursive.textmodel.training import FinetuneConfig, finetune_scrawler

    s_dir = _write_fake_scrawler_pkg(tmp_path / "fake_scrawler")
    lines = [
        TextLine(strokes=_sample_strokes(), text="Primjer kratkog teksta s č i ć", id="l1", writer_id="w1"),
        TextLine(strokes=_sample_strokes(offset_y=30.0), text="Drugi redak za provjeru treninga", id="l2", writer_id="w1"),
    ]
    out_dir = tmp_path / "style_out"
    cfg = FinetuneConfig(
        style_name="w1",
        steps=2,
        batch_size=1,
        grad_accum=1,
        planner_steps=2,
        sample_every=0,
        save_every=1,
        seed=42,
        device="cpu",
    )

    # 1. Resuming when train_state.pt does not exist must fail loudly, not start from 0.
    with pytest.raises(FileNotFoundError, match="train_state.pt"):
        finetune_scrawler(lines, cfg, scrawler_dir=s_dir, resume=True, output_dir=out_dir)

    # 2. Initial training run (steps=2, planner_steps=2).
    finetune_scrawler(lines, cfg, scrawler_dir=s_dir, resume=False, output_dir=out_dir)
    saved1 = torch.load(str(out_dir / "train_state.pt"), map_location="cpu", weights_only=False)
    assert "planner" in saved1
    assert "torch_rng_state" in saved1

    loss_rows_1 = [json.loads(r) for r in (out_dir / "loss.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    assert [r["step"] for r in loss_rows_1] == [1, 2]

    # 3. Re-running fresh (resume=False) must truncate loss.jsonl, not duplicate steps 1..2.
    finetune_scrawler(lines, cfg, scrawler_dir=s_dir, resume=False, output_dir=out_dir)
    loss_rows_2 = [json.loads(r) for r in (out_dir / "loss.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    assert [r["step"] for r in loss_rows_2] == [1, 2]

    # 4. Resume to steps=3 with planner_steps=2 must preserve the trained planner weights
    #    from step 2 (not reset planner to stock weights) and append only step 3 to loss.jsonl.
    saved2 = torch.load(str(out_dir / "train_state.pt"), map_location="cpu", weights_only=False)
    planner_head_before = saved2["planner"]["head.weight"].clone()
    cfg_resume = FinetuneConfig(
        style_name="w1",
        steps=3,
        batch_size=1,
        grad_accum=1,
        planner_steps=2,
        sample_every=0,
        save_every=1,
        seed=42,
        device="cpu",
    )
    finetune_scrawler(lines, cfg_resume, scrawler_dir=s_dir, resume=True, output_dir=out_dir)
    saved3 = torch.load(str(out_dir / "train_state.pt"), map_location="cpu", weights_only=False)
    assert torch.allclose(saved3["planner"]["head.weight"], planner_head_before)
    loss_rows_3 = [json.loads(r) for r in (out_dir / "loss.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    assert [r["step"] for r in loss_rows_3] == [1, 2, 3]


def test_diacritic_mining_with_durations_and_t_bar_rejection_and_overlay_nonuniform():
    # 1. Synthetic line for "tč": 't' has a flat horizontal crossbar near the linear midpoint,
    #    while 'č' sits further right with a real V-shaped caron.
    s_t_stem = np.array([[0.0, 2.0], [0.0, 22.0]], dtype=np.float32)
    t_bar = np.array([[6.0, 5.0], [14.0, 5.1]], dtype=np.float32)  # flat horizontal t-bar (h=0.1, w=8.0)
    s_c_body = np.array([[18.0, 10.0], [22.0, 22.0], [26.0, 10.0]], dtype=np.float32)
    caron = np.array([[20.0, 2.0], [22.0, 5.5], [24.0, 2.0]], dtype=np.float32)  # true V-shaped caron (h=3.5, w=4.0)
    ln = TextLine(strokes=[s_t_stem, t_bar, s_c_body, caron], text="tč", id="syn-tc")

    # Even without durations, flat t_bar must be rejected when mining 'caron'.
    marks = extract_diacritic_marks([ln])
    assert len(marks["caron"]) == 1
    mined_caron = marks["caron"][0]
    w_m = float(mined_caron[:, 0].max() - mined_caron[:, 0].min())
    h_m = float(mined_caron[:, 1].max() - mined_caron[:, 1].min())
    assert h_m > 0.05 and w_m < 3.0 * h_m

    # With explicit per-character durations matching the resampled deltas, extract_diacritic_marks
    # uses the exact character slice from durations.
    reord = reorder_delayed_diacritics(ln.strokes)
    deltas = strokes_to_deltas(reord, step=0.05, height_norm=True)
    d0 = len(deltas) // 3
    d1 = len(deltas) - d0
    marks_aligned = extract_diacritic_marks([ln], durations_by_id={"syn-tc": [d0, d1]})
    assert len(marks_aligned["caron"]) == 1

    # 2. apply_diacritic_overlay with non-uniform durations places the caron over the exact
    #    character slice [p0:p1] dictated by durations, not at a linear fraction of the line.
    #    Build a 2-char line "mc" where 'm' spans x in [0, 3.0] (30 points) and 'c' spans x in [3.2, 3.6] (6 points).
    s_m = np.stack([np.linspace(0.0, 3.0, 30, dtype=np.float32), 0.5 + 0.4 * np.sin(np.linspace(0, 6, 30, dtype=np.float32))], axis=1)
    s_c = np.stack([np.linspace(3.2, 3.6, 6, dtype=np.float32), 0.5 + 0.2 * np.cos(np.linspace(0, 3, 6, dtype=np.float32))], axis=1)
    pts_all = np.concatenate([s_m, s_c], axis=0)
    d_arr = np.zeros((36, 3), dtype=np.float32)
    d_arr[1:, :2] = np.diff(pts_all, axis=0)
    d_arr[29, 2] = 1.0
    d_arr[35, 2] = 1.0
    _, specs = fold_croatian("mč")
    overlaid = apply_diacritic_overlay([s_m, s_c], d_arr, durations=[30, 6], specs=specs)
    assert len(overlaid) == 3
    placed_caron = overlaid[-1]
    caron_cx = float(0.5 * (placed_caron[:, 0].min() + placed_caron[:, 0].max()))
    assert 3.15 <= caron_cx <= 3.65






_PEN_PAGE = (
    b"1.27 w "
    b"10 80 m 40 70 l 70 85 l 120 72 l S "
    b"130 80 m 170 70 l 210 85 l S "
    b"10 30 m 50 20 l 90 35 l 140 22 l S"
)
_LINES_KEYS = {"id", "source", "format", "page", "index", "unit", "bbox", "strokes"}


def test_style_add_writes_shared_lines_jsonl_with_pages_append_and_text(data_tmp, tmp_path, capsys):
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(_PEN_PAGE, False)]}, {"contents": [(_PEN_PAGE, False)]}]))
    sdir = data_tmp / "styles" / "ana"
    lines_path = sdir / "lines.jsonl"

    # --pages 1 -> only page 1; records have the shared lines.jsonl shape and `<stem>:pPP-NNN` ids.
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--pages", "1"]) == 0
    capsys.readouterr()
    recs = [json.loads(r) for r in lines_path.read_text(encoding="utf-8").splitlines()]
    assert recs and all(_LINES_KEYS <= set(r) for r in recs)
    assert {r["page"] for r in recs} == {1}
    assert all(r["id"].startswith("notes:p01-") and r["format"] == "pdf" and r["unit"] == "pt" for r in recs)
    assert [r["index"] for r in recs] == list(range(1, len(recs) + 1))
    assert all(len(r["bbox"]) == 4 and r["strokes"] and len(r["strokes"][0][0]) == 2 for r in recs)
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "lines" and meta["lines"] == len(recs)
    assert (sdir / "text_style.json").is_file()

    # Existing style without --force/--append fails; --force + --append is a usage error.
    assert cli.main(["style", "add", str(pdf), "--name", "ana"]) == 1
    assert "--force" in capsys.readouterr().err
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--force", "--append"]) == 2
    capsys.readouterr()

    # --append adds page 2; re-adding page 1 keeps every id unique using `<stem>~N:pPP-NNN`.
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--pages", "2", "--append"]) == 0
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--pages", "1", "--append"]) == 0
    capsys.readouterr()
    recs2 = [json.loads(r) for r in lines_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs2) == 3 * len(recs)
    assert len({r["id"] for r in recs2}) == len(recs2)
    assert any(r["id"].startswith("notes~") and ":p01-" in r["id"] for r in recs2)
    assert {r["page"] for r in recs2} == {1, 2}
    assert json.loads((sdir / "meta.json").read_text(encoding="utf-8"))["lines"] == len(recs2)

    # --force replaces the lines; --transcriptions are stored as top-level `text`, --max-refs in meta.json.
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"lines": {"notes:p01-001": "jedan dva tri"}}), encoding="utf-8")
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--pages", "1", "--force",
                     "--transcriptions", str(tr), "--max-refs", "2"]) == 0
    capsys.readouterr()
    recs3 = [json.loads(r) for r in lines_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs3) == len(recs)
    assert recs3[0]["text"] == "jedan dva tri" and "text" not in recs3[1]
    assert json.loads((sdir / "meta.json").read_text(encoding="utf-8"))["max_refs"] == 2

    # Reserved name reports "reserved" and invalid page range fails cleanly.
    assert cli.main(["style", "add", str(pdf), "--name", "generic"]) == 1
    assert "reserved" in capsys.readouterr().err
    assert cli.main(["style", "add", str(pdf), "--name", "ana", "--pages", "5-2", "--force"]) == 1
    capsys.readouterr()


def test_style_add_keeps_symbol_bank_meta_and_reads_inkio_formats(data_tmp, tmp_path, monkeypatch, capsys):
    # An existing symbol-bank style keeps its bank and counts.
    sdir = data_tmp / "styles" / "combo"
    sdir.mkdir(parents=True)
    (sdir / "bank.npz").write_bytes(b"placeholder")
    (sdir / "meta.json").write_text(
        json.dumps({"version": 2, "kind": "personal", "name": "combo", "symbols": 55, "variants": 682}),
        encoding="utf-8",
    )
    pdf = tmp_path / "n.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(_PEN_PAGE, False)]}]))
    assert cli.main(["style", "add", str(pdf), "--name", "combo"]) == 0
    capsys.readouterr()
    assert (sdir / "bank.npz").read_bytes() == b"placeholder"
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["symbols"] == 55 and meta["variants"] == 682 and meta["kind"] == "personal" and meta["lines"] >= 1

    # Non-PDF ink formats go through deepcursive.inkio/lines and build both lines.jsonl and text_style.json.
    xopp_fixture = Path(__file__).resolve().parent / "data" / "sample_notes.xopp"
    assert cli.main(["style", "add", str(xopp_fixture), "--name", "xopp-cli"]) == 0
    capsys.readouterr()
    xrec = json.loads((data_tmp / "styles" / "xopp-cli" / "lines.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert _LINES_KEYS <= set(xrec) and xrec["format"] == "xopp"
    assert (data_tmp / "styles" / "xopp-cli" / "text_style.json").is_file()

    # Standalone textmodel.add_style_from_file handles missing vs present deepcursive.inkio cleanly.
    ink = tmp_path / "page.xopp"
    ink.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "deepcursive.inkio", None)
    with pytest.raises(ValueError, match="inkio"):
        add_style_from_file(ink, "other")
    monkeypatch.delitem(sys.modules, "deepcursive.inkio")

    class FakeLine:
        id, page, index, unit, source, format = "page:p01-001", 1, 1, "pt", "page.xopp", "xopp"
        bbox = (0.0, 0.0, 100.0, 12.0)
        annotations = {}
        strokes = [np.array([[0.0, 0.0], [50.0, 10.0], [100.0, 2.0]])]

    fake_inkio = types.ModuleType("deepcursive.inkio")
    fake_inkio.InkFormatError = type("InkFormatError", (Exception,), {})
    fake_inkio.read_ink = lambda path, min_width=None: object()
    fake_lines = types.ModuleType("deepcursive.lines")
    fake_lines.LineOptions = lambda max_gap=None, filter_drawings=True: (max_gap, filter_drawings)
    fake_lines.cut_lines = lambda doc, options, pages, return_pages: [types.SimpleNamespace(lines=[FakeLine()])]
    monkeypatch.setitem(sys.modules, "deepcursive.inkio", fake_inkio)
    monkeypatch.setitem(sys.modules, "deepcursive.lines", fake_lines)
    add_style_from_file(ink, "other")
    rec = json.loads((data_tmp / "styles" / "other" / "lines.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert _LINES_KEYS <= set(rec) and rec["id"] == "page:p01-001" and rec["format"] == "xopp"
    assert rec["strokes"] == [[[0.0, 0.0], [50.0, 10.0], [100.0, 2.0]]]

    # Extension point `add_style_from_lines` accepts alpha1-ink duck-typed Line objects and has concise str().
    from deepcursive.textmodel import add_style_from_lines

    class AlphaLine:
        id, page, index, unit, source, format = "doc:p01-001", 1, 1, "pt", "doc.inkml", "inkml"
        bbox = (0.0, 0.0, 120.0, 20.0)
        annotations = {}
        text = "Kratki primjer za tekstualni stil"
        strokes = _sample_strokes()

    ts = add_style_from_lines([AlphaLine()], "from-lines", max_refs=3, overwrite=True)
    assert ts.name == "from-lines" and len(ts.ref_lines) == 1
    assert "from-lines" in str(ts) and "reference line" in str(ts)
    assert (data_tmp / "styles" / "from-lines" / "text_style.json").is_file()


def _load_finetune_script_module():
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_text.py"
    spec = importlib.util.spec_from_file_location("finetune_text", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_transcription_kind_filtering_and_cli_kinds_report(tmp_path, monkeypatch, capsys):
    # Document 1: legacy transcription without `kind` (must default to "prose").
    d_tinf = tmp_path / "tinf"
    d_tinf.mkdir()
    l_tinf = d_tinf / "retci.json"
    tr_tinf = d_tinf / "transkripcija.json"
    l_tinf.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_tinf.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Teorija informacije mjeri entropiju izvora",
                },
                "skip": ["p01-002"],
            }
        ),
        encoding="utf-8",
    )

    # Document 2: transcription with explicit `kind` ("prose" and "code"),
    # where the code line would otherwise pass `is_clean_prose`.
    d_arh = tmp_path / "arh-programski"
    d_arh.mkdir()
    l_arh = d_arh / "retci.json"
    tr_arh = d_arh / "transkripcija.json"
    l_arh.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
                {"id": "p01-003", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=60.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_arh.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Negativan broj ostaje isti na pocetku",
                    "p01-002": "bool MaxNepar(int a[], int n, int* najveci){",
                    "p01-003": "1k → 2k",
                },
                "kind": {
                    "p01-001": "prose",
                    "p01-002": "code",
                    "p01-003": "prose",
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Dataset loader with prose_only=True excludes `kind: "code"` even when text looks lowercase/alpha.
    prose_lines = load_dataset([l_tinf, l_arh], transcriptions=[tr_tinf, tr_arh], prose_only=True, require_text=True)
    assert [ln.id for ln in prose_lines] == ["tinf:p01-001", "arh-programski:p01-001"]

    # 2. Explicitly requesting both prose and code keeps the code line too.
    both_lines = load_dataset(
        [l_tinf, l_arh],
        transcriptions=[tr_tinf, tr_arh],
        kinds=("prose", "code"),
        prose_only=True,
        require_text=True,
    )
    assert [ln.id for ln in both_lines] == ["tinf:p01-001", "arh-programski:p01-001", "arh-programski:p01-002"]

    # 3. CLI default `--kinds` is prose only and prints counts per kind and per document.
    mod = _load_finetune_script_module()
    captured: list[TextLine] = []

    def fake_finetune(target_lines, cfg, **kwargs):
        captured.clear()
        captured.extend(target_lines)
        return {"ok": True}

    monkeypatch.setattr(mod, "finetune_scrawler", fake_finetune)
    rc = mod.main(
        [
            "--name", "writer-kind",
            "--lines", str(l_tinf), str(l_arh),
            "--transcriptions", str(tr_tinf), str(tr_arh),
            "--steps", "1",
        ]
    )
    assert rc == 0
    assert [ln.id for ln in captured] == ["tinf:p01-001", "arh-programski:p01-001"]
    out = capsys.readouterr().out
    assert "prose" in out and "code" in out
    assert "tinf" in out and "arh-programski" in out
    assert "kept=2" in out

    # 4. CLI with `--kinds prose code` keeps the code line as well.
    rc2 = mod.main(
        [
            "--name", "writer-kind",
            "--lines", str(l_tinf), str(l_arh),
            "--transcriptions", str(tr_tinf), str(tr_arh),
            "--kinds", "prose", "code",
            "--steps", "1",
        ]
    )
    assert rc2 == 0
    assert [ln.id for ln in captured] == ["tinf:p01-001", "arh-programski:p01-001", "arh-programski:p01-002"]
    out2 = capsys.readouterr().out
    assert "kept=3" in out2


def test_multidoc_retci_json_unique_prefixed_ids_transcriptions_and_holdout(tmp_path, monkeypatch, capsys):
    d_baze = tmp_path / "baze"
    d_num = tmp_path / "nummat"
    d_baze.mkdir()
    d_num.mkdir()

    l_baze = d_baze / "retci.json"
    tr_baze = d_baze / "transkripcija.json"
    l_num = d_num / "retci.json"
    tr_num = d_num / "transkripcija.json"

    l_baze.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_baze.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Operacije nad relacijom u bazama podataka",
                    "p01-002": "Prirodno spajanje tablica po kljucu",
                },
                "kind": {"p01-001": "prose", "p01-002": "prose"},
            }
        ),
        encoding="utf-8",
    )

    l_num.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
                {"id": "p02-001", "page": 2, "strokes": [s.tolist() for s in _sample_strokes(offset_y=60.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_num.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Numericka analiza i aproksimacija funkcija",
                    "p01-002": "Pogreska zaokruzivanja u pokretnom zarezu",
                    "p02-001": "Iterativna metoda za sustav jednadzbi",
                },
                "kind": {"p01-001": "prose", "p01-002": "prose", "p02-001": "prose"},
            }
        ),
        encoding="utf-8",
    )

    # 1. Multiple retci.json files get unique `<document>:pPP-NNN` IDs and per-document transcriptions.
    lines = load_dataset([l_baze, l_num], transcriptions=[tr_baze, tr_num], require_text=True)
    ids = [ln.id for ln in lines]
    assert ids == ["baze:p01-001", "baze:p01-002", "nummat:p01-001", "nummat:p01-002", "nummat:p02-001"]
    assert len(set(ids)) == len(ids)
    by_id = {ln.id: ln.text for ln in lines}
    assert by_id["baze:p01-001"].startswith("Operacije nad relacijom")
    assert by_id["nummat:p01-001"].startswith("Numericka analiza")

    # Even if transcription files are passed in a different order from --lines,
    # sibling files in distinct document folders still pair with their own document.
    lines_reordered = load_dataset([l_baze, l_num], transcriptions=[tr_num, tr_baze], require_text=True)
    by_id_reordered = {ln.id: ln.text for ln in lines_reordered}
    assert by_id_reordered["baze:p01-001"].startswith("Operacije nad relacijom")
    assert by_id_reordered["nummat:p01-001"].startswith("Numericka analiza")

    # 2. CLI `--holdout-ids` with prefixed ID excludes only that document's line.
    mod = _load_finetune_script_module()
    captured: list[TextLine] = []

    def fake_finetune(target_lines, cfg, **kwargs):
        captured.clear()
        captured.extend(target_lines)
        return {"ok": True}

    monkeypatch.setattr(mod, "finetune_scrawler", fake_finetune)
    rc = mod.main(
        [
            "--name", "writer-ids",
            "--lines", str(l_baze), str(l_num),
            "--transcriptions", str(tr_baze), str(tr_num),
            "--holdout-ids", "baze:p01-001",
            "--steps", "1",
        ]
    )
    assert rc == 0
    assert [ln.id for ln in captured] == ["baze:p01-002", "nummat:p01-001", "nummat:p01-002", "nummat:p02-001"]
    capsys.readouterr()

    # 3. Ambiguous unprefixed `--holdout-ids p01-001` across multiple documents fails with a clear error.
    rc_ambig = mod.main(
        [
            "--name", "writer-ids",
            "--lines", str(l_baze), str(l_num),
            "--transcriptions", str(tr_baze), str(tr_num),
            "--holdout-ids", "p01-001",
            "--steps", "1",
        ]
    )
    assert rc_ambig != 0
    err = capsys.readouterr().err
    assert "p01-001" in err
    assert "baze:p01-001" in err and "nummat:p01-001" in err

    # 4. Single document accepts both unprefixed and prefixed `--holdout-ids`.
    rc_single_unpref = mod.main(
        [
            "--name", "writer-one",
            "--lines", str(l_baze),
            "--transcriptions", str(tr_baze),
            "--holdout-ids", "p01-001",
            "--steps", "1",
        ]
    )
    assert rc_single_unpref == 0
    assert len(captured) == 1 and captured[0].text.startswith("Prirodno spajanje")
    capsys.readouterr()

    rc_single_pref = mod.main(
        [
            "--name", "writer-one",
            "--lines", str(l_baze),
            "--transcriptions", str(tr_baze),
            "--holdout-ids", "baze:p01-002",
            "--steps", "1",
        ]
    )
    assert rc_single_pref == 0
    assert len(captured) == 1 and captured[0].text.startswith("Operacije nad relacijom")
    capsys.readouterr()

    # 5. Direct unit checks for resolve_holdout_ids, JSONL kind loading, and DatasetStats.
    from deepcursive.textmodel import DatasetStats, load_transcriptions_with_kinds, resolve_holdout_ids

    with pytest.raises(ValueError, match="ambiguous holdout ID 'p01-001'"):
        resolve_holdout_ids(lines, ["p01-001"])
    assert resolve_holdout_ids(lines, ["baze:p01-001"]) == {"baze:p01-001"}
    assert resolve_holdout_ids(lines, ["p02-001"]) == {"nummat:p02-001"}

    jsonl_tr = tmp_path / "kinds.jsonl"
    jsonl_tr.write_text(
        json.dumps({"id": "p01-001", "text": "return 0;", "kind": "code"}) + "\n"
        + json.dumps({"id": "p01-002", "text": "Obican redak proze"}) + "\n",
        encoding="utf-8",
    )
    t_map, k_map = load_transcriptions_with_kinds(jsonl_tr)
    assert t_map == {"p01-001": "return 0;", "p01-002": "Obican redak proze"}
    assert k_map == {"p01-001": "code"}

    st = DatasetStats()
    kept_st = load_dataset(
        [l_baze, l_num],
        transcriptions=[tr_baze, tr_num],
        prose_only=True,
        require_text=True,
        holdout_ids=["baze:p01-001"],
        stats=st,
    )
    assert len(kept_st) == 4 and st.kept == 4 and st.dropped_holdout == 1
    assert st.by_document["baze"].kept == 1 and st.by_document["baze"].dropped_holdout == 1
    assert st.by_document["nummat"].kept == 3 and st.by_kind["prose"].kept == 4


def test_resolve_holdout_ids_rejects_unknown_ids(tmp_path, monkeypatch, capsys):
    from deepcursive.textmodel import resolve_holdout_ids

    d_doc = tmp_path / "baze"
    d_doc.mkdir()
    l_doc = d_doc / "retci.json"
    tr_doc = d_doc / "transkripcija.json"
    l_doc.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_doc.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Operacije nad relacijom u bazama podataka",
                    "p01-002": "Prirodno spajanje tablica po kljucu",
                },
                "kind": {"p01-001": "prose", "p01-002": "prose"},
            }
        ),
        encoding="utf-8",
    )

    lines = load_dataset([l_doc], transcriptions=[tr_doc], require_text=True)

    with pytest.raises(ValueError) as exc_info:
        resolve_holdout_ids(lines, ["zzz"])
    assert "zzz" in str(exc_info.value)

    with pytest.raises(ValueError) as exc_multi:
        resolve_holdout_ids(lines, ["p01-001", "zzz", "baze:p99-999"])
    msg = str(exc_multi.value)
    assert "zzz" in msg and "baze:p99-999" in msg

    mod = _load_finetune_script_module()
    monkeypatch.setattr(mod, "finetune_scrawler", lambda *a, **kw: {"ok": True})
    rc = mod.main(
        [
            "--name", "writer-missing-holdout",
            "--lines", str(l_doc),
            "--transcriptions", str(tr_doc),
            "--holdout-ids", "zzz", "baze:p99-999",
            "--steps", "1",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "zzz" in err and "baze:p99-999" in err


def test_finetune_all_lines_is_orthogonal_to_kinds_and_documented_in_cli(tmp_path, monkeypatch, capsys):
    d_arh = tmp_path / "arh"
    d_arh.mkdir()
    l_arh = d_arh / "retci.json"
    tr_arh = d_arh / "transkripcija.json"
    l_arh.write_text(
        json.dumps(
            [
                {"id": "p01-001", "page": 1, "strokes": [s.tolist() for s in _sample_strokes()]},
                {"id": "p01-002", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=30.0)]},
                {"id": "p01-003", "page": 1, "strokes": [s.tolist() for s in _sample_strokes(offset_y=60.0)]},
            ]
        ),
        encoding="utf-8",
    )
    tr_arh.write_text(
        json.dumps(
            {
                "lines": {
                    "p01-001": "Negativan broj ostaje isti na pocetku",
                    "p01-002": "bool MaxNepar(int a[], int n, int* najveci){",
                    "p01-003": "1k → 2k",
                },
                "kind": {
                    "p01-001": "prose",
                    "p01-002": "code",
                    "p01-003": "prose",
                },
            }
        ),
        encoding="utf-8",
    )

    mod = _load_finetune_script_module()

    # Help text must clarify that --all-lines only controls the clean-prose filter and --kinds still selects kinds.
    help_text = mod.build_parser().format_help()
    all_lines_section = help_text.rsplit("--all-lines", 1)[1].split("--max-lines", 1)[0]
    assert "--kinds" in all_lines_section

    captured: list[TextLine] = []

    def fake_finetune(target_lines, cfg, **kwargs):
        captured.clear()
        captured.extend(target_lines)
        return {"ok": True}

    monkeypatch.setattr(mod, "finetune_scrawler", fake_finetune)

    # With --all-lines alone, short/math prose (p01-003) is kept, while code (p01-002) stays dropped by --kinds prose.
    rc1 = mod.main(
        [
            "--name", "writer-all",
            "--lines", str(l_arh),
            "--transcriptions", str(tr_arh),
            "--all-lines",
            "--steps", "1",
        ]
    )
    assert rc1 == 0
    assert [ln.id for ln in captured] == ["p01-001", "p01-003"]
    out1 = capsys.readouterr().out
    assert "kinds=[prose]" in out1 and "clean_prose_filter=off" in out1
    assert "kept=2" in out1 and "kind=1" in out1

    # Adding --kinds prose code alongside --all-lines includes code as well.
    rc2 = mod.main(
        [
            "--name", "writer-all",
            "--lines", str(l_arh),
            "--transcriptions", str(tr_arh),
            "--all-lines",
            "--kinds", "prose", "code",
            "--steps", "1",
        ]
    )
    assert rc2 == 0
    assert [ln.id for ln in captured] == ["p01-001", "p01-002", "p01-003"]
    out2 = capsys.readouterr().out
    assert "kinds=[prose, code]" in out2 and "clean_prose_filter=off" in out2
    assert "kept=3" in out2



# --- snap_alignment_to_pen_lifts: the released model's alignment convention -----------------


def _pen(n: int, lifts) -> np.ndarray:
    p = np.zeros(n)
    p[list(lifts)] = 1.0
    return p


def _check_valid(durs, n, length):
    assert len(durs) == length
    assert sum(durs) == n
    assert min(durs) >= 1


def test_snap_space_gets_first_point_of_next_word():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # "ab cd": word 1 = points 0..9 (lift at 9), word 2 = points 10..19 (lift at 19).
    # CTC gave the space 3 points taken from both words: a=5, b=4 (0..8), ' '=3 (9..11), c=4, d=4.
    n = 20
    pen = _pen(n, [9, 19])
    x = np.r_[np.arange(10) * 0.04, 1.2 + np.arange(10) * 0.04]
    durs = snap_alignment_to_pen_lifts([5, 4, 3, 4, 4], "ab cd", pen, x)
    _check_valid(durs, n, 5)
    bounds = np.r_[0, np.cumsum(durs)]
    assert durs[2] == 1
    assert bounds[2] == 10  # the space point is the first point after the lift
    assert pen[bounds[2] - 1] == 1  # 'b' ends on the lift
    assert bounds[3] == 11  # 'c' starts right after the space point
    assert durs[0] == 5 and durs[1] == 5


def test_snap_space_picks_lift_with_largest_rightward_jump():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # 'b' has an inner lift (point 6, small jump back for a second stroke); the word gap lift is at 9.
    n = 20
    pen = _pen(n, [6, 9, 19])
    x = np.r_[np.arange(7) * 0.04, 0.2 + np.arange(3) * 0.04, 1.3 + np.arange(10) * 0.04]
    durs = snap_alignment_to_pen_lifts([4, 3, 4, 5, 4], "ab cd", pen, x)
    bounds = np.r_[0, np.cumsum(durs)]
    _check_valid(durs, n, 5)
    assert durs[2] == 1 and bounds[2] == 10


def test_snap_space_never_takes_a_backward_lift_inside_a_letter():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # "at b": 'a' 0..4, 't' 5..9 with the bar as a second stroke (lift at 7, the next point jumps
    # back), no pen lift between the words. The space must not land inside the 't'.
    n = 20
    pen = _pen(n, [7, 19])
    x = np.r_[np.arange(5) * 0.05, 0.25, 0.3, 0.35, 0.2, 0.3, 0.6 + np.arange(10) * 0.05]
    durs = snap_alignment_to_pen_lifts([5, 5, 1, 9], "at b", pen, x)
    _check_valid(durs, n, 4)
    assert durs == [5, 5, 1, 9]  # fallback to the CTC boundary with a 1-point space
    # NaN or equal x at the lift is no word gap either
    x[8] = x[7]
    assert snap_alignment_to_pen_lifts([5, 5, 1, 9], "at b", pen, x) == [5, 5, 1, 9]


def test_snap_space_rejects_nan_and_prefers_jump_past_the_word():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 20
    pen = _pen(n, [9, 19])
    x = np.r_[np.arange(10) * 0.04, 1.2 + np.arange(10) * 0.04]
    x_nan = x.copy()
    x_nan[9] = np.nan
    durs = snap_alignment_to_pen_lifts([5, 4, 3, 4, 4], "ab cd", pen, x_nan)
    _check_valid(durs, n, 5)
    assert durs[2] == 1 and sum(durs[:2]) != 10  # NaN jump is not a word gap: CTC fallback
    # "it b": the dot of the i (lift 3) jumps right by more than the word gap lift (7), but
    # lands left of the t-bar's end... only the lift whose next point is right of the word counts.
    pen = _pen(12, [3, 7, 11])
    x = np.r_[0.0, 0.1, 0.2, 0.3, 0.64, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    x[4:8] = [0.1, 0.35, 0.45, 0.55]
    x[8:] = [0.9, 1.0, 1.1, 1.2]
    durs = snap_alignment_to_pen_lifts([3, 5, 1, 3], "it b", pen, x)
    _check_valid(durs, 12, 4)
    assert sum(durs[:2]) == 8  # the gap lift 7 (next point 0.9 > everything so far)


def test_snap_random_invariants_with_nan_backward_and_missing_x():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    rng = np.random.default_rng(7)
    for _ in range(1500):
        L = int(rng.integers(1, 14))
        text = "".join(rng.choice(list("at b i"), size=L))
        durs = [int(d) for d in rng.integers(1, 6, size=L)]
        n = sum(durs)
        pen = (rng.random(n) < 0.3).astype(float)
        x = np.cumsum(rng.normal(0.0, 0.3, size=n))
        if rng.random() < 0.3:
            x[rng.integers(0, n)] = np.nan
        out = snap_alignment_to_pen_lifts(durs, text, pen, None if rng.random() < 0.3 else x)
        _check_valid(out, n, L)


def test_snap_space_without_x_uses_lift_closest_to_ctc_start():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 20
    pen = _pen(n, [3, 9, 19])
    durs = snap_alignment_to_pen_lifts([5, 4, 3, 4, 4], "ab cd", pen)
    bounds = np.r_[0, np.cumsum(durs)]
    _check_valid(durs, n, 5)
    assert durs[2] == 1 and bounds[2] == 10


def test_snap_space_without_any_lift_still_gets_one_point_at_ctc_start():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 20
    pen = _pen(n, [19])  # connected writing across the gap: no lift
    durs = snap_alignment_to_pen_lifts([5, 4, 3, 4, 4], "ab cd", pen)
    _check_valid(durs, n, 5)
    assert durs == [5, 4, 1, 6, 4]


def test_snap_space_falls_back_when_next_char_would_lose_all_points():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # The only lift is at the very end of 'c' (point 13): using it would leave 'c' empty.
    n = 16
    pen = _pen(n, [14, 15])
    durs = snap_alignment_to_pen_lifts([5, 4, 3, 3, 1], "ab cd", pen)
    _check_valid(durs, n, 5)
    assert durs[2] == 1
    assert np.cumsum(durs)[1] == 9  # the space sits at its CTC start


def test_snap_two_spaces_in_a_row_get_one_point_each():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 20
    pen = _pen(n, [9, 19])
    x = np.r_[np.arange(10) * 0.04, 1.2 + np.arange(10) * 0.04]
    durs = snap_alignment_to_pen_lifts([5, 3, 2, 2, 4, 4], "ab  cd", pen, x)
    _check_valid(durs, n, 6)
    bounds = np.r_[0, np.cumsum(durs)]
    assert durs[2] == 1 and durs[3] == 1
    assert bounds[2] == 10 and bounds[4] == 12


def test_snap_space_at_start_and_end_of_line():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 12
    pen = _pen(n, [5, 11])
    durs = snap_alignment_to_pen_lifts([3, 4, 5], " ab", pen)
    _check_valid(durs, n, 3)
    assert durs[0] == 1

    durs = snap_alignment_to_pen_lifts([5, 4, 3], "ab ", pen)
    _check_valid(durs, n, 3)
    assert durs[2] == 1

    durs = snap_alignment_to_pen_lifts([4, 3, 5], "a  ", pen)
    _check_valid(durs, n, 3)
    assert durs[1:] == [1, 1]

    assert snap_alignment_to_pen_lifts([2, 3], "  ", _pen(5, [4])) == [2, 3]


def test_snap_letter_boundary_moves_onto_nearby_lift():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # "ab": 'a' is points 0..11 with a lift at 11; CTC put the boundary 2 points late (14).
    n = 24
    pen = _pen(n, [11, 23])
    durs = snap_alignment_to_pen_lifts([14, 10], "ab", pen)
    assert durs == [12, 12]
    # ... and 2 points early.
    assert snap_alignment_to_pen_lifts([10, 14], "ab", pen) == [12, 12]


def test_snap_letter_boundary_ignores_lift_outside_window():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    n = 30
    pen = _pen(n, [9, 29])
    # The lift is 6 points from the boundary (window 4): unchanged.
    assert snap_alignment_to_pen_lifts([16, 14], "ab", pen) == [16, 14]
    # A wider window reaches it when both letters are long enough (a third of 18 is 6).
    assert snap_alignment_to_pen_lifts([18, 18], "ab", _pen(36, [11, 35]), window=6) == [12, 24]


def test_snap_window_is_capped_by_a_third_of_the_shorter_letter():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    # 'i' is 6 points long: the window is 6 // 3 = 2, so a lift 3 points away is not used.
    n = 26
    pen = _pen(n, [16, 25])
    assert snap_alignment_to_pen_lifts([14, 6, 6], "nim", pen) == [14, 6, 6]
    # Very short letters (1-2 points) never move.
    pen2 = _pen(8, [3, 7])
    assert snap_alignment_to_pen_lifts([2, 1, 2, 3], "abcd", pen2) == [2, 1, 2, 3]


def test_snap_preserves_sum_and_minimum_on_random_inputs():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    rng = np.random.default_rng(0)
    alphabet = "ab cdef ghij "
    for _ in range(400):
        L = int(rng.integers(1, 12))
        text = "".join(rng.choice(list(alphabet), size=L))
        durs = [int(d) for d in rng.integers(1, 7, size=L)]
        n = sum(durs)
        pen = (rng.random(n) < 0.25).astype(float)
        pen[-1] = 1.0
        x = np.cumsum(rng.normal(0.03, 0.3, size=n))
        out = snap_alignment_to_pen_lifts(durs, text, pen, x if rng.random() < 0.7 else None)
        _check_valid(out, n, L)
        for k, c in enumerate(text):
            if c == " " and text.strip():
                assert out[k] == 1


def test_snap_rejects_inconsistent_input():
    from deepcursive.textmodel.training import snap_alignment_to_pen_lifts

    with pytest.raises(ValueError):
        snap_alignment_to_pen_lifts([3, 3], "abc", _pen(6, [5]))
    with pytest.raises(ValueError):
        snap_alignment_to_pen_lifts([3, 2], "ab", _pen(6, [5]))
    assert snap_alignment_to_pen_lifts([], "", _pen(0, [])) == []


def test_prepare_samples_alignment_option(tmp_path, monkeypatch):
    import sys

    from deepcursive.textmodel.training import prepare_samples

    s_dir = _write_fake_scrawler_pkg(tmp_path / "fake_scrawler")
    monkeypatch.syspath_prepend(str(s_dir))
    for name in [k for k in sys.modules if k == "scrawler" or k.startswith("scrawler.")]:
        monkeypatch.delitem(sys.modules, name)
    from scrawler.site_model import SiteModel

    model = SiteModel()
    line = TextLine(strokes=_sample_strokes(), text="ab cd", id="l1")
    for alignment in ("scrawler", "ctc"):
        (sample,) = prepare_samples([line], model, reorder_diacritics=False, alignment=alignment)
        assert sum(sample.durations) == len(sample.deltas)
        assert min(sample.durations) >= 1
    (snapped,) = prepare_samples([line], model, reorder_diacritics=False)
    assert snapped.durations[2] == 1
    with pytest.raises(ValueError):
        prepare_samples([line], model, alignment="nope")


def test_prepare_samples_ctc_does_not_snap(tmp_path, monkeypatch):
    import sys

    from deepcursive.textmodel import training

    s_dir = _write_fake_scrawler_pkg(tmp_path / "fake_scrawler")
    monkeypatch.syspath_prepend(str(s_dir))
    for name in [k for k in sys.modules if k == "scrawler" or k.startswith("scrawler.")]:
        monkeypatch.delitem(sys.modules, name)
    from scrawler.site_model import SiteModel

    model = SiteModel()
    line = TextLine(strokes=_sample_strokes(), text="ab cd", id="l1")
    calls = []
    real = training.snap_alignment_to_pen_lifts
    monkeypatch.setattr(training, "snap_alignment_to_pen_lifts", lambda *a, **k: calls.append(1) or real(*a, **k))
    training.prepare_samples([line], model, reorder_diacritics=False, alignment="ctc")
    assert not calls
    training.prepare_samples([line], model, reorder_diacritics=False, alignment="scrawler")
    assert calls


def test_cpu_if_mps_copies_only_mps_modules_and_caches():
    import types

    import torch

    from deepcursive.textmodel.training import _cpu_if_mps

    plain = torch.nn.Linear(2, 2)
    assert _cpu_if_mps(plain) is plain  # cpu module stays itself
    assert _cpu_if_mps(torch.nn.Identity()) is not None  # no parameters: returned as is

    class FakeMps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

        def parameters(self, recurse=True):
            return iter([types.SimpleNamespace(device=torch.device("mps"))])

    m = FakeMps()
    cpu = _cpu_if_mps(m)
    assert cpu is not m and not cpu.training
    assert _cpu_if_mps(m) is cpu  # cached


def test_finetune_resume_refuses_alignment_mismatch(data_tmp, tmp_path):
    import torch
    from deepcursive.textmodel.training import FinetuneConfig, finetune_scrawler

    s_dir = _write_fake_scrawler_pkg(tmp_path / "fake_scrawler")
    lines = [TextLine(strokes=_sample_strokes(), text="Primjer kratkog teksta", id="l1", writer_id="w1")]
    out_dir = tmp_path / "style_out"
    kw = dict(style_name="w1", steps=1, batch_size=1, grad_accum=1, planner_steps=1, sample_every=0,
              save_every=1, seed=1, device="cpu")
    finetune_scrawler(lines, FinetuneConfig(alignment="ctc", **kw), scrawler_dir=s_dir, resume=False, output_dir=out_dir)
    kw["steps"] = 2
    with pytest.raises(ValueError, match="alignment"):
        finetune_scrawler(lines, FinetuneConfig(alignment="scrawler", **kw), scrawler_dir=s_dir,
                          resume=True, output_dir=out_dir)
    # a checkpoint without the key is a pre-alignment (CTC) run
    state = torch.load(str(out_dir / "train_state.pt"), map_location="cpu", weights_only=False)
    state["config"].pop("alignment", None)
    torch.save(state, str(out_dir / "train_state.pt"))
    with pytest.raises(ValueError, match="alignment"):
        finetune_scrawler(lines, FinetuneConfig(alignment="scrawler", **kw), scrawler_dir=s_dir,
                          resume=True, output_dir=out_dir)
    finetune_scrawler(lines, FinetuneConfig(alignment="ctc", **kw), scrawler_dir=s_dir, resume=True, output_dir=out_dir)


def test_finetune_script_alignment_flag():
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "finetune_text.py"
    spec = importlib.util.spec_from_file_location("finetune_text_align", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = ["--name", "w", "--lines", "x.json"]
    assert mod.build_parser().parse_args(base).alignment == "scrawler"
    assert mod.build_parser().parse_args([*base, "--alignment", "ctc"]).alignment == "ctc"
