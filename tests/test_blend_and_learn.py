"""Unit tests for Scrawler text-model weight blending, geometric metrics, and `deepcursive learn`.

Runs completely without PyTorch weights, Kaggle CLI, or real user datasets
(passes with ``DEEPCURSIVE_DATA=/nonexistent``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deepcursive.cli import main as cli_main
from deepcursive.textmodel.backend import FakeTextBackend, RawGeneration
from deepcursive.textmodel.blend import (
    BlendAlphaResult,
    ComparisonCell,
    LineGeometry,
    blend_checkpoints,
    blend_embedding_matrix,
    blend_state_dicts,
    evaluate_backend_on_sentences,
    load_locked_test_lines,
    measure_line_geometry,
    pick_best_attempt,
    render_comparison_sheet,
    select_blend_alpha,
    summarize_geometries,
)
from deepcursive.textmodel.learn import (
    EXIT_CODE_FALLBACK,
    LearnError,
    prepare_learn_dataset,
    select_and_save_blended_style,
    select_holdout_lines,
    stage_kaggle_learn_bundle,
)
from deepcursive.textmodel.strokes import TextLine
from deepcursive.textmodel.style_store import (
    TextStyle,
    TextStyleError,
    load_text_style,
    save_text_style,
    write_lines_jsonl,
)


def _make_word_strokes(
    n_words: int = 3,
    *,
    slant_deg: float = 0.0,
    char_w: float = 10.0,
    char_h: float = 20.0,
    word_gap: float = 20.0,
    chars_per_word: int = 4,
) -> list[np.ndarray]:
    """Synthesize clean multi-word strokes with controlled slant, letter aspect, and word spacing."""
    dx_slant = -math.tan(math.radians(slant_deg)) * char_h
    strokes: list[np.ndarray] = []
    x = 0.0
    for w_idx in range(n_words):
        for c_idx in range(chars_per_word):
            # Vertical downstroke with controlled slant + small loop width.
            pts = np.array(
                [
                    [x - 0.5 * dx_slant, 0.0],
                    [x + 0.5 * dx_slant, char_h],
                    [x + char_w * 0.8 + 0.5 * dx_slant, char_h],
                    [x + char_w * 0.8 - 0.5 * dx_slant, 0.0],
                ],
                dtype=np.float32,
            )
            strokes.append(pts)
            x += char_w
        if w_idx < n_words - 1:
            x += word_gap
    return strokes


def _make_sample_lines(n: int = 12, *, with_text: bool = True) -> list[TextLine]:
    samples = [
        "Prva rečenica za probu sustava.",
        "Druga linija sadrži č ć š ž đ.",
        "Treća rečenica ima brojeve 123.",
        "Četvrti redak testira mješavinu.",
        "Peta linija provjerava čitljivost.",
        "Šesta rečenica sadrži slovo đak.",
    ]
    out: list[TextLine] = []
    for i in range(n):
        txt = samples[i % len(samples)] if with_text else ""
        out.append(
            TextLine(
                strokes=_make_word_strokes(n_words=4, slant_deg=8.0),
                text=txt,
                id=f"doc:p{i + 1:02d}-001",
                source="doc.pdf",
                page=i + 1,
                writer_id="tester",
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. Weight blending & null_token alignment
# ---------------------------------------------------------------------------


def test_blend_embedding_matrix_expanded_aligns_null_token_and_parents() -> None:
    torch = pytest.importorskip("torch")

    base_itos = ["a", "b", "c"]
    ft_itos = ["a", "b", "c", "č", "ć"]

    # Base: rows 0=a, 1=b, 2=c, 3=null_token
    base_w = torch.tensor(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [100.0, 100.0],  # null_token at index 3
        ],
        dtype=torch.float32,
    )
    # Fine-tuned: rows 0=a, 1=b, 2=c, 3=č, 4=ć, 5=null_token
    ft_w = torch.tensor(
        [
            [11.0, 10.0],
            [12.0, 10.0],
            [13.0, 10.0],
            [23.0, 20.0],  # č
            [33.0, 30.0],  # ć
            [200.0, 200.0],  # null_token at index 5
        ],
        dtype=torch.float32,
    )

    out = blend_embedding_matrix(base_w, ft_w, base_itos, ft_itos, alpha=0.5, has_null_token=True, vocab_mode="expanded")
    assert out.shape == (6, 2)
    # Shared tokens a, b, c
    assert torch.allclose(out[0], torch.tensor([6.0, 5.0]))
    assert torch.allclose(out[1], torch.tensor([7.0, 5.0]))
    assert torch.allclose(out[2], torch.tensor([8.0, 5.0]))
    # Extra tokens č and ć must blend with parent 'c' (base row 2 = [3, 0]), NOT base null_token [100, 100]!
    assert torch.allclose(out[3], torch.tensor([13.0, 10.0]))
    assert torch.allclose(out[4], torch.tensor([18.0, 15.0]))
    # Null token at row 5 must blend base[3] ([100, 100]) with ft[5] ([200, 200]) = [150, 150]!
    assert torch.allclose(out[5], torch.tensor([150.0, 150.0]))

    # Endpoints: alpha=1.0 recovers ft_w exactly.
    out1 = blend_embedding_matrix(base_w, ft_w, base_itos, ft_itos, alpha=1.0, has_null_token=True, vocab_mode="expanded")
    assert torch.allclose(out1, ft_w)


def test_blend_embedding_matrix_base_mode_aligns_null_token() -> None:
    torch = pytest.importorskip("torch")

    base_itos = ["a", "b", "c"]
    ft_itos = ["a", "b", "c", "č", "ć"]

    base_w = torch.tensor([[1.0], [2.0], [3.0], [100.0]], dtype=torch.float32)
    ft_w = torch.tensor([[5.0], [6.0], [7.0], [999.0], [888.0], [200.0]], dtype=torch.float32)

    out = blend_embedding_matrix(base_w, ft_w, base_itos, ft_itos, alpha=0.25, has_null_token=True, vocab_mode="base")
    assert out.shape == (4, 1)
    assert torch.allclose(out[0], torch.tensor([2.0]))
    assert torch.allclose(out[1], torch.tensor([3.0]))
    assert torch.allclose(out[2], torch.tensor([4.0]))
    # Crucial: null_token row 3 blends base[3]=100 with ft[5]=200 -> 125 (NOT ft[3]=999!).
    assert torch.allclose(out[3], torch.tensor([125.0]))

    # Planner embedding (no null token)
    p_base = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
    p_ft = torch.tensor([[5.0], [6.0], [7.0], [99.0], [88.0]], dtype=torch.float32)
    p_out = blend_embedding_matrix(p_base, p_ft, base_itos, ft_itos, alpha=0.5, has_null_token=False, vocab_mode="base")
    assert p_out.shape == (3, 1)
    assert torch.allclose(p_out, torch.tensor([[3.0], [4.0], [5.0]]))


def test_blend_state_dicts_and_checkpoints_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    base_itos = ["a", "c"]
    ft_itos = ["a", "c", "č"]

    base_e = {
        "ec.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [50.0, 60.0]], dtype=torch.float16),
        "ep.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [50.0, 60.0]], dtype=torch.float16),
        "en.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [50.0, 60.0]], dtype=torch.float16),
        "head.weight": torch.tensor([[2.0, 4.0]], dtype=torch.float16),
        "enc.proj.weight": torch.zeros((2, 2), dtype=torch.float16),  # unused, must be filtered
    }
    ft_e = {
        "ec.weight": torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [70.0, 80.0]], dtype=torch.float16),
        "ep.weight": torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [70.0, 80.0]], dtype=torch.float16),
        "en.weight": torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [70.0, 80.0]], dtype=torch.float16),
        "head.weight": torch.tensor([[6.0, 8.0]], dtype=torch.float16),
    }
    base_p = {"emb.weight": torch.tensor([[1.0, 1.0], [2.0, 2.0]]), "lin.weight": torch.tensor([[10.0]])}
    ft_p = {"emb.weight": torch.tensor([[3.0, 3.0], [4.0, 4.0], [8.0, 8.0]]), "lin.weight": torch.tensor([[20.0]])}

    base_text_path = tmp_path / "base_text.pt"
    base_plan_path = tmp_path / "base_plan.pt"
    ft_ckpt_path = tmp_path / "ft.pt"
    out_path = tmp_path / "blended.pt"
    torch.save({"e": base_e, "itos": base_itos}, str(base_text_path))
    torch.save({"m": base_p, "itos": base_itos}, str(base_plan_path))
    torch.save({"e": ft_e, "itos": ft_itos, "planner": ft_p, "step": 1000}, str(ft_ckpt_path))

    res = blend_checkpoints(
        ft_ckpt_path,
        0.5,
        base_text_path=base_text_path,
        base_planner_path=base_plan_path,
        vocab_mode="base",
        out_path=out_path,
    )
    assert out_path.is_file()
    loaded = torch.load(str(out_path), map_location="cpu", weights_only=True)
    assert loaded["itos"] == base_itos
    assert "enc.proj.weight" not in loaded["e"]
    assert torch.allclose(loaded["e"]["head.weight"].float(), torch.tensor([[4.0, 6.0]]))
    assert torch.allclose(loaded["e"]["ec.weight"][-1].float(), torch.tensor([60.0, 70.0]))
    assert loaded["planner"]["emb.weight"].shape == (2, 2)
    assert torch.allclose(loaded["planner"]["lin.weight"].float(), torch.tensor([[15.0]]))
    assert res["blend_alpha"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="alpha"):
        blend_state_dicts(base_e, ft_e, base_itos, ft_itos, alpha=1.5)


# ---------------------------------------------------------------------------
# 2. Geometric style metrics
# ---------------------------------------------------------------------------


def test_measure_line_geometry_slant_aspect_spacing_and_invariance() -> None:
    upright = _make_word_strokes(n_words=3, slant_deg=0.0, char_w=10.0, char_h=20.0, word_gap=18.0)
    right = _make_word_strokes(n_words=3, slant_deg=18.0, char_w=10.0, char_h=20.0, word_gap=18.0)
    left = _make_word_strokes(n_words=3, slant_deg=-14.0, char_w=10.0, char_h=20.0, word_gap=18.0)

    g_up = measure_line_geometry(upright, text="abcd efgh ijkl")
    g_rt = measure_line_geometry(right, text="abcd efgh ijkl")
    g_lt = measure_line_geometry(left, text="abcd efgh ijkl")

    assert abs(g_up.slant_deg) < 2.0
    assert 14.0 < g_rt.slant_deg < 22.0
    assert -18.0 < g_lt.slant_deg < -10.0

    # Uniform scale + translation invariance
    scaled = [s * 7.5 + np.array([123.0, -45.0], dtype=np.float32) for s in right]
    g_scaled = measure_line_geometry(scaled, text="abcd efgh ijkl")
    assert g_scaled.slant_deg == pytest.approx(g_rt.slant_deg, abs=0.05)
    assert g_scaled.letter_aspect == pytest.approx(g_rt.letter_aspect, abs=1e-3)
    assert g_scaled.word_spacing == pytest.approx(g_rt.word_spacing, abs=1e-3)

    # Wider word gap increases word_spacing; wider letters decrease letter_aspect
    wide_gap = _make_word_strokes(n_words=3, char_w=10.0, char_h=20.0, word_gap=36.0)
    wide_char = _make_word_strokes(n_words=3, char_w=20.0, char_h=20.0, word_gap=18.0)
    assert measure_line_geometry(wide_gap, text="abcd efgh ijkl").word_spacing > g_up.word_spacing
    assert measure_line_geometry(wide_char, text="abcd efgh ijkl").letter_aspect < g_up.letter_aspect

    mean_g = summarize_geometries([g_up, g_rt])
    assert mean_g.slant_deg == pytest.approx((g_up.slant_deg + g_rt.slant_deg) / 2.0, abs=0.02)


# ---------------------------------------------------------------------------
# 3. Selection rule & comparison sheet rendering
# ---------------------------------------------------------------------------


def test_select_blend_alpha_and_pick_best_attempt() -> None:
    rows = [
        BlendAlphaResult(alpha=0.0, cer_best4=0.008, cer_best2=0.015, cer_raw_best4=0.008, ref_cos_best4=0.56),
        BlendAlphaResult(alpha=0.25, cer_best4=0.022, cer_best2=0.035, cer_raw_best4=0.022, ref_cos_best4=0.64),
        BlendAlphaResult(alpha=0.50, cer_best4=0.048, cer_best2=0.071, cer_raw_best4=0.048, ref_cos_best4=0.72),
        BlendAlphaResult(alpha=0.75, cer_best4=0.110, cer_best2=0.145, cer_raw_best4=0.110, ref_cos_best4=0.76),
        BlendAlphaResult(alpha=1.0, cer_best4=0.205, cer_best2=0.250, cer_raw_best4=0.205, ref_cos_best4=0.78),
    ]
    chosen, met = select_blend_alpha(rows, max_cer=0.05)
    assert met is True
    assert chosen.alpha == pytest.approx(0.50)

    chosen_strict, met_strict = select_blend_alpha(rows, max_cer=0.03)
    assert met_strict is True
    assert chosen_strict.alpha == pytest.approx(0.25)

    chosen_fb, met_fb = select_blend_alpha(rows, max_cer=0.001)
    assert met_fb is False
    assert chosen_fb.alpha == pytest.approx(0.0)

    # pick_best_attempt picks highest cos within CER_SLACK=0.02
    assert pick_best_attempt([0.04, 0.05, 0.09], [0.55, 0.80, 0.99]) == 1


def test_render_comparison_sheet_png_and_pdf(tmp_path: Path) -> None:
    sents = ["Prva rečenica č ć š ž đ.", "Druga rečenica 123."]
    st = _make_word_strokes(n_words=3)
    cols = [
        ("Stvarni redak", [ComparisonCell(strokes=st, note="doc:p01-001"), ComparisonCell(strokes=None)]),
        ("Bez treniranja", [ComparisonCell(strokes=st, cer=0.01, cos=0.58), ComparisonCell(strokes=st, cer=0.02, cos=0.55)]),
        ("Odabrana", [ComparisonCell(strokes=st, cer=0.03, vision_cer=0.05, cos=0.71), ComparisonCell(strokes=st, cer=0.04, cos=0.69)]),
    ]
    png_path = tmp_path / "usporedba.png"
    pdf_path = tmp_path / "usporedba.pdf"
    p_png, p_pdf = render_comparison_sheet(sents, cols, out_png=png_path, out_pdf=pdf_path)
    assert p_png == png_path and png_path.read_bytes()[:4] == b"\x89PNG"
    assert p_pdf == pdf_path and pdf_path.read_bytes()[:5] == b"%PDF-"


def test_load_locked_test_lines_only_reads_test_pages(tmp_path: Path) -> None:
    biljeske = tmp_path / "biljeske"
    doc_dir = biljeske / "demo"
    doc_dir.mkdir(parents=True)
    split_json = biljeske / "statistika_i_podjela.json"
    split_json.write_text(
        json.dumps({"test_split": {"demo": {"test_pages": [{"page": 5}]}}}),
        encoding="utf-8",
    )

    # Create a wide prose-like line with >= 120 points on page 5 (test) and page 1 (train).
    strokes = []
    for k in range(10):
        xs = np.linspace(k * 20.0, k * 20.0 + 14.0, 20, dtype=np.float32)
        ys = np.sin(np.linspace(0, 6.28, 20, dtype=np.float32)) * 8.0 + 10.0
        strokes.append(np.stack([xs, ys], axis=1).tolist())

    (doc_dir / "retci.json").write_text(
        json.dumps(
            {
                "lines": [
                    {"id": "p01-001", "page": 1, "strokes": strokes},
                    {"id": "p05-001", "page": 5, "strokes": strokes},
                    {"id": "p05-002", "page": 5, "strokes": strokes},
                ]
            }
        ),
        encoding="utf-8",
    )
    selected, transcribed = load_locked_test_lines(split_json, biljeske, max_lines=10)
    assert transcribed == 0
    assert [ln.page for ln in selected] == [5, 5]
    assert {ln.id for ln in selected} == {"demo:p05-001", "demo:p05-002"}


# ---------------------------------------------------------------------------
# 4. `deepcursive learn` preparation, Kaggle staging, blend save & CLI
# ---------------------------------------------------------------------------


def test_learn_requires_transcriptions_and_does_not_fabricate(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(6, with_text=False))

    with pytest.raises(LearnError, match="transcriptions|second reader"):
        prepare_learn_dataset([lines_file], "ana")

    code = cli_main(["learn", str(lines_file), "--name", "ana", "--where", "kaggle"])
    assert code == 2
    err = capsys.readouterr().err.lower()
    assert "transcrip" in err or "second reader" in err


def test_learn_kaggle_staging_is_private_and_does_not_run_without_flag(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))
    bundle_dir = tmp_path / "kaggle-bundle"

    code = cli_main(
        [
            "learn",
            str(lines_file),
            "--name",
            "ana",
            "--where",
            "kaggle",
            "--kaggle-user",
            "alice",
            "--kaggle-out",
            str(bundle_dir),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "kaggle datasets create" in out
    assert "kaggle kernels push" in out

    ds_meta = json.loads((bundle_dir / "dataset" / "dataset-metadata.json").read_text(encoding="utf-8"))
    kn_meta = json.loads((bundle_dir / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    script = (bundle_dir / "kernel" / "train_learn.py").read_text(encoding="utf-8")
    assert ds_meta["isPrivate"] is True
    assert kn_meta["is_private"] is True
    assert kn_meta["enable_gpu"] is True
    assert ("2e-05" in script or "2e-5" in script) and "'0.4'" in script and "'1000'" in script
    assert (bundle_dir / "dataset" / "lines.jsonl").is_file()
    assert (bundle_dir / "dataset" / "holdout_ids.json").is_file()


def test_select_and_save_blended_style_with_fake_backend(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(15, with_text=True))
    prepared = prepare_learn_dataset([lines_file], "ana-learn", holdout_count=3)
    assert len(prepared.holdout_lines) == 3
    assert len(prepared.train_lines) == 12

    fake_ckpt = tmp_path / "ckpt_step01000.pt"
    fake_ckpt.write_bytes(b"fake-ckpt")

    class _AlphaFakeBackend(FakeTextBackend):
        def __init__(self, alpha: float) -> None:
            super().__init__()
            self._alpha = alpha

        def generate(self, text, ref_deltas, ref_text="", *, attempts=4, seed=0):
            base = super().generate(text, ref_deltas, ref_text=ref_text, attempts=attempts, seed=seed)
            # Simulate CER rising with alpha and cos rising with alpha:
            # alpha=0 -> CER 0.01; 0.25 -> 0.025; 0.50 -> 0.04; 0.75 -> 0.09; 1.0 -> 0.18
            cer_map = {0.0: 0.01, 0.25: 0.025, 0.5: 0.04, 0.75: 0.09, 1.0: 0.18}
            cer = cer_map.get(self._alpha, self._alpha * 0.2)
            cos = 0.55 + 0.25 * self._alpha
            return RawGeneration(
                deltas=base.deltas,
                rendered_text=base.rendered_text,
                durations=base.durations,
                cer=cer,
                cos=cos,
                attempt_cers=[cer] * attempts,
                attempt_cos=[cos] * attempts,
            )

    def _fake_blend(src: Path | str, alpha: float, dst: Path) -> None:
        dst.write_text(f"blended@{alpha:.2f}", encoding="utf-8")

    style, rows, chosen, met = select_and_save_blended_style(
        prepared,
        "ana-learn",
        fake_ckpt,
        alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
        max_cer=0.05,
        attempts=4,
        overwrite=True,
        backend_factory=lambda a, _p: _AlphaFakeBackend(a),
        blend_fn=_fake_blend,
    )
    assert met is True
    assert chosen.alpha == pytest.approx(0.5)
    assert len(rows) == 5

    loaded = load_text_style("ana-learn")
    assert loaded.name == "ana-learn"
    assert loaded.checkpoint is not None and loaded.checkpoint.is_file()
    assert loaded.checkpoint.read_text(encoding="utf-8") == "blended@0.50"
    meta = json.loads((loaded.path / "text_style.json").read_text(encoding="utf-8"))
    assert meta["blend"]["alpha"] == pytest.approx(0.5)
    assert meta["blend"]["threshold_met"] is True


def test_select_holdout_lines_explicit_and_auto() -> None:
    lines = _make_sample_lines(10, with_text=True)
    tr, hl = select_holdout_lines(lines, holdout_ids=["doc:p02-001", "doc:p07-001"])
    assert [ln.id for ln in hl] == ["doc:p02-001", "doc:p07-001"]
    assert len(tr) == 8

    tr2, hl2 = select_holdout_lines(lines, holdout_count=2)
    assert len(hl2) == 2
    assert len(tr2) == 8


def test_evaluate_backend_on_sentences_with_fake_backend() -> None:
    style = TextStyle(name="fake", ref_lines=_make_sample_lines(1, with_text=True))
    ev = evaluate_backend_on_sentences(
        FakeTextBackend(),
        style,
        ["Pozdrav iz Zagreba 2026.", "Četvrtak, šuma, žaba, đak."],
        attempts=4,
        use_vision=False,
    )
    assert len(ev["per_line"]) == 2
    assert ev["mean_cer_best4"] == pytest.approx(0.0)
    assert isinstance(ev["mean_geometry"], LineGeometry)


# ---------------------------------------------------------------------------
# 5. Overwrite safety, atomic style persistence, and CLI edge cases
# ---------------------------------------------------------------------------


def _install_existing_style(tmp_path: Path, name: str, ckpt_bytes: bytes = b"original-ckpt-bytes") -> Path:
    src_ckpt = tmp_path / f"{name}_orig_ckpt.pt"
    src_ckpt.write_bytes(ckpt_bytes)
    style = save_text_style(
        name=name,
        ref_lines=_make_sample_lines(2, with_text=True),
        stage_checkpoint=src_ckpt,
        extra_meta={"blend": {"alpha": 0.25, "threshold_met": True}},
        overwrite=True,
    )
    assert style.path is not None
    return style.path


def test_learn_local_respects_force_before_training_and_isolates_run_dir(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import deepcursive.textmodel.learn as learn_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))

    orig_ckpt = b"precious-existing-weights"
    style_path = _install_existing_style(tmp_path, "ana-local", ckpt_bytes=orig_ckpt)
    orig_meta = (style_path / "text_style.json").read_bytes()

    # Without --force: must fail BEFORE finetune_scrawler runs and leave style untouched.
    def _must_not_train(*args, **kwargs):
        raise AssertionError("finetune_scrawler must not be called when style exists without --force")

    monkeypatch.setattr(learn_mod, "finetune_scrawler", _must_not_train)
    code = cli_main(["learn", str(lines_file), "--name", "ana-local", "--where", "local"])
    assert code == 2
    err = capsys.readouterr().err.lower()
    assert "already exists" in err and "--force" in err
    assert (style_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (style_path / "text_style.json").read_bytes() == orig_meta
    assert not (style_path / "raw_finetune").exists()

    # With --force: training output must be outside style_dir and update_style=False;
    # if training fails, the existing style remains byte-identical.
    seen_calls: list[dict[str, object]] = []

    def _failing_train(*args, **kwargs):
        seen_calls.append(dict(kwargs))
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "text_ckpt.pt").write_bytes(b"partial-run")
        raise RuntimeError("simulated mid-training crash")

    monkeypatch.setattr(learn_mod, "finetune_scrawler", _failing_train)
    code_fail = cli_main(["learn", str(lines_file), "--name", "ana-local", "--where", "local", "--force"])
    assert code_fail == 1
    assert len(seen_calls) == 1
    assert seen_calls[0]["update_style"] is False
    assert style_path.resolve() not in Path(seen_calls[0]["output_dir"]).resolve().parents
    assert Path(seen_calls[0]["output_dir"]).resolve() != style_path.resolve()
    assert (style_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (style_path / "text_style.json").read_bytes() == orig_meta

    # With --force and successful training: select_and_save_blended_style receives overwrite=True.
    trained_ckpt = tmp_path / "data" / "learn-runs" / "ana-local" / "text_ckpt.pt"

    def _ok_train(*args, **kwargs):
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = out_dir / "text_ckpt.pt"
        ckpt.write_bytes(b"fresh-raw-ckpt")
        return {"checkpoint": str(ckpt)}

    received_overwrite: list[bool] = []

    def _fake_select(prepared, name, checkpoint, **kwargs):
        received_overwrite.append(bool(kwargs["overwrite"]))
        row = BlendAlphaResult(alpha=0.5, cer_best4=0.02, cer_best2=0.03, cer_raw_best4=0.02, ref_cos_best4=0.7)
        return TextStyle(name=name, ref_lines=prepared.ref_lines, path=style_path), [row], row, True

    monkeypatch.setattr(learn_mod, "finetune_scrawler", _ok_train)
    monkeypatch.setattr(learn_mod, "select_and_save_blended_style", _fake_select)
    code_ok = cli_main(["learn", str(lines_file), "--name", "ana-local", "--where", "local", "--force"])
    assert code_ok == 0
    assert received_overwrite == [True]
    assert trained_ckpt.is_file()


def test_select_and_save_blended_style_preserves_existing_ckpt_without_force(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))
    prepared = prepare_learn_dataset([lines_file], "ana-keep", holdout_count=2)

    orig_ckpt = b"original-blended-weights-v1"
    style_path = _install_existing_style(tmp_path, "ana-keep", ckpt_bytes=orig_ckpt)
    orig_meta = (style_path / "text_style.json").read_bytes()

    ft_ckpt = tmp_path / "ft_new.pt"
    ft_ckpt.write_bytes(b"new-ft-weights")
    blend_calls = 0

    def _counting_blend(src: Path | str, alpha: float, dst: Path) -> None:
        nonlocal blend_calls
        blend_calls += 1
        dst.write_bytes(b"SHOULD-NEVER-BE-WRITTEN")

    with pytest.raises(TextStyleError, match="already exists"):
        select_and_save_blended_style(
            prepared,
            "ana-keep",
            ft_ckpt,
            alphas=(0.0, 0.5),
            overwrite=False,
            backend_factory=lambda _a, _p: FakeTextBackend(),
            blend_fn=_counting_blend,
        )
    assert blend_calls == 0
    assert (style_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (style_path / "text_style.json").read_bytes() == orig_meta

    # Same check through `deepcursive learn --checkpoint` CLI without --force.
    code = cli_main(["learn", str(lines_file), "--name", "ana-keep", "--checkpoint", str(ft_ckpt)])
    assert code == 2
    assert "already exists" in capsys.readouterr().err.lower()
    assert (style_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (style_path / "text_style.json").read_bytes() == orig_meta


def test_save_text_style_atomic_rollback_on_commit_failure(tmp_path: Path, monkeypatch) -> None:
    import os
    import deepcursive.textmodel.style_store as store_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    orig_ckpt = b"stable-old-checkpoint"
    style_path = _install_existing_style(tmp_path, "ana-atomic", ckpt_bytes=orig_ckpt)
    orig_meta = (style_path / "text_style.json").read_bytes()

    new_ckpt = tmp_path / "new_ckpt.pt"
    new_ckpt.write_bytes(b"corrupting-new-checkpoint")

    real_replace = os.replace

    def _fail_on_meta_replace(src, dst):
        if Path(dst).name == "text_style.json" and Path(dst).parent == style_path:
            raise OSError("simulated disk error committing text_style.json")
        return real_replace(src, dst)

    monkeypatch.setattr(store_mod.os, "replace", _fail_on_meta_replace)
    with pytest.raises(OSError, match="simulated disk error"):
        save_text_style(
            name="ana-atomic",
            ref_lines=_make_sample_lines(3, with_text=True),
            stage_checkpoint=new_ckpt,
            extra_meta={"blend": {"alpha": 0.75, "threshold_met": True}},
            overwrite=True,
        )

    # Both checkpoint and metadata must roll back to the exact original bytes.
    assert (style_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (style_path / "text_style.json").read_bytes() == orig_meta
    leftover_tmps = [p for p in style_path.parent.iterdir() if ".tmp-" in p.name]
    assert leftover_tmps == []

    # For a brand-new style, a write failure must not leave a half-written style directory.
    monkeypatch.setattr(store_mod.os, "replace", real_replace)
    missing_ckpt = tmp_path / "does_not_exist.pt"
    with pytest.raises(TextStyleError, match="staged checkpoint not found"):
        save_text_style(
            name="ana-never-created",
            ref_lines=_make_sample_lines(2, with_text=True),
            stage_checkpoint=missing_ckpt,
            overwrite=False,
        )
    assert not (style_path.parent / "ana-never-created").exists()


def test_blend_script_checks_overwrite_before_sweep(tmp_path: Path, monkeypatch, capsys) -> None:
    import importlib.util

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    _install_existing_style(tmp_path, "base-style", ckpt_bytes=b"base-ckpt")
    orig_ckpt = b"protected-target-ckpt"
    target_path = _install_existing_style(tmp_path, "target-style", ckpt_bytes=orig_ckpt)
    orig_meta = (target_path / "text_style.json").read_bytes()

    ft_ckpt = tmp_path / "ft.pt"
    ft_ckpt.write_bytes(b"ft-bytes")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "blend_text_model.py"
    spec = importlib.util.spec_from_file_location("blend_text_model_under_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("sweep must not run when --save-style already exists without --force")

    monkeypatch.setattr(mod, "blend_checkpoints", _must_not_run)
    monkeypatch.setattr(mod, "ScrawlerBackend", _must_not_run)

    code = mod.main(
        [
            "--checkpoint",
            str(ft_ckpt),
            "--style",
            "base-style",
            "--save-style",
            "target-style",
        ]
    )
    assert code == 2
    assert "already exists" in capsys.readouterr().err.lower()
    assert (target_path / "text_ckpt.pt").read_bytes() == orig_ckpt
    assert (target_path / "text_style.json").read_bytes() == orig_meta


def test_learn_kaggle_run_validates_user_and_code_dataset(tmp_path: Path, monkeypatch, capsys) -> None:
    import deepcursive.textmodel.learn as learn_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(10, with_text=True))

    def _must_not_subproc(*args, **kwargs):
        raise AssertionError("subprocess.run must not be invoked when Kaggle prerequisites are missing")

    monkeypatch.setattr(learn_mod.subprocess, "run", _must_not_subproc)

    # Default placeholder user with --run -> rejected with exit code 2.
    code_user = cli_main(["learn", str(lines_file), "--name", "ana", "--where", "kaggle", "--run"])
    assert code_user == 2
    assert "--kaggle-user" in capsys.readouterr().err

    # Valid user but missing --kaggle-code-dataset with --run -> rejected with exit code 2.
    code_ds = cli_main(
        [
            "learn",
            str(lines_file),
            "--name",
            "ana",
            "--where",
            "kaggle",
            "--kaggle-user",
            "alice",
            "--run",
        ]
    )
    assert code_ds == 2
    assert "--kaggle-code-dataset" in capsys.readouterr().err


def test_learn_kaggle_forwards_all_lines_and_kinds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(10, with_text=True))
    bundle_dir = tmp_path / "kaggle-bundle-filters"

    code = cli_main(
        [
            "learn",
            str(lines_file),
            "--name",
            "ana-filt",
            "--where",
            "kaggle",
            "--kaggle-user",
            "alice",
            "--kaggle-out",
            str(bundle_dir),
            "--all-lines",
            "--kinds",
            "prose",
            "code",
        ]
    )
    assert code == 0
    script = (bundle_dir / "kernel" / "train_learn.py").read_text(encoding="utf-8")
    assert "'--kinds', 'prose', 'code', '--all-lines'" in script
    manifest = json.loads((bundle_dir / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["filter"] == {"kinds": ["prose", "code"], "all_lines": True}


def test_learn_fallback_returns_exit_code_3_and_warns(tmp_path: Path, monkeypatch, capsys) -> None:
    import deepcursive.textmodel.learn as learn_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))
    ft_ckpt = tmp_path / "ft_fb.pt"
    ft_ckpt.write_bytes(b"ft")

    def _fake_select_fallback(prepared, name, checkpoint, **kwargs):
        row0 = BlendAlphaResult(alpha=0.0, cer_best4=0.12, cer_best2=0.15, cer_raw_best4=0.12, ref_cos_best4=0.55)
        row1 = BlendAlphaResult(alpha=0.5, cer_best4=0.25, cer_best2=0.30, cer_raw_best4=0.25, ref_cos_best4=0.70)
        style = save_text_style(name=name, ref_lines=prepared.ref_lines, overwrite=kwargs.get("overwrite", False))
        return style, [row0, row1], row0, False

    monkeypatch.setattr(learn_mod, "select_and_save_blended_style", _fake_select_fallback)
    code = cli_main(
        [
            "learn",
            str(lines_file),
            "--name",
            "ana-fb",
            "--checkpoint",
            str(ft_ckpt),
            "--max-cer",
            "0.05",
        ]
    )
    assert code == EXIT_CODE_FALLBACK == 3
    err = capsys.readouterr().err.lower()
    assert "warning:" in err
    assert "alpha=0.00" in err


def test_select_holdout_lines_warns_on_unmatched_ids(capsys) -> None:
    lines = _make_sample_lines(10, with_text=True)

    # Partial miss: reports the missing ID while keeping the matched one.
    tr, hl = select_holdout_lines(lines, holdout_ids=["doc:p02-001", "doc:p99-999"])
    assert [ln.id for ln in hl] == ["doc:p02-001"]
    assert len(tr) == 9
    err = capsys.readouterr().err
    assert "warning:" in err and "doc:p99-999" in err

    # Total miss: reports missing ID and fallback to automatic selection.
    tr2, hl2 = select_holdout_lines(lines, holdout_ids=["typo:p99-999"], holdout_count=2)
    assert len(hl2) == 2 and len(tr2) == 8
    err2 = capsys.readouterr().err
    assert "typo:p99-999" in err2 and "automatic holdout selection" in err2


# ---------------------------------------------------------------------------
# 6. Integration with main: render --style NAME --text-engine model, alignment, blend script
# ---------------------------------------------------------------------------


def test_learned_style_renders_with_style_flag_and_text_engine_model(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import deepcursive.cli as cli_mod
    import deepcursive.textmodel.engine as eng_mod

    data_root = tmp_path / "data"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))
    prepared = prepare_learn_dataset([lines_file], "ana-learned", holdout_count=2)

    ft_ckpt = tmp_path / "ft_ckpt.pt"
    ft_ckpt.write_bytes(b"ft-weights")

    def _fake_blend(_src: Path | str, alpha: float, dst: Path) -> None:
        dst.write_text(f"blended@{alpha:.2f}", encoding="utf-8")

    style, _rows, chosen, met = select_and_save_blended_style(
        prepared,
        "ana-learned",
        ft_ckpt,
        alphas=(0.0, 0.5),
        max_cer=0.05,
        attempts=2,
        overwrite=True,
        backend_factory=lambda _a, _p: FakeTextBackend(),
        blend_fn=_fake_blend,
    )
    assert met is True
    assert chosen.alpha == pytest.approx(0.5)
    assert style.path is not None
    expected_ckpt = style.path / "text_ckpt.pt"
    assert expected_ckpt.is_file()
    assert not (style.path / "bank.npz").exists()

    seen_ckpts: list[Path | None] = []

    def _fake_scrawler(**kwargs):
        ckpt = kwargs.get("checkpoint")
        seen_ckpts.append(Path(ckpt) if ckpt is not None else None)
        return FakeTextBackend()

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", _fake_scrawler)

    doc_path = tmp_path / "notes.md"
    doc_path.write_text("# Bilješke\n\nKratka rečenica za probu s formulom $x + y = 1$.\n", encoding="utf-8")
    out_pdf = tmp_path / "notes.pdf"

    # Works via `deepcursive render --style ana-learned --text-engine model` (even without MathWriting bank).
    code = cli_main(
        [
            "render",
            str(doc_path),
            "-o",
            str(out_pdf),
            "--style",
            "ana-learned",
            "--text-engine",
            "model",
            "--text-device",
            "cpu",
            "--second-reader",
            "off",
        ]
    )
    assert code == 0
    assert out_pdf.is_file() and out_pdf.read_bytes().startswith(b"%PDF-")
    assert seen_ckpts == [expected_ckpt]
    err_render = capsys.readouterr().err
    assert err_render.count("has no symbol pack") == 1
    assert "'ana-learned'" in err_render and "generic bank" in err_render

    # Also works via the standalone `render` entry point.
    out_pdf2 = tmp_path / "notes2.pdf"
    code2 = cli_mod.render_main(
        [
            str(doc_path),
            "-o",
            str(out_pdf2),
            "--style",
            "ana-learned",
            "--text-engine",
            "model",
            "--text-device",
            "cpu",
            "--second-reader",
            "off",
        ]
    )
    assert code2 == 0
    assert out_pdf2.is_file() and out_pdf2.read_bytes().startswith(b"%PDF-")
    assert seen_ckpts == [expected_ckpt, expected_ckpt]

    # Without --text-engine model (default glyphs) and without --glyph-source scrawler,
    # a text-only style still reports missing symbol pack.
    capsys.readouterr()
    code_glyphs = cli_main(["render", str(doc_path), "-o", str(tmp_path / "fail.pdf"), "--style", "ana-learned"])
    assert code_glyphs == 2
    assert "not found" in capsys.readouterr().err.lower()


def test_learn_defaults_to_scrawler_alignment_and_forwards_override(tmp_path: Path, monkeypatch) -> None:
    import deepcursive.textmodel.learn as learn_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(10, with_text=True))

    # 1. Kaggle bundle defaults to --alignment scrawler and forwards --alignment ctc.
    b_default = tmp_path / "k-default"
    assert cli_main(["learn", str(lines_file), "--name", "aln-def", "--where", "kaggle", "--kaggle-out", str(b_default)]) == 0
    manifest_def = json.loads((b_default / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    script_def = (b_default / "kernel" / "train_learn.py").read_text(encoding="utf-8")
    assert manifest_def["recipe"]["alignment"] == "scrawler"
    assert '"--alignment", \'scrawler\'' in script_def

    b_ctc = tmp_path / "k-ctc"
    assert (
        cli_main(
            [
                "learn",
                str(lines_file),
                "--name",
                "aln-ctc",
                "--where",
                "kaggle",
                "--kaggle-out",
                str(b_ctc),
                "--alignment",
                "ctc",
            ]
        )
        == 0
    )
    manifest_ctc = json.loads((b_ctc / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    script_ctc = (b_ctc / "kernel" / "train_learn.py").read_text(encoding="utf-8")
    assert manifest_ctc["recipe"]["alignment"] == "ctc"
    assert '"--alignment", \'ctc\'' in script_ctc

    # 2. Local training passes alignment='scrawler' by default into FinetuneConfig.
    seen_cfgs: list[object] = []

    def _capture_train(_lines, cfg, **kwargs):
        seen_cfgs.append(cfg)
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = out_dir / "text_ckpt.pt"
        ckpt.write_bytes(b"ckpt")
        return {"checkpoint": str(ckpt)}

    monkeypatch.setattr(learn_mod, "finetune_scrawler", _capture_train)
    assert cli_main(["learn", str(lines_file), "--name", "aln-local", "--where", "local", "--skip-blend"]) == 0
    assert len(seen_cfgs) == 1
    assert getattr(seen_cfgs[0], "alignment") == "scrawler"


def test_blend_script_saves_renderable_style_and_cuda_device_resolution(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    import deepcursive.textmodel.engine as eng_mod
    from deepcursive.textmodel.backend import resolve_text_device

    data_root = tmp_path / "data"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    _install_existing_style(tmp_path, "base-blend", ckpt_bytes=b"base-ckpt")

    ft_ckpt = tmp_path / "ft_blend.pt"
    ft_ckpt.write_bytes(b"ft-bytes")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "blend_text_model.py"
    spec = importlib.util.spec_from_file_location("blend_text_model_e2e_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _fake_blend(_ckpt, alpha, *, scrawler_dir=None, vocab_mode="base", out_path=None):
        assert out_path is not None
        Path(out_path).write_text(f"script-blend@{alpha:.2f}", encoding="utf-8")
        return {"blend_alpha": alpha}

    monkeypatch.setattr(mod, "blend_checkpoints", _fake_blend)
    monkeypatch.setattr(mod, "ScrawlerBackend", lambda **_kw: FakeTextBackend())

    out_json = tmp_path / "blend_report.json"
    code = mod.main(
        [
            "--checkpoint",
            str(ft_ckpt),
            "--style",
            "base-blend",
            "--alphas",
            "0.0",
            "0.5",
            "--attempts",
            "2",
            "--save-style",
            "blended-out",
            "--out-json",
            str(out_json),
        ]
    )
    assert code == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["selected_alpha"] == pytest.approx(0.5)

    # Saved style from blend_text_model.py works directly with `render --style blended-out --text-engine model`.
    seen_ckpts: list[Path | None] = []
    monkeypatch.setattr(
        eng_mod,
        "ScrawlerBackend",
        lambda **kw: (seen_ckpts.append(Path(kw["checkpoint"]) if kw.get("checkpoint") else None) or FakeTextBackend()),
    )
    doc_path = tmp_path / "doc.md"
    doc_path.write_text("Test stila iz skripte blend.\n", encoding="utf-8")
    out_pdf = tmp_path / "doc.pdf"
    assert (
        cli_main(
            [
                "render",
                str(doc_path),
                "-o",
                str(out_pdf),
                "--style",
                "blended-out",
                "--text-engine",
                "model",
                "--text-device",
                "cpu",
                "--second-reader",
                "off",
            ]
        )
        == 0
    )
    assert out_pdf.read_bytes().startswith(b"%PDF-")
    assert seen_ckpts == [data_root / "styles" / "blended-out" / "text_ckpt.pt"]

    # resolve_text_device("cuda") is accepted instead of raising ValueError.
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_text_device("cuda") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_text_device("cuda")


# ---------------------------------------------------------------------------
# 7. Review nits: stale files on --force, checkpoint containment, warnings, raw run
# ---------------------------------------------------------------------------


def test_force_replace_removes_stale_diacritics_and_unused_checkpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"w")
    mark = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    first = save_text_style(
        "stale-x",
        _make_sample_lines(2),
        diacritic_marks={"č": [mark]},
        stage_checkpoint=ckpt,
    )
    assert first.path is not None
    assert (first.path / "diacritics.json").is_file()
    assert load_text_style("stale-x").diacritic_marks != {}

    with pytest.raises(TextStyleError):
        save_text_style("stale-x", _make_sample_lines(2))
    assert (first.path / "diacritics.json").is_file()

    save_text_style("stale-x", _make_sample_lines(2), overwrite=True)
    again = load_text_style("stale-x")
    assert again.diacritic_marks == {}
    assert again.checkpoint is None
    assert not (first.path / "diacritics.json").exists()
    assert not (first.path / "text_ckpt.pt").exists()


def test_force_replace_failure_restores_stale_files(tmp_path: Path, monkeypatch) -> None:
    import os as os_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    mark = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    first = save_text_style("stale-y", _make_sample_lines(2), diacritic_marks={"č": [mark]})
    assert first.path is not None
    before = (first.path / "diacritics.json").read_bytes()

    real_replace = os_mod.replace

    def _boom(src, dst):
        if str(dst).endswith("text_style.json"):
            raise OSError("boom")
        return real_replace(src, dst)

    monkeypatch.setattr("deepcursive.textmodel.style_store.os.replace", _boom)
    with pytest.raises(OSError):
        save_text_style("stale-y", _make_sample_lines(2), overwrite=True)
    monkeypatch.undo()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    assert (first.path / "diacritics.json").read_bytes() == before
    assert load_text_style("stale-y").diacritic_marks != {}


def test_load_text_style_rejects_checkpoint_outside_style_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    outside = tmp_path / "elsewhere.pt"
    outside.write_bytes(b"x")
    style = save_text_style("ck-x", _make_sample_lines(2))
    assert style.path is not None
    meta_path = style.path / "text_style.json"
    for bad in (str(outside), "../../elsewhere.pt"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["checkpoint"] = bad
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(TextStyleError, match="outside the style directory"):
            load_text_style("ck-x")
    meta["checkpoint"] = "text_ckpt.pt"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert load_text_style("ck-x").checkpoint == style.path / "text_ckpt.pt"


def test_text_only_style_warns_once_about_generic_bank(tmp_path: Path, monkeypatch) -> None:
    from deepcursive.styles import load_style

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    save_text_style("only-text", _make_sample_lines(2))
    msgs: list[str] = []
    load_style("only-text", warn=msgs.append, allow_text_only=True)
    hits = [m for m in msgs if "no symbol pack" in m]
    assert len(hits) == 1
    assert "only-text" in hits[0] and "generic bank" in hits[0]


def test_learn_skip_blend_protects_previous_raw_run(tmp_path: Path, monkeypatch, capsys) -> None:
    import deepcursive.textmodel.learn as learn_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    lines_file = tmp_path / "lines.jsonl"
    write_lines_jsonl(lines_file, _make_sample_lines(12, with_text=True))
    run_dir = tmp_path / "data" / "learn-runs" / "raw-x"
    run_dir.mkdir(parents=True)
    (run_dir / "text_ckpt.pt").write_bytes(b"precious")

    calls: list[int] = []

    def _train(_lines, cfg, **kwargs):
        calls.append(1)
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "text_ckpt.pt").write_bytes(b"new")
        return {"checkpoint": str(out / "text_ckpt.pt")}

    monkeypatch.setattr(learn_mod, "finetune_scrawler", _train)
    args = ["learn", str(lines_file), "--name", "raw-x", "--where", "local", "--skip-blend"]
    assert cli_main(args) == 2
    err = capsys.readouterr().err
    assert "already exists" in err and "--force" in err
    assert calls == []
    assert (run_dir / "text_ckpt.pt").read_bytes() == b"precious"

    assert cli_main([*args, "--force"]) == 0
    assert calls == [1]
    assert (run_dir / "text_ckpt.pt").read_bytes() == b"new"
