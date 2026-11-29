"""Unit tests for deepcursive.eval.text_judges and scripts/eval_text_judge.py.

All tests run strictly without real OCR/VLM weights, without venv-reader, and
without any dataset under DEEPCURSIVE_DATA.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
from PIL import Image
import pytest

from deepcursive.eval.text_judges import (
    AppleVisionTextJudge,
    DualReaderResult,
    EasyOCRTextJudge,
    FakeTextJudge,
    QwenVLTextJudge,
    TextJudge,
    TextJudgeError,
    TrOCRTextJudge,
    build_text_judge,
    default_reader_python,
    evaluate_dual_reader,
    normalize_for_cer,
    reader_env_available,
    text_cer,
)


def _blank_img(width: int = 80, height: int = 32) -> Image.Image:
    return Image.new("L", (width, height), 255)


def _load_eval_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_text_judge.py"
    spec = importlib.util.spec_from_file_location("eval_text_judge_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fake_text_judge_protocol_and_modes():
    # Single string response
    j_str = FakeTextJudge("čćšžđ")
    assert isinstance(j_str, TextJudge)
    assert j_str.read([]) == []
    assert j_str.read([_blank_img(), _blank_img()]) == ["čćšžđ", "čćšžđ"]
    assert j_str.call_sizes == [0, 2]

    # Sequential list responses + exhaustion error
    with FakeTextJudge(["prvi", "drugi"], name="seq") as j_seq:
        assert j_seq.name == "seq"
        assert j_seq.read([_blank_img()]) == ["prvi"]
        assert j_seq.read([_blank_img()]) == ["drugi"]
        with pytest.raises(TextJudgeError, match="exhausted"):
            j_seq.read([_blank_img()])

    # Callable response
    j_fn = FakeTextJudge(lambda im: f"w={im.width}")
    assert j_fn.read([_blank_img(40, 20), _blank_img(90, 20)]) == ["w=40", "w=90"]

    # Type check on non-Image inputs
    with pytest.raises(TypeError, match="PIL.Image.Image"):
        j_str.read(["not-an-image"])  # type: ignore[list-item]


def test_default_reader_python_and_availability(monkeypatch, tmp_path):
    fake_py = tmp_path / "venv-reader" / "bin" / "python"
    monkeypatch.setenv("DEEPCURSIVE_READER_PYTHON", str(fake_py))
    assert default_reader_python() == fake_py
    assert not reader_env_available()

    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    assert reader_env_available()
    assert reader_env_available(fake_py)


def test_optional_dependency_missing_gives_clear_error(monkeypatch, tmp_path):
    missing_py = tmp_path / "no-such-venv" / "bin" / "python"
    img = _blank_img()

    for judge in [
        QwenVLTextJudge(python_executable=missing_py),
        TrOCRTextJudge(python_executable=missing_py),
        EasyOCRTextJudge(python_executable=missing_py),
    ]:
        with pytest.raises(TextJudgeError, match="venv-reader"):
            judge.read([img])

    # AppleVisionTextJudge when pyobjc Vision is unavailable and venv-reader is missing
    monkeypatch.setattr("deepcursive.eval.text_judges._import_apple_vision", lambda: None)
    monkeypatch.setattr(sys, "platform", "darwin")
    av = AppleVisionTextJudge(python_executable=missing_py)
    with pytest.raises(TextJudgeError, match="pyobjc-framework-Vision"):
        av.read([img])

    # Non-macOS platform error
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(TextJudgeError, match="only supported on macOS"):
        av.read([img])


def test_subprocess_text_judge_roundtrip_with_fake_worker(tmp_path):
    worker = tmp_path / "mini_worker.py"
    worker.write_text(
        textwrap.dedent(
            """\
            import json, sys
            print(json.dumps({"event": "ready", "backend": "fake-sub", "device": "cpu", "pid": 1}), flush=True)
            for line in sys.stdin:
                req = json.loads(line)
                if req.get("cmd") == "close":
                    break
                preds = [f"ok:{i}" for i in range(len(req["paths"]))]
                print(json.dumps({"id": req["id"], "ok": True, "predictions": preds, "rss_mb": 12.5}), flush=True)
            """
        ),
        encoding="utf-8",
    )
    cmd = [sys.executable, str(worker)]
    with QwenVLTextJudge(command=cmd, batch_size=2) as judge:
        assert isinstance(judge, TextJudge)
        out = judge.read([_blank_img(), _blank_img(), _blank_img()])
        assert out == ["ok:0", "ok:1", "ok:0"]
        assert judge.peak_rss_mb == 12.5


def test_build_text_judge_factory():
    assert isinstance(build_text_judge("fake", responses="x"), FakeTextJudge)
    assert isinstance(build_text_judge("qwen3vl"), QwenVLTextJudge)
    assert isinstance(build_text_judge("apple-vision"), AppleVisionTextJudge)
    assert isinstance(build_text_judge("trocr"), TrOCRTextJudge)
    assert isinstance(build_text_judge("easyocr"), EasyOCRTextJudge)
    with pytest.raises(ValueError, match="Unknown text judge"):
        build_text_judge("nonexistent")
    with pytest.raises(ValueError, match="mode must be"):
        QwenVLTextJudge(mode="invalid")
    with pytest.raises(ValueError, match="mode must be"):
        EasyOCRTextJudge(mode="invalid")


def test_text_cer_and_dual_reader_decision():
    assert normalize_for_cer("– prljavo  čitanje ", fold_diacritics=False) == "- prljavo čitanje"
    assert normalize_for_cer("– prljavo  čitanje ", fold_diacritics=True) == "- prljavo citanje"
    assert text_cer("- prljavo čitanje", "– prljavo čitanje", fold_diacritics=False) == 0.0
    assert text_cer("- prljavo čitanje", "- prljavo citanje", fold_diacritics=True) == 0.0
    assert text_cer("- prljavo čitanje", "- prljavo citanje", fold_diacritics=False) > 0.0

    # Both pass
    res_ok = evaluate_dual_reader(
        "- prljavo čitanje",
        "- prljavo citanje",
        "– prljavo čitanje",
        primary_max_cer=0.06,
        secondary_max_cer=0.05,
    )
    assert res_ok == DualReaderResult(True, 0.0, 0.0, "both_passed")

    # Secondary catches a diacritic/typo error that primary missed
    res_sec = evaluate_dual_reader(
        "moguće je podjeliti",
        "moguce je podjeliti",
        "moguće je podxxxxx",
        primary_max_cer=0.06,
        secondary_max_cer=0.05,
    )
    assert not res_sec.accepted
    assert res_sec.reason == "secondary_failed"

    # Primary fails even if secondary passes
    res_pri = evaluate_dual_reader(
        "kvadratna forma",
        "kvadxxxx forma",
        "kvadratna forma",
        primary_max_cer=0.06,
        secondary_max_cer=0.05,
    )
    assert not res_pri.accepted
    assert res_pri.reason == "primary_failed"


def test_eval_text_judge_script_helpers_without_dataset(tmp_path):
    mod = _load_eval_script()
    stroke = [[[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]]]
    records = [
        {"id": "l1", "text": "prljavo čitanje", "strokes": stroke, "scrawler_pred": "prljavo citanje"},
        {"id": "l2", "text": "kvadratna forma", "strokes": stroke, "scrawler_pred": "kvadxxxx forma"},
    ]
    judge = FakeTextJudge(["prljavo čitanje", "kvadratna forma"])
    res = mod.evaluate_lines_dataset(
        judge,
        records,
        raster_configs={"h96_thin": mod.RASTER_GRID["h96_thin"]},
    )
    assert res["best_raster"] == "h96_thin"
    m = res["by_raster"]["h96_thin"]
    assert m["cer_raw"] == 0.0
    assert m["cer_fold"] == 0.0
    assert m["exact_raw"] == 2
    assert m["complementarity_005"]["both_ok"] == 1
    assert m["complementarity_005"]["only_secondary"] == 1

    # Dataset C helper + confusion grouping
    c_items = [
        {
            "id": "b#0",
            "label": "b",
            "is_target": True,
            "carrier_latex": "2 b + 1",
            "word_text": "aba",
            "isolated_strokes": stroke,
            "carrier_strokes": stroke,
            "word_strokes": stroke,
        }
    ]
    c_judge = FakeTextJudge(["6", "26+1", "ава"])
    c_res = mod.evaluate_glyph_dataset(c_judge, c_items, raster_cfg=mod.RASTER_GRID["h96_thin"])
    assert c_res["target_confusions"]["b"] == {
        "isolated": ["6"],
        "carrier": ["26+1"],
        "word": ["ава"],
    }

    # CLI end-to-end with FakeTextJudge on synthetic cached datasets
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "dataset_a.json").write_text(json.dumps(records), encoding="utf-8")
    (ds_dir / "dataset_b.json").write_text(json.dumps(records), encoding="utf-8")
    (ds_dir / "dataset_c.json").write_text(json.dumps({"meta": {}, "items": c_items}), encoding="utf-8")
    out_json = tmp_path / "report.json"
    rc = mod.main(
        [
            "--readers",
            "fake",
            "--sets",
            "A",
            "B",
            "C",
            "--rasters",
            "h96_thin",
            "--dataset-dir",
            str(ds_dir),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "fake" in payload["readers"]
    assert "A" in payload["readers"]["fake"]
    assert "B" in payload["readers"]["fake"]
    assert "C" in payload["readers"]["fake"]
