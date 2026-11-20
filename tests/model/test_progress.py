"""Progress artefacts: preview sheets, metrics mirror into the notes, notifications."""

import subprocess

import numpy as np
import pytest
from PIL import Image

from deepcursive.model import progress


def strokes():
    t = np.linspace(0, 1, 20)
    return [np.stack([t, t**2], axis=1), np.array([[1.5, 0.0], [1.5, 1.0]])]


def test_preview_sheet_size():
    labels = ["x^{2}", "a+b", "c"]
    sheet = progress.preview_sheet(labels, [strokes(), [], strokes()], title="t", row_height=100, width=800)
    assert isinstance(sheet, Image.Image) and sheet.mode == "L"
    assert sheet.size == (800, 34 + 3 * (100 + 22) + 8)
    assert np.asarray(sheet).min() < 128  # something was drawn
    untitled = progress.preview_sheet(labels[:1], [strokes()], row_height=50, width=300)
    assert untitled.size == (300, 50 + 22 + 8)


def make_run(run_dir, steps):
    (run_dir / "progress").mkdir(parents=True)
    for step in steps:
        progress.preview_sheet(["x"], [strokes()], width=200, row_height=40).save(
            run_dir / "progress" / f"step_{step:06d}.png"
        )
        progress.append_metrics(
            run_dir, {"step": step, "hours": step / 100, "train_loss": 2.0, "val_loss": 1.5, "best_val_loss": 1.5}
        )


def test_mirror_to_notes_is_idempotent_and_keeps_other_text(tmp_path):
    run_dir, note, attachments = tmp_path / "run", tmp_path / "notes" / "napredak.md", tmp_path / "att"
    make_run(run_dir, [500, 1000])
    note.parent.mkdir()
    note.write_text("# Moja bilješka\n\nTekst prije.\n", encoding="utf-8")

    assert progress.mirror_to_notes(run_dir, note, attachments, "r1") == 2
    first = note.read_bytes()
    assert progress.mirror_to_notes(run_dir, note, attachments, "r1") == 2
    assert note.read_bytes() == first  # idempotent

    text = first.decode("utf-8")
    assert text.startswith("# Moja bilješka\n\nTekst prije.\n")
    assert "<!-- run:r1:begin -->" in text and "<!-- run:r1:end -->" in text
    assert "![[dc-r1-step_000500.png]]" in text and "![[dc-r1-step_001000.png]]" in text
    for step in (500, 1000):
        copied = attachments / f"dc-r1-step_{step:06d}.png"
        assert copied.read_bytes() == (run_dir / "progress" / f"step_{step:06d}.png").read_bytes()

    # text after the block, and another run's block, survive an update
    note.write_text(text + "\nTekst poslije.\n", encoding="utf-8")
    make_run(tmp_path / "run2", [100])
    progress.mirror_to_notes(tmp_path / "run2", note, attachments, "r2")
    extra = run_dir / "progress" / "step_001500.png"
    progress.preview_sheet(["x"], [strokes()], width=200, row_height=40).save(extra)
    progress.append_metrics(run_dir, {"step": 1500, "val_loss": 1.2})
    progress.mirror_to_notes(run_dir, note, attachments, "r1")
    updated = note.read_text(encoding="utf-8")
    assert updated.startswith("# Moja bilješka\n\nTekst prije.\n")
    assert "Tekst poslije." in updated
    assert updated.count("<!-- run:r1:begin -->") == 1 and "<!-- run:r2:begin -->" in updated
    assert "![[dc-r1-step_001500.png]]" in updated and "![[dc-r2-step_000100.png]]" in updated


def test_mirror_creates_missing_note(tmp_path):
    make_run(tmp_path / "run", [10])
    note = tmp_path / "a" / "b.md"
    progress.mirror_to_notes(tmp_path / "run", note, tmp_path / "att", "x")
    assert note.read_text(encoding="utf-8").startswith("---\n")


def test_notify_never_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("no osascript")

    monkeypatch.setattr(progress.subprocess, "run", broken)
    monkeypatch.setattr(progress.platform, "system", lambda: "Darwin")
    assert progress.notify("t", "m") is False

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("osascript", 10)

    monkeypatch.setattr(progress.subprocess, "run", timeout)
    assert progress.notify("t", 'quote " and \\ backslash') is False
    monkeypatch.setattr(progress.platform, "system", lambda: "Linux")
    assert progress.notify("t", "m") is False


# ---- preview formulas must be in the training vocabulary ---------------------------------
def _prepared_vocab():
    """The LaTeX vocabulary prepare_data built (LatexVocab.build over the train
    splits' normalized labels), read from the prepared data's meta.json."""
    import json

    from deepcursive.model.latex_tokens import LatexVocab
    from deepcursive.paths import data_dir

    meta = data_dir() / "prepared" / "v2" / "meta.json"
    if not meta.exists():
        pytest.skip(f"{meta} not found (run scripts/prepare_data.py)")
    return LatexVocab(json.loads(meta.read_text(encoding="utf-8"))["latex_vocab"])


@pytest.mark.data
@pytest.mark.parametrize("formula", progress.PREVIEW_FORMULAS)
def test_preview_formulas_have_no_unknown_tokens(formula):
    vocab = _prepared_vocab()
    assert vocab.unknown_tokens(formula) == []
    assert 1 not in vocab.encode(formula)  # no <unk> id reaches the model


def test_preview_formulas_use_mathwriting_function_names():
    """MathWriting writes lim, log, sin, ... as plain letters; ``\\lim`` would be <unk>."""
    from deepcursive.model.latex_tokens import tokenize

    for formula in progress.PREVIEW_FORMULAS:
        for name in ("lim", "log", "ln", "sin", "cos", "tan", "exp", "max", "min", "det"):
            assert "\\" + name not in tokenize(formula), (formula, name)
