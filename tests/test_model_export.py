"""Published model exports (``model.safetensors`` + ``config.json``) load like training checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from deepcursive.model.inkcode import InkCodec  # noqa: E402
from deepcursive.model.latex_tokens import SPECIALS, LatexVocab  # noqa: E402
from deepcursive.model.net import InkTransformer, ModelConfig  # noqa: E402
from deepcursive.model.train import load_checkpoint_model, sample_formulas  # noqa: E402


def _tiny(tmp_path: Path) -> tuple[Path, Path]:
    codec = InkCodec()
    vocab = LatexVocab(list(SPECIALS) + list("abx12+=^_{}"))
    cfg = ModelConfig(
        ink_vocab=codec.vocab_size, latex_vocab=len(vocab), d_model=32, n_heads=2,
        enc_layers=1, dec_layers=1, ff_mult=2, dropout=0.0, max_latex_len=16,
    )
    torch.manual_seed(0)
    net = InkTransformer(cfg, codec).eval()
    meta = {"model_config": cfg.to_dict(), "codec": codec.to_config(), "latex_vocab": vocab.tokens}
    ckpt = tmp_path / "last.pt"
    torch.save({"model": net.state_dict(), **meta}, ckpt)
    export = tmp_path / "export"
    export.mkdir()
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(export / "model.safetensors"))
    (export / "config.json").write_text(json.dumps(meta), encoding="utf-8")
    return ckpt, export


@pytest.mark.parametrize("form", ["file", "dir"])
def test_safetensors_export_samples_identically(tmp_path: Path, form: str):
    ckpt, export = _tiny(tmp_path)
    target = export / "model.safetensors" if form == "file" else export
    a = load_checkpoint_model(ckpt)
    b = load_checkpoint_model(target)
    assert b[2].tokens == a[2].tokens
    ia = sample_formulas(a[0], a[1], a[2], ["x+1"], seed=0, max_len=40)
    ib = sample_formulas(b[0], b[1], b[2], ["x+1"], seed=0, max_len=40)
    assert len(ia[0]) == len(ib[0])
    assert all(np.array_equal(p, q) for p, q in zip(ia[0], ib[0]))


def test_safetensors_export_without_config_fails(tmp_path: Path):
    _, export = _tiny(tmp_path)
    (export / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_checkpoint_model(export / "model.safetensors")
