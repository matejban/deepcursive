"""Training loop: exact resume from last.pt, permanent snapshots, LR schedule."""

import json
from pathlib import Path
from dataclasses import replace

import pytest
import torch

from deepcursive.model import progress
from deepcursive.model.inkcode import InkCodec
from deepcursive.model.train import TrainConfig, load_checkpoint_model, lr_at, train

N_STEPS = 44
STOP_AT = 27


def tiny_config(prepared_dir, run_dir, preset: str, **overrides) -> TrainConfig:
    config = TrainConfig(
        prepared_dir=str(prepared_dir),
        run_dir=str(run_dir),
        run_name="test",
        preset=preset,
        dropout=0.2,  # high enough that a wrong RNG state would change the weights
        input_noise=0.3,  # draws from the RNG too: resume must restore it
        synthetic_fraction=0.4,
        max_tokens=120,
        max_batch=4,
        warmup_steps=3,
        total_steps=N_STEPS,
        eval_every=20,
        checkpoint_every=8,
        snapshot_every=15,
        val_samples=3,
        device="cpu",
        amp="off",
        seed=1,
        preview_formulas=["x^{2}"],
    )
    return replace(config, **overrides)


def final_weights(run_dir):
    return torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)


def metrics_without_timing(run_dir) -> list[dict]:
    drop = {"hours", "tokens_per_s"}
    return [{k: v for k, v in r.items() if k not in drop} for r in progress.read_metrics(run_dir)]


@pytest.fixture(scope="module")
def runs(prepared_dir, tmp_path_factory):
    """Run A: N steps in one go. Run B: STOP_AT steps, stop, resume to N, then resume again."""
    from .conftest import TINY_PRESET
    from deepcursive.model import net

    net.PRESETS["tiny"] = TINY_PRESET
    try:
        silent = lambda *_: None  # noqa: E731
        a_dir, b_dir = tmp_path_factory.mktemp("run_a"), tmp_path_factory.mktemp("run_b")
        summary_a = train(tiny_config(prepared_dir, a_dir, "tiny"), log=silent)
        summary_b1 = train(tiny_config(prepared_dir, b_dir, "tiny", stop_after_steps=STOP_AT), log=silent)
        b_after_stop = final_weights(b_dir)
        summary_b2 = train(tiny_config(prepared_dir, b_dir, "tiny"), log=silent)
        last_bytes = (b_dir / "last.pt").read_bytes()
        metrics_bytes = (b_dir / "metrics.jsonl").read_bytes()
        summary_b3 = train(tiny_config(prepared_dir, b_dir, "tiny"), log=silent)
        yield {
            "a_dir": a_dir,
            "b_dir": b_dir,
            "summaries": (summary_a, summary_b1, summary_b2, summary_b3),
            "b_after_stop": b_after_stop,
            "last_bytes": last_bytes,
            "metrics_bytes": metrics_bytes,
        }
    finally:
        net.PRESETS.pop("tiny", None)


def test_stop_after_steps_stops_cleanly(runs):
    _, b1, _, _ = runs["summaries"]
    assert b1["stop_reason"] == "step limit"
    assert b1["step"] == STOP_AT
    assert runs["b_after_stop"]["state"]["step"] == STOP_AT
    assert "rng_state" in runs["b_after_stop"]


def test_resumed_run_matches_uninterrupted_run(runs):
    a, _, b2, _ = runs["summaries"]
    assert a["stop_reason"] == b2["stop_reason"] == "finished"
    for key in ("step", "epoch", "batch_in_epoch"):
        assert a[key] == b2[key], key
    assert a["step"] == N_STEPS
    assert a["epoch"] >= 1  # the run crosses an epoch boundary
    assert a["best_val_loss"] == pytest.approx(b2["best_val_loss"], abs=1e-6)
    weights_a, weights_b = final_weights(runs["a_dir"])["model"], final_weights(runs["b_dir"])["model"]
    assert weights_a.keys() == weights_b.keys()
    for name in weights_a:
        assert torch.allclose(weights_a[name], weights_b[name], atol=1e-6), name


def test_resumed_metrics_are_consistent(runs):
    metrics_a, metrics_b = metrics_without_timing(runs["a_dir"]), metrics_without_timing(runs["b_dir"])
    assert [r["step"] for r in metrics_a] == [20, 40, N_STEPS]
    assert metrics_a[1]["train_loss"] is not None  # needs losses from before the stop
    for r in metrics_a:
        assert r["val_loss_step"] > 0 and r["val_loss_jump"] > 0
    assert len(metrics_a) == len(metrics_b)
    for ra, rb in zip(metrics_a, metrics_b):
        assert ra.keys() == rb.keys()
        for key in ra:
            if isinstance(ra[key], float):
                assert ra[key] == pytest.approx(rb[key], abs=1e-5), (ra["step"], key)
            else:
                assert ra[key] == rb[key], (ra["step"], key)


def test_resuming_a_finished_run_is_a_no_op(runs):
    *_, b2, b3 = runs["summaries"]
    assert b3["stop_reason"] == "already finished"
    assert b3["step"] == b2["step"] == N_STEPS
    assert (runs["b_dir"] / "last.pt").read_bytes() == runs["last_bytes"]
    assert (runs["b_dir"] / "metrics.jsonl").read_bytes() == runs["metrics_bytes"]


def test_permanent_snapshots(runs):
    for run_dir in (runs["a_dir"], runs["b_dir"]):
        snapshots = sorted(p.name for p in (run_dir / "snapshots").iterdir())
        assert snapshots == ["step_000015.pt", "step_000030.pt"]
    snapshot = torch.load(runs["b_dir"] / "snapshots" / "step_000015.pt", map_location="cpu", weights_only=False)
    best = torch.load(runs["b_dir"] / "best.pt", map_location="cpu", weights_only=False)
    assert snapshot.keys() == best.keys()
    assert "optimizer" not in snapshot and "rng_state" not in snapshot
    assert snapshot["state"]["step"] == 15
    # the snapshot taken before the stop survived the resume unchanged and is loadable
    model, codec, vocab, _ = load_checkpoint_model(runs["b_dir"] / "snapshots" / "step_000015.pt")
    assert codec.vocab_size == InkCodec().vocab_size and len(vocab) > 4
    assert not model.training


def test_config_json_written_once(runs):
    config = json.loads((runs["b_dir"] / "config.json").read_text(encoding="utf-8"))
    assert config["augment"] is True and config["input_noise"] == 0.3 and config["neighbor_smoothing"] == 0.1
    assert config["stop_after_steps"] == STOP_AT  # from the first invocation
    assert config["snapshot_every"] == 15


# ---- lr schedule ---------------------------------------------------------------
def test_lr_schedule():
    config = TrainConfig(prepared_dir="", run_dir="", lr=1e-3, warmup_steps=100, total_steps=1000, min_lr_ratio=0.05)
    warmup = [lr_at(s, config) for s in range(100)]
    increments = [b - a for a, b in zip(warmup, warmup[1:])]
    assert all(d == pytest.approx(1e-3 / 100) for d in increments)  # linear
    assert warmup[0] == pytest.approx(1e-3 / 100)
    assert lr_at(99, config) == pytest.approx(1e-3)
    assert lr_at(100, config) == pytest.approx(1e-3)  # peak
    assert max(lr_at(s, config) for s in range(2000)) == pytest.approx(1e-3)
    decay = [lr_at(s, config) for s in range(100, 1001)]
    assert all(b <= a for a, b in zip(decay, decay[1:]))  # monotone cosine decay
    for step in (1000, 1001, 5000):
        assert lr_at(step, config) == pytest.approx(1e-3 * 0.05)  # floor


# ---- validation loss ---------------------------------------------------------------
def test_validation_loss_is_plain_cross_entropy_split_by_kind(prepared_dir):
    import contextlib

    import numpy as np

    from deepcursive.model.data import TokenSet, collate, load_meta
    from deepcursive.model.net import InkTransformer, ModelConfig
    from deepcursive.model.train import validation_loss

    codec, vocab, _ = load_meta(prepared_dir)
    torch.manual_seed(0)
    model = InkTransformer(
        ModelConfig(ink_vocab=codec.vocab_size, latex_vocab=len(vocab), d_model=32, n_heads=2, enc_layers=1, dec_layers=1),
        codec,
    )
    valid = TokenSet.load(prepared_dir, ("valid",))
    indices = np.arange(len(valid))
    got = validation_loss(model, valid, indices, "cpu", contextlib.nullcontext, max_tokens=50)  # several batches
    assert model.training  # restored
    model.eval()
    batch = {k: torch.from_numpy(v) for k, v in collate([valid.get(i) for i in indices]).items()}
    with torch.no_grad():
        logits = model(batch["latex"], batch["source"], batch["ink"])
    targets = batch["ink"][:, 1:]
    nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, ignore_index=0, reduction="none")
    kinds = torch.from_numpy(codec.token_kinds())[targets]
    assert got["all"] == pytest.approx(float(nll[targets != 0].mean()), abs=1e-5)
    assert got["step"] == pytest.approx(float(nll[kinds == 1].mean()), abs=1e-5)
    assert got["jump"] == pytest.approx(float(nll[kinds >= 2].mean()), abs=1e-5)


# ---- crash safety of last.pt ---------------------------------------------------------
@pytest.fixture
def tiny_preset():
    from .conftest import TINY_PRESET
    from deepcursive.model import net

    net.PRESETS["tiny"] = TINY_PRESET
    yield "tiny"
    net.PRESETS.pop("tiny", None)


def _fail_on_loss_call(monkeypatch, call: int, action):
    """Make the ``call``-th training loss (1-based) run ``action(loss)`` instead."""
    from deepcursive.model.net import InkTransformer

    original = InkTransformer.loss
    calls = {"n": 0}

    def patched(self, *args, **kwargs):
        calls["n"] += 1
        loss = original(self, *args, **kwargs)
        return action(loss) if calls["n"] == call else loss

    monkeypatch.setattr(InkTransformer, "loss", patched)


def _assert_healthy(checkpoint, step: int):
    assert checkpoint["state"]["step"] == step
    for name, tensor in checkpoint["model"].items():
        assert torch.isfinite(tensor).all(), name


@pytest.mark.parametrize("bad_step", [13, 20])  # 20: also the step at which losses are sampled
def test_nan_loss_never_overwrites_a_healthy_last_pt(prepared_dir, tmp_path, tiny_preset, monkeypatch, bad_step):
    _fail_on_loss_call(monkeypatch, bad_step, lambda loss: loss * float("nan"))
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, checkpoint_every=8, eval_every=100, snapshot_every=0)
    with pytest.raises(FloatingPointError):
        train(config, log=lambda *_: None)
    _assert_healthy(final_weights(tmp_path), step=8 * ((bad_step - 1) // 8))


def test_exception_mid_step_keeps_the_last_checkpoint(prepared_dir, tmp_path, tiny_preset, monkeypatch):
    def boom(loss):
        raise RuntimeError("simulated failure inside a step")

    _fail_on_loss_call(monkeypatch, 13, boom)
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, checkpoint_every=8, eval_every=100, snapshot_every=0)
    with pytest.raises(RuntimeError, match="simulated"):
        train(config, log=lambda *_: None)
    _assert_healthy(final_weights(tmp_path), step=8)


def test_keyboard_interrupt_mid_step_keeps_the_last_checkpoint(prepared_dir, tmp_path, tiny_preset, monkeypatch):
    def interrupt(loss):
        raise KeyboardInterrupt

    _fail_on_loss_call(monkeypatch, 13, interrupt)
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, checkpoint_every=8, eval_every=100, snapshot_every=0)
    summary = train(config, log=lambda *_: None)
    assert summary["stop_reason"] == "interrupted"
    # before the optimizer step the weights are untouched: the 12 finished steps are kept
    _assert_healthy(final_weights(tmp_path), step=12)


def test_keyboard_interrupt_inside_the_optimizer_step_keeps_the_last_checkpoint(
    prepared_dir, tmp_path, tiny_preset, monkeypatch
):
    original, calls = torch.optim.AdamW.step, {"n": 0}

    def step(self, *args, **kwargs):
        calls["n"] += 1
        result = original(self, *args, **kwargs)  # weights already changed ...
        if calls["n"] == 13:
            raise KeyboardInterrupt  # ... but state["step"] not yet
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, checkpoint_every=8, eval_every=100, snapshot_every=0)
    summary = train(config, log=lambda *_: None)
    assert summary["stop_reason"] == "interrupted"
    _assert_healthy(final_weights(tmp_path), step=8)


def test_sigint_finishes_the_current_step_then_saves(prepared_dir, tmp_path, tiny_preset, monkeypatch):
    import os
    import signal

    def send_sigint(loss):
        os.kill(os.getpid(), signal.SIGINT)
        return loss

    _fail_on_loss_call(monkeypatch, 13, send_sigint)
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, checkpoint_every=8, eval_every=100, snapshot_every=0)
    summary = train(config, log=lambda *_: None)
    assert summary["stop_reason"] == "interrupted"
    assert summary["step"] == 13
    _assert_healthy(final_weights(tmp_path), step=13)
    # the default handler is back
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# ---- resume must not silently change the experiment ------------------------------------
@pytest.fixture
def stopped_run(prepared_dir, tmp_path, tiny_preset):
    config = tiny_config(prepared_dir, tmp_path, tiny_preset, stop_after_steps=4, snapshot_every=0)
    assert train(config, log=lambda *_: None)["step"] == 4
    return config


@pytest.mark.parametrize(
    "change, field",
    [
        ({"use_synthetic": False}, "use_synthetic"),
        ({"augment": False}, "augment"),
        ({"synthetic_fraction": 0.5}, "synthetic_fraction"),
        ({"seed": 2}, "seed"),
        ({"warmup_steps": 500}, "warmup_steps"),
        ({"dropout": 0.0}, "dropout"),
        ({"neighbor_smoothing": 0.0}, "neighbor_smoothing"),
        ({"preset": "s"}, "preset"),
    ],
)
def test_resume_rejects_a_changed_experiment(stopped_run, change, field):
    before = (Path(stopped_run.run_dir) / "last.pt").read_bytes()
    with pytest.raises(ValueError, match=field):
        train(replace(stopped_run, stop_after_steps=None, **change), log=lambda *_: None)
    assert (Path(stopped_run.run_dir) / "last.pt").read_bytes() == before


def test_resume_rejects_different_prepared_data(stopped_run, fake_mathwriting, tmp_path_factory):
    from deepcursive.model.data import prepare_all

    other = tmp_path_factory.mktemp("prepared_other")
    prepare_all(other, root=fake_mathwriting, max_ink_tokens=300)  # same vocabulary and codec, other filter
    with pytest.raises(ValueError, match="data_identity"):
        train(replace(stopped_run, prepared_dir=str(other)), log=lambda *_: None)


def test_resume_accepts_operational_changes(stopped_run):
    messages = []
    summary = train(
        replace(
            stopped_run,
            stop_after_steps=None,
            total_steps=N_STEPS + 6,
            max_hours=5.0,
            eval_every=25,
            checkpoint_every=5,
            checkpoint_minutes=1.0,
            snapshot_every=7,
            notify=False,
            notes_path=None,
            preview_formulas=["a+b", "x^{2}"],
            sample_temperature=0.5,
            max_tokens=100,  # allowed with a warning (recovery after a memory stop)
        ),
        log=messages.append,
    )
    assert summary["stop_reason"] == "finished" and summary["step"] == N_STEPS + 6
    assert any("changed batch shape" in m and "max_tokens" in m for m in messages)


def test_resume_mismatches_skips_fields_an_older_checkpoint_lacks():
    from deepcursive.model.train import resume_mismatches

    current = {
        "train_config": {"seed": 1, "input_noise": 0.0},
        "model_config": {"d_model": 32, "n_sources": 2},
        "codec": {"step": 0.05},
        "latex_vocab": ["<pad>"],
        "data_identity": {"train_rows": 10},
    }
    old = {"train_config": {"seed": 1}, "model_config": {"d_model": 32}, "codec": {"step": 0.05}, "latex_vocab": ["<pad>"]}
    assert resume_mismatches(old, current) == ([], [])
    errors, _ = resume_mismatches({**old, "model_config": {"d_model": 64}}, current)
    assert errors == ["model_config: d_model 64 -> 32"]


def test_train_warns_about_unknown_preview_tokens(prepared_dir, tmp_path, tiny_preset):
    messages = []
    config = tiny_config(
        prepared_dir, tmp_path, tiny_preset, preview_formulas=[r"\lim_{n}x", "x^{2}"], stop_after_steps=1
    )
    train(config, log=messages.append)
    warnings = [m for m in messages if "preview formula" in m]
    assert len(warnings) == 1 and "\\\\lim" in warnings[0]
