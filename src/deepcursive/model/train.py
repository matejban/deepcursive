"""Training loop for the formula model: resumable, time-boxed, self-reporting.

The same function runs locally (MPS, under nohup) and on Colab (CUDA, with
the run directory on Google Drive). A run can be stopped at any time and
continued with the same command: everything needed is in ``last.pt``.
"""

from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import memory, progress
from .data import HUMAN, BatchSampler, TokenSet, collate, load_meta
from .inkcode import InkCodec
from .latex_tokens import LatexVocab
from .net import InkTransformer, ModelConfig, preset


@dataclass
class TrainConfig:
    prepared_dir: str
    run_dir: str
    run_name: str = "run"
    preset: str = "s"
    dropout: float = 0.1
    use_synthetic: bool = True
    augment: bool = True  # use the stored augmented variants of human train inks (one version per epoch)
    synthetic_fraction: float | None = 0.4  # share of synthetic samples per epoch
    max_tokens: int = 16384  # padded ink tokens per batch
    max_batch: int = 256
    max_attention: int | None = None  # rows * longest**2 per batch (None = no limit)
    neighbor_smoothing: float = 0.1  # training target mass on neighbouring bins (validation stays plain CE)
    input_noise: float = 0.0  # probability of replacing an input step by an adjacent direction
    lr: float = 4e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 1000
    total_steps: int = 60000
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    eval_every: int = 1000
    checkpoint_every: int = 500
    checkpoint_minutes: float = 10.0
    val_samples: int = 2000
    max_hours: float | None = None  # stop cleanly after this long (Colab blocks)
    stop_after_steps: int | None = None  # stop cleanly after this many steps in this invocation
    snapshot_every: int = 5000  # permanent inference snapshots in snapshots/ (0 = off)
    max_memory_gb: float | None = None  # stop cleanly above this (None = device default, 0 = off)
    empty_cache_every: int = 1  # MPS: return cached blocks to the OS every N steps (0 = never)
    device: str = "auto"
    amp: str = "auto"  # auto | on | off
    seed: int = 0
    sample_temperature: float = 0.7
    notify: bool = False
    notes_path: str | None = None  # Markdown note mirrored after each evaluation
    notes_attachments: str | None = None
    preview_formulas: list[str] = field(default_factory=lambda: list(progress.PREVIEW_FORMULAS))


# Resuming from last.pt: these TrainConfig fields may differ from the stored
# run (paths, stopping, intervals, device, reporting). Batch-shape fields may
# differ too (lowering --max-tokens is how a run recovers from a memory
# stop), with a warning: the rest of that epoch is then batched differently.
# Every other field must match, or the run would silently continue as a
# different experiment.
RESUME_CHANGEABLE = frozenset(
    {
        "prepared_dir", "run_dir", "run_name", "total_steps", "max_hours", "stop_after_steps",
        "eval_every", "checkpoint_every", "checkpoint_minutes", "snapshot_every", "max_memory_gb",
        "empty_cache_every", "device", "amp", "sample_temperature", "notify", "notes_path",
        "notes_attachments", "preview_formulas",
    }
)
RESUME_BATCH_SHAPE = frozenset({"max_tokens", "max_batch", "max_attention"})


def data_identity(meta: dict, data: TokenSet, valid: TokenSet) -> dict:
    """What identifies the prepared data a run trains on, independent of its path
    (``meta["epochs"]`` is left out: benchmarks refresh it)."""
    keys = ("counts", "augment", "max_ink_tokens", "max_latex_tokens")
    return {**{key: meta.get(key) for key in keys}, "train_rows": len(data), "valid_inks": len(valid)}


def resume_mismatches(checkpoint: dict, current: dict) -> tuple[list[str], list[str]]:
    """Compare a loaded ``last.pt`` with the current run. ``current`` holds
    ``train_config``, ``model_config``, ``codec``, ``latex_vocab`` and
    ``data_identity``. Returns ``(errors, warnings)``. Keys missing from an
    older checkpoint (written before a field existed) are not checked."""
    errors, warnings = [], []
    if "latex_vocab" in checkpoint and checkpoint["latex_vocab"] != current["latex_vocab"]:
        errors.append(
            f"latex_vocab: {len(checkpoint['latex_vocab'])} tokens in last.pt, {len(current['latex_vocab'])} now"
            " (or a different order)"
        )
    for key in ("model_config", "codec", "data_identity"):
        stored = checkpoint.get(key) or {}
        diff = sorted(k for k in stored if stored[k] != current[key].get(k))
        if diff:
            errors.append(f"{key}: " + ", ".join(f"{k} {stored[k]!r} -> {current[key].get(k)!r}" for k in diff))
    stored = checkpoint.get("train_config", {})
    for key, value in current["train_config"].items():
        if key in RESUME_CHANGEABLE or key not in stored or stored[key] == value:
            continue
        message = f"{key}: {stored[key]!r} -> {value!r}"
        (warnings if key in RESUME_BATCH_SHAPE else errors).append(message)
    return errors, warnings


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_max_memory_gb(value: float | None, device: torch.device) -> float | None:
    """``None`` -> the device default, ``0`` -> no ceiling."""
    if value is None:
        return memory.default_max_memory_gb(device)
    return value if value > 0 else None


def lr_at(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    span = max(1, config.total_steps - config.warmup_steps)
    t = min(1.0, (step - config.warmup_steps) / span)
    floor = config.lr * config.min_lr_ratio
    return floor + 0.5 * (config.lr - floor) * (1 + math.cos(math.pi * t))


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def _set_rng_state(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    elif device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def _to_device(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(value).to(device) for key, value in batch.items()}


def load_checkpoint_model(path: Path, device: torch.device | str = "cpu") -> tuple[InkTransformer, InkCodec, LatexVocab, dict]:
    """Build a model from a checkpoint for inference.

    ``path`` is a training checkpoint (``last.pt`` / ``best.pt``), or a published
    export: ``model.safetensors`` with its ``config.json`` next to it, or the
    directory holding both (the Hugging Face layout of ``download-models``).
    """
    path = Path(path)
    if path.is_dir() or path.suffix == ".safetensors":
        return _load_safetensors_export(path, device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    codec = InkCodec.from_config(checkpoint["codec"])
    vocab = LatexVocab(checkpoint["latex_vocab"])
    model = InkTransformer(ModelConfig(**checkpoint["model_config"]), codec)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, codec, vocab, checkpoint


def _load_safetensors_export(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[InkTransformer, InkCodec, LatexVocab, dict]:
    from safetensors.torch import load_file

    weights = path / "model.safetensors" if path.is_dir() else path
    config_path = weights.parent / "config.json"
    if not weights.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"expected model.safetensors and config.json in {weights.parent} "
            "(re-run 'deepcursive download-models --force')"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    codec = InkCodec.from_config(config["codec"])
    vocab = LatexVocab(config["latex_vocab"])
    model = InkTransformer(ModelConfig(**config["model_config"]), codec)
    model.load_state_dict(load_file(str(weights)))
    model.to(device).eval()
    return model, codec, vocab, config


@torch.no_grad()
def sample_formulas(
    model: InkTransformer,
    codec: InkCodec,
    vocab: LatexVocab,
    labels: list[str],
    seed: int = 0,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_len: int = 1024,
    abort_bounds: tuple[float, float, float, float, float] | None = None,
) -> list[list[np.ndarray]]:
    """Generate ink (model units) for each LaTeX label, human style."""
    if not labels:
        return []
    device = next(model.parameters()).device
    rows = [vocab.encode(label) for label in labels]
    width = max(len(row) for row in rows)
    latex = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        latex[i, : len(row)] = torch.tensor(row)
    generator = torch.Generator().manual_seed(seed)
    gen_kwargs: dict = {
        "max_len": max_len,
        "temperature": temperature,
        "top_p": top_p,
        "generator": generator,
    }
    if abort_bounds is not None:
        gen_kwargs["abort_bounds"] = abort_bounds
    tokens = model.generate(latex.to(device), **gen_kwargs)
    return [codec.decode(row) for row in tokens]


@torch.no_grad()
def validation_loss(
    model: InkTransformer, data: TokenSet, indices: np.ndarray, device, autocast, max_tokens: int
) -> dict[str, float]:
    """Plain teacher-forced cross-entropy (no smoothing, no input noise), so
    numbers stay comparable across runs: ``all`` target tokens, and separately
    ``step`` and ``jump`` (x and y) targets."""
    was_training = model.training
    model.eval()
    try:
        return _validation_loss(model, data, indices, device, autocast, max_tokens)
    finally:
        model.train(was_training)


def _validation_loss(model, data, indices, device, autocast, max_tokens) -> dict[str, float]:
    order = indices[np.argsort(data.ink_lengths()[indices], kind="stable")]
    sums = {"all": 0.0, "step": 0.0, "jump": 0.0}
    counts = {"all": 0, "step": 0, "jump": 0}
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and (end - start + 1) * data.ink_len(order[end]) <= max_tokens:
            end += 1
        end = max(end, start + 1)
        batch = _to_device(collate([data.get(i) for i in order[start:end]]), device)
        targets = batch["ink"][:, 1:]
        with autocast():
            logits = model(batch["latex"], batch["source"], batch["ink"])
        nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=0, reduction="none")
        kinds = model.token_kinds[targets]
        for name, select in (("all", targets != 0), ("step", kinds == 1), ("jump", kinds >= 2)):
            sums[name] += float(nll[select].sum())
            counts[name] += int(select.sum())
        start = end
    return {name: sums[name] / max(counts[name], 1) for name in sums}


def train(config: TrainConfig, log=print) -> dict:
    """Run (or continue) training. Returns a small summary dict."""
    run_dir = Path(config.run_dir)
    (run_dir / "progress").mkdir(parents=True, exist_ok=True)
    prepared = Path(config.prepared_dir)
    codec, vocab, meta = load_meta(prepared)
    device = pick_device(config.device)
    for formula in config.preview_formulas:
        if unknown := vocab.unknown_tokens(formula):
            log(f"WARNING: preview formula {formula!r} has tokens outside the vocabulary: {unknown}")

    splits = ("train", "symbols", "synthetic") if config.use_synthetic else ("train", "symbols")
    data = TokenSet.load(prepared, splits, augmented=config.augment)
    valid = TokenSet.load(prepared, ("valid",))
    rng = np.random.default_rng(config.seed)
    val_indices = rng.choice(len(valid), size=min(config.val_samples, len(valid)), replace=False)
    sampler = BatchSampler(
        data,
        max_tokens=config.max_tokens,
        max_batch=config.max_batch,
        seed=config.seed,
        synthetic_fraction=config.synthetic_fraction if config.use_synthetic else None,
        max_attention=config.max_attention,
        augmented=config.augment,
    )
    guard = memory.MemoryGuard(device, resolve_max_memory_gb(config.max_memory_gb, device))
    memory.limit_device_memory(device, guard.max_gb)

    model_config = preset(config.preset, codec.vocab_size, len(vocab), dropout=config.dropout)
    torch.manual_seed(config.seed)
    model = InkTransformer(model_config, codec).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr,
        betas=(0.9, 0.98),
    )
    # "auto" = fp16 autocast on CUDA only. On MPS (M4, torch 2.15) it measured no faster
    # (22.6k vs 22.5k tokens/s, preset s, real batches) and, without a GradScaler there,
    # trained measurably worse: +0.05 loss after 300 identical steps (see git log).
    use_amp = config.amp == "on" or (config.amp == "auto" and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and device.type == "cuda")

    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp)

    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_val_loss": None, "hours": 0.0}
    losses: list[float] = []  # sampled every 20 steps; persisted so resumed metrics match
    last_path = run_dir / "last.pt"
    identity = data_identity(meta, data, valid)
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        errors, warnings = resume_mismatches(
            checkpoint,
            {
                "train_config": asdict(config),
                "model_config": model_config.to_dict(),
                "codec": codec.to_config(),
                "latex_vocab": vocab.tokens,
                "data_identity": identity,
            },
        )
        if errors:
            raise ValueError(
                f"cannot resume {last_path}: the run was started with a different configuration\n  "
                + "\n  ".join(errors)
                + "\nUse the original settings, or a new --run-name for a new run."
            )
        old_total = checkpoint.get("train_config", {}).get("total_steps")
        if old_total is not None and old_total != config.total_steps:
            log(
                f"WARNING: total_steps changed from {old_total} to {config.total_steps} on resume; "
                f"the cosine learning-rate schedule changes from the current step on"
            )
        for warning in warnings:
            log(f"resuming with a changed batch shape ({warning}); the rest of this epoch is batched differently")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        state.update(checkpoint["state"])
        if checkpoint.get("rng_state") is not None:  # dropout continues identically
            _set_rng_state(checkpoint["rng_state"], device)
        losses = list(checkpoint.get("recent_losses", []))
        # Evaluations after this checkpoint (a crash before the next save) are
        # redone on the way: drop their rows so no step appears twice.
        progress.truncate_metrics(run_dir, state["step"])
        if state["step"] >= config.total_steps:
            log(f"run already finished at step {state['step']}; nothing to do")
            return {"stop_reason": "already finished", **state}
        log(f"resumed from step {state['step']} ({state['hours']:.2f} h so far)")
    else:
        (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        log(
            f"new run: preset {config.preset}, {model.num_parameters() / 1e6:.1f}M parameters, device {device}, "
            f"amp {use_amp}, {len(data)} training inks ({data.n_variants if config.augment else 0} variants each "
            f"for human train inks), neighbour smoothing {config.neighbor_smoothing}, "
            f"input noise {config.input_noise}"
        )

    def checkpoint_payload() -> dict:
        return {
            "model": model.state_dict(),
            "model_config": model_config.to_dict(),
            "codec": codec.to_config(),
            "latex_vocab": vocab.tokens,
            "train_config": asdict(config),
            "data_identity": identity,
            "state": dict(state),
        }

    def save_last() -> None:
        # Never replace a healthy last.pt with poisoned weights.
        finite = torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()
        if not bool(finite):
            raise FloatingPointError(f"non-finite weights at step {state['step']}; last.pt left untouched")
        payload = checkpoint_payload()
        payload["optimizer"] = optimizer.state_dict()
        payload["scaler"] = scaler.state_dict() if scaler.is_enabled() else None
        payload["rng_state"] = _rng_state(device)
        payload["recent_losses"] = losses[-50:]
        _atomic_save(payload, last_path)

    def save_snapshot() -> None:
        snapshots = run_dir / "snapshots"
        snapshots.mkdir(exist_ok=True)
        _atomic_save(checkpoint_payload(), snapshots / f"step_{state['step']:06d}.pt")

    def mirror() -> None:
        if config.notes_path and config.notes_attachments:
            try:
                progress.mirror_to_notes(
                    run_dir, Path(config.notes_path), Path(config.notes_attachments), config.run_name
                )
            except OSError as error:  # the notes folder is a nicety, never fatal
                log(f"could not mirror progress to notes: {error}")

    def announce(message: str) -> None:
        log(message)
        if config.notify:
            progress.notify(f"DeepCursive: {config.run_name}", message)

    def release_cache() -> None:
        if device.type == "mps":
            torch.mps.empty_cache()

    def evaluate(train_loss: float | None, tokens_per_s: float | None) -> None:
        val_losses = validation_loss(model, valid, val_indices, device, autocast, config.max_tokens)
        val = val_losses["all"]
        release_cache()
        improved = math.isfinite(val) and (state["best_val_loss"] is None or val < state["best_val_loss"])
        if improved:
            state["best_val_loss"] = val
            _atomic_save(checkpoint_payload(), run_dir / "best.pt")
        inks = sample_formulas(
            model, codec, vocab, config.preview_formulas, seed=config.seed, temperature=config.sample_temperature
        )
        title = f"{config.run_name} · step {state['step']} · {state['hours']:.1f} h · val loss {val:.3f}"
        release_cache()
        progress.preview_sheet(config.preview_formulas, inks, title=title).save(
            run_dir / "progress" / f"step_{state['step']:06d}.png"
        )
        progress.append_metrics(
            run_dir,
            {
                "step": state["step"],
                "epoch": state["epoch"],
                "hours": round(state["hours"], 4),
                "train_loss": train_loss,
                "val_loss": val,
                "val_loss_step": val_losses["step"],
                "val_loss_jump": val_losses["jump"],
                "best_val_loss": state["best_val_loss"],
                "tokens_per_s": tokens_per_s,
                "lr": lr_at(state["step"], config),
            },
        )
        mirror()
        log(
            f"eval step {state['step']}: val {val:.4f}"
            + (f", train {train_loss:.4f}" if train_loss is not None else "")
            + (" (best)" if improved else "")
        )

    def save_last_if_consistent() -> None:
        if at_boundary:
            save_last()
        else:
            log(f"stopped inside step {state['step'] + 1}: last.pt keeps its last checkpoint")

    started = time.monotonic()
    hours_before = state["hours"]
    last_checkpoint = time.monotonic()
    milestones = {int(config.total_steps * f) for f in (0.1, 0.25, 0.5, 0.75)}
    if state["step"] == 0:
        announce(f"trening krenuo ({config.preset}, {device.type})")
    stop_reason = "finished"
    model.train()
    steps_this_run = 0
    tokens_seen, window_started = 0, time.monotonic()
    # ``at_boundary`` is False only between the optimizer step and the update
    # of ``state``: outside that window weights, optimizer and ``state``
    # describe the same step, so last.pt may be written (an error before the
    # optimizer step leaves the weights untouched; that step is retried).
    at_boundary = True
    # Ctrl-C (SIGINT) finishes the current step and stops cleanly; a second
    # Ctrl-C interrupts at once (and then last.pt keeps its last checkpoint).
    interrupt = {"requested": False}
    previous_handler = None

    def on_sigint(signum, frame):
        if interrupt["requested"]:
            raise KeyboardInterrupt
        interrupt["requested"] = True
        log("interrupt requested: stopping after this step (Ctrl-C again to abort now)")

    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGINT, on_sigint)

    try:
        while state["step"] < config.total_steps:
            batches = sampler.epoch_batches(state["epoch"])
            while state["batch_in_epoch"] < len(batches) and state["step"] < config.total_steps:
                indices = batches[state["batch_in_epoch"]]
                host_batch = collate([data.get(i) for i in indices])
                batch = _to_device(host_batch, device)
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(state["step"], config)
                optimizer.zero_grad(set_to_none=True)
                with autocast():
                    loss = model.loss(
                        batch["latex"],
                        batch["source"],
                        batch["ink"],
                        smoothing=config.neighbor_smoothing,
                        input_noise=config.input_noise,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                # Check before the optimizer step, every step (one sync per step).
                # With a GradScaler an infinite gradient is normal: it skips the step.
                finite = torch.isfinite(loss.detach())
                if not scaler.is_enabled():
                    finite = finite & torch.isfinite(grad_norm)
                if not bool(finite):
                    raise FloatingPointError(
                        f"non-finite loss or gradient at step {state['step'] + 1} "
                        f"(loss {float(loss.detach())}); weights not updated"
                    )
                at_boundary = False  # from here until the state update, weights and state disagree
                scaler.step(optimizer)
                scaler.update()
                # Before releasing the cache: the pool now holds this step's working set.
                over_limit = guard.check()
                if config.empty_cache_every and (state["step"] + 1) % config.empty_cache_every == 0:
                    release_cache()  # MPS otherwise keeps blocks of every batch shape it has seen

                state["step"] += 1
                state["batch_in_epoch"] += 1
                steps_this_run += 1
                state["hours"] = hours_before + (time.monotonic() - started) / 3600
                tokens_seen += int(np.count_nonzero(host_batch["ink"]))  # host side: no device sync
                at_boundary = True
                if state["step"] % 20 == 0:
                    losses.append(float(loss.detach()))
                if state["step"] % 200 == 0:
                    rate = tokens_seen / (time.monotonic() - window_started)
                    log(
                        f"step {state['step']}/{config.total_steps} loss {np.mean(losses[-10:]):.4f} "
                        f"{rate / 1e3:.1f}k tok/s {state['hours']:.2f} h, peak memory {guard.peak_gb:.1f} GB"
                    )

                if state["step"] % config.eval_every == 0 or state["step"] == config.total_steps:
                    rate = tokens_seen / (time.monotonic() - window_started)
                    evaluate(float(np.mean(losses[-50:])) if losses else None, rate)
                    tokens_seen, window_started = 0, time.monotonic()
                    save_last()
                    last_checkpoint = time.monotonic()
                    if state["step"] == config.eval_every:
                        first = state["best_val_loss"]
                        announce(f"prva evaluacija: val gubitak {'nije konačan' if first is None else f'{first:.3f}'}")
                elif (
                    state["step"] % config.checkpoint_every == 0
                    or time.monotonic() - last_checkpoint > config.checkpoint_minutes * 60
                ):
                    save_last()
                    last_checkpoint = time.monotonic()
                if config.snapshot_every and state["step"] % config.snapshot_every == 0:
                    save_snapshot()
                if state["step"] in milestones:
                    announce(
                        f"{100 * state['step'] // config.total_steps} % gotovo, {state['hours']:.1f} h, "
                        f"val gubitak {state['best_val_loss'] if state['best_val_loss'] is not None else float('nan'):.3f}"
                    )
                if interrupt["requested"]:
                    stop_reason = "interrupted"
                    break
                if over_limit:
                    log(f"STOP at step {state['step']}: {over_limit}; lower --max-tokens or --max-attention")
                    stop_reason = "memory limit"
                    break
                if config.max_hours is not None and (time.monotonic() - started) / 3600 >= config.max_hours:
                    stop_reason = "time limit"
                    break
                if (
                    config.stop_after_steps is not None
                    and steps_this_run >= config.stop_after_steps
                    and state["step"] < config.total_steps
                ):
                    stop_reason = "step limit"
                    break
            if stop_reason != "finished":
                break
            if state["batch_in_epoch"] >= len(batches):
                state["epoch"] += 1
                state["batch_in_epoch"] = 0
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except Exception as error:
        if memory.is_out_of_memory(error):  # the hard device limit: one step needed more than the ceiling
            log(f"STOP at step {state['step']}: {error}; lower --max-tokens or --max-attention")
            stop_reason = "memory limit"
            save_last_if_consistent()
            announce(f"trening zaustavljen (memory limit) na koraku {state['step']}")
            return {"stop_reason": stop_reason, "peak_memory_gb": guard.peak_gb, **state}
        # No save here: the failing step may have left weights or state half
        # updated; last.pt keeps the last checkpoint, which is known good.
        announce(f"trening pao na koraku {state['step']}: {error}")
        raise
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)

    save_last_if_consistent()
    log(f"peak memory {guard.peak_gb:.2f} GB")
    if stop_reason == "finished":
        best = state["best_val_loss"]
        best_text = "nema (nijedan konačan)" if best is None else f"{best:.3f}"
        announce(f"trening gotov: {state['step']} koraka, {state['hours']:.1f} h, najbolji val {best_text}")
    else:
        announce(f"trening zaustavljen ({stop_reason}) na koraku {state['step']}, {state['hours']:.1f} h; nastavlja se istom naredbom")
    return {"stop_reason": stop_reason, "peak_memory_gb": guard.peak_gb, **state}
