"""LaTeX -> ink transformer (encoder-decoder, autoregressive over ink tokens).

The decoder sees, besides the previous tokens, the absolute pen position
reached so far (computed exactly from the tokens, see ``InkCodec``). Tokens
are relative moves, so this is what lets the model place a superscript, come
back to the baseline or close a fraction bar without integrating hundreds of
small steps itself.

Decoder self-attention uses rotary position embeddings (RoPE), so there is no
learned table of ink positions and generation may run past the longest
sequence seen in training. The encoder keeps learned positions (LaTeX is
short and every position is well trained).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .inkcode import BOS, EOS, PAD, InkCodec


@dataclass
class ModelConfig:
    ink_vocab: int
    latex_vocab: int
    d_model: int = 384
    n_heads: int = 6
    enc_layers: int = 4
    dec_layers: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    max_latex_len: int = 256
    max_ink_len: int = 1100  # nominal only: decoder positions use RoPE, nothing is sized by this
    pos_octaves: int = 9  # pen Fourier wavelengths 0.5 * 2**k units: 0.5 .. 128
    pos_min_wavelength: float = 0.5
    rope_base: float = 10000.0
    n_sources: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # name: (d_model, n_heads, enc_layers, dec_layers)
    "s": (256, 4, 3, 6),
    "m": (384, 6, 4, 8),
    "l": (512, 8, 6, 10),
}


def preset(name: str, ink_vocab: int, latex_vocab: int, **overrides) -> ModelConfig:
    d_model, n_heads, enc_layers, dec_layers = PRESETS[name]
    return ModelConfig(
        ink_vocab=ink_vocab,
        latex_vocab=latex_vocab,
        d_model=d_model,
        n_heads=n_heads,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        **overrides,
    )


def rope_tables(positions: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` of shape (T, head_dim) for absolute ``positions`` (T,)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]  # (T, head_dim / 2)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate (B, H, T, head_dim) by the tables of ``rope_tables`` ("rotate half" form)."""
    cos, sin = rope
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)

    def keys_values(self, memory: torch.Tensor, rope=None) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(memory).chunk(2, dim=-1)
        k = self._split(k)
        if rope is not None:
            k = apply_rope(k, rope)
        return k, self._split(v)

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        causal: bool = False,
        rope=None,
    ) -> torch.Tensor:
        """``mask``: bool, True = may attend, broadcastable to (B, H, Tq, Tk).
        ``rope``: tables for the query positions (keys come already rotated)."""
        q = self._split(self.q(x))
        if rope is not None:
            q = apply_rope(q, rope)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal and mask is None,
        )
        b, _, t, _ = y.shape
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, mult: int, dropout: float):
        super().__init__(
            nn.Linear(d_model, mult * d_model),
            nn.GELU(),
            nn.Linear(mult * d_model, d_model),
            nn.Dropout(dropout),
        )


class EncoderLayer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.d_model)
        self.attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.d_model)
        self.ff = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, *self.attn.keys_values(h), mask=mask))
        return x + self.ff(self.norm2(x))


class DecoderLayer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.rope_base = c.rope_base
        self.norm1 = nn.LayerNorm(c.d_model)
        self.self_attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.d_model)
        self.cross_attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.norm3 = nn.LayerNorm(c.d_model)
        self.ff = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def _rope(self, first: int, length: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(first, first + length, device=device)
        return rope_tables(positions, self.self_attn.head_dim, self.rope_base)

    def forward(self, x, cross_kv, cross_mask, self_mask=None):
        h = self.norm1(x)
        rope = self._rope(0, x.shape[1], x.device)
        k, v = self.self_attn.keys_values(h, rope)
        x = x + self.drop(self.self_attn(h, k, v, mask=self_mask, causal=True, rope=rope))
        x = x + self.drop(self.cross_attn(self.norm2(x), *cross_kv, mask=cross_mask))
        return x + self.ff(self.norm3(x))

    def step(self, x, cache, cross_kv, cross_mask):
        """One new position; ``cache`` holds this layer's self-attention K/V
        (keys already rotated). The new position's absolute index is the
        cache length, so RoPE matches teacher forcing exactly."""
        h = self.norm1(x)
        position = 0 if cache is None else cache[0].shape[2]
        rope = self._rope(position, 1, x.device)
        k, v = self.self_attn.keys_values(h, rope)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        x = x + self.self_attn(h, k, v, rope=rope)
        x = x + self.cross_attn(self.norm2(x), *cross_kv, mask=cross_mask)
        return x + self.ff(self.norm3(x)), (k, v)


def neighbor_table(codec: InkCodec) -> np.ndarray:
    """``(vocab, 2)`` ids of the two neighbouring bins of each token.

    Steps: the adjacent directions of the same step length (circular).
    Jumps: the adjacent bins of the same axis; at the ends of the grid the
    missing neighbour is the token itself. Special tokens point to themselves.
    """
    table = np.repeat(np.arange(codec.vocab_size)[:, None], 2, axis=1)
    for li in range(len(codec.levels)):
        lo = codec.step_offset + li * codec.n_dirs
        d = np.arange(codec.n_dirs)
        table[lo + d, 0] = lo + (d - 1) % codec.n_dirs
        table[lo + d, 1] = lo + (d + 1) % codec.n_dirs
    for lo in (codec.jx_offset, codec.jy_offset):
        j = np.arange(codec.n_jump)
        table[lo + j, 0] = lo + np.maximum(j - 1, 0)
        table[lo + j, 1] = lo + np.minimum(j + 1, codec.n_jump - 1)
    return table


def smoothed_nll(logits: torch.Tensor, targets: torch.Tensor, neighbors: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-position loss against a target that puts ``1 - eps`` on the true
    token and ``eps / 2`` on each neighbouring bin (``neighbor_table``).
    Special tokens (their neighbours are themselves) keep the whole mass, as
    does the missing side at the end of a jump grid. Shape of ``targets``."""
    logp = F.log_softmax(logits, dim=-1)
    ids = torch.cat([targets[..., None], neighbors[targets]], dim=-1)  # (..., 3)
    return -(logp.gather(-1, ids) * torch.tensor([1 - eps, eps / 2, eps / 2], device=logits.device)).sum(-1)


class InkTransformer(nn.Module):
    def __init__(self, config: ModelConfig, codec: InkCodec):
        super().__init__()
        self.config = c = config
        if codec.vocab_size != c.ink_vocab:
            raise ValueError("codec and config disagree on the ink vocabulary size")
        self.register_buffer("delta_table", torch.from_numpy(codec.delta_table()), persistent=False)
        self.register_buffer("token_kinds", torch.from_numpy(codec.token_kinds()), persistent=False)
        freqs = 2 * math.pi / (c.pos_min_wavelength * 2.0 ** np.arange(c.pos_octaves))  # 0.5u .. 128u
        self.register_buffer("pos_freqs", torch.tensor(freqs, dtype=torch.float32), persistent=False)
        self.register_buffer("neighbors", torch.from_numpy(neighbor_table(codec)), persistent=False)

        self.latex_emb = nn.Embedding(c.latex_vocab, c.d_model, padding_idx=0)
        self.latex_pos = nn.Embedding(c.max_latex_len, c.d_model)
        self.source_emb = nn.Embedding(c.n_sources, c.d_model)
        self.encoder = nn.ModuleList(EncoderLayer(c) for _ in range(c.enc_layers))
        self.enc_norm = nn.LayerNorm(c.d_model)

        self.ink_emb = nn.Embedding(c.ink_vocab, c.d_model, padding_idx=PAD)
        self.ink_source_emb = nn.Embedding(c.n_sources, c.d_model)
        self.pen_proj = nn.Sequential(
            nn.Linear(4 * c.pos_octaves + 2, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model)
        )
        self.decoder = nn.ModuleList(DecoderLayer(c) for _ in range(c.dec_layers))
        self.dec_norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.ink_vocab)  # untied from ink_emb, with bias
        self.drop = nn.Dropout(c.dropout)
        self.apply(self._init)
        with torch.no_grad():  # _init overwrote the padding rows
            self.latex_emb.weight[0].zero_()
            self.ink_emb.weight[PAD].zero_()

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- pieces --------------------------------------------------------------
    def encode(self, latex: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(memory, mask)``; mask is (B, 1, 1, T), True = real token."""
        if latex.shape[1] > self.config.max_latex_len:
            raise ValueError(f"LaTeX input of {latex.shape[1]} tokens exceeds max_latex_len {self.config.max_latex_len}")
        positions = torch.arange(latex.shape[1], device=latex.device)
        x = self.latex_emb(latex) + self.latex_pos(positions) + self.source_emb(source)[:, None, :]
        x = self.drop(x)
        mask = (latex != 0)[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def pen_features(self, pen: torch.Tensor) -> torch.Tensor:
        """Fourier features of the pen position, shape (..., 4 * octaves + 2)."""
        angles = pen[..., None] * self.pos_freqs  # (..., 2, octaves)
        feats = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        return torch.cat([feats, pen * 0.05], dim=-1)

    def _embed_ink(self, tokens: torch.Tensor, pen: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Decoder input: token + pen position + source (no sqrt(d) scaling;
        positions enter through RoPE in self-attention)."""
        x = self.ink_emb(tokens) + self.pen_proj(self.pen_features(pen)) + self.ink_source_emb(source)[:, None, :]
        return self.drop(x)

    # ---- training ------------------------------------------------------------
    def forward(
        self, latex: torch.Tensor, source: torch.Tensor, ink: torch.Tensor, inputs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Teacher forcing. ``ink`` is (B, T) with BOS..EOS; returns logits for
        positions 1..T-1 given 0..T-2, shape (B, T-1, vocab). ``inputs``
        replaces ``ink[:, :-1]`` as decoder input (input noise); the pen
        position is computed from whatever goes in."""
        memory, cross_mask = self.encode(latex, source)
        if inputs is None:
            inputs = ink[:, :-1]
        pen = self.delta_table[inputs].cumsum(dim=1)
        x = self._embed_ink(inputs, pen, source)
        cross_kvs = [layer.cross_attn.keys_values(memory) for layer in self.decoder]
        for layer, cross_kv in zip(self.decoder, cross_kvs):
            x = layer(x, cross_kv, cross_mask)
        return self.head(self.dec_norm(x))

    def noisy_inputs(self, inputs: torch.Tensor, p: float) -> torch.Tensor:
        """Replace each step token, with probability ``p``, by the same step
        length in an adjacent direction (either side). Other tokens stay.
        Draws from the global torch RNG only when ``p > 0``."""
        if p <= 0:
            return inputs
        is_step = self.token_kinds[inputs] == 1
        flip = (torch.rand(inputs.shape, device=inputs.device) < p) & is_step
        side = (torch.rand(inputs.shape, device=inputs.device) < 0.5).long()
        neighbor = self.neighbors[inputs].gather(-1, side[..., None])[..., 0]
        return torch.where(flip, neighbor, inputs)

    def loss(
        self,
        latex: torch.Tensor,
        source: torch.Tensor,
        ink: torch.Tensor,
        smoothing: float = 0.0,
        input_noise: float = 0.0,
    ) -> torch.Tensor:
        """Mean loss over real target tokens. ``smoothing`` = neighbour label
        smoothing (see ``smoothed_nll``); ``input_noise`` = ``noisy_inputs``
        probability. Both default to plain teacher-forced cross-entropy."""
        targets = ink[:, 1:]
        inputs = self.noisy_inputs(ink[:, :-1], input_noise)
        logits = self(latex, source, ink, inputs=inputs)
        if smoothing <= 0:
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=PAD)
        nll = smoothed_nll(logits.float(), targets, self.neighbors, smoothing)
        real = targets != PAD
        return nll[real].mean()

    # ---- sampling ------------------------------------------------------------
    def _grammar_mask(self, previous: torch.Tensor) -> torch.Tensor:
        """(B, vocab) bool: which tokens may follow ``previous``."""
        kinds = self.token_kinds  # 0 special, 1 step, 2 jump-x, 3 jump-y
        prev_kind = kinds[previous]
        allowed = torch.zeros(previous.shape[0], kinds.shape[0], dtype=torch.bool, device=previous.device)
        is_step, is_jx, is_jy = kinds == 1, kinds == 2, kinds == 3
        after_bos = previous == BOS
        after_jx = prev_kind == 2
        free = ~(after_bos | after_jx)  # after a step or a completed jump
        allowed |= after_bos[:, None] & is_jx[None]
        allowed |= after_jx[:, None] & is_jy[None]
        allowed |= free[:, None] & (is_step | is_jx)[None]
        allowed[:, EOS] = free
        return allowed

    @torch.no_grad()
    def generate(
        self,
        latex: torch.Tensor,
        source: torch.Tensor | None = None,
        max_len: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        generator: torch.Generator | None = None,
        *,
        abort_bounds: tuple[float, float, float, float, float] | None = None,
    ) -> list[list[int]]:
        """Sample ink tokens for a batch of LaTeX id rows (PAD-padded).

        Returns one token list per row, starting with BOS and ending with EOS
        when the model finished within ``max_len``. If ``abort_bounds`` is
        provided as ``(max_stroke_x, max_stroke_diag, max_stroke_arc,
        max_ink_w, max_ink_h)`` in model units, any row whose current stroke or
        total ink bounding box exceeds those limits is stopped early (without
        EOS), and the batch exits as soon as every row has finished or aborted.
        """
        if max_len < 2:
            raise ValueError(f"max_len must be at least 2 (BOS and one token), got {max_len}")
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("generator must be a CPU generator: sampling runs on the CPU")
        was_training = self.training
        self.eval()
        try:
            return self._generate(latex, source, max_len, temperature, top_p, generator, abort_bounds=abort_bounds)
        finally:
            if was_training:
                self.train()

    def _generate(
        self,
        latex,
        source,
        max_len,
        temperature,
        top_p,
        generator,
        *,
        abort_bounds: tuple[float, float, float, float, float] | None = None,
    ) -> list[list[int]]:
        device = latex.device
        batch = latex.shape[0]
        if source is None:
            source = torch.zeros(batch, dtype=torch.long, device=device)
        memory, cross_mask = self.encode(latex, source)
        cross_kvs = [layer.cross_attn.keys_values(memory) for layer in self.decoder]
        caches: list = [None] * len(self.decoder)

        tokens = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
        pen = torch.zeros(batch, 2, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)

        if abort_bounds is not None:
            max_sx, max_sd, max_sa, max_iw, max_ih = abort_bounds
            ink_started = torch.zeros(batch, dtype=torch.bool, device=device)
            ink_xmin = torch.zeros(batch, dtype=pen.dtype, device=device)
            ink_xmax = torch.zeros(batch, dtype=pen.dtype, device=device)
            ink_ymin = torch.zeros(batch, dtype=pen.dtype, device=device)
            ink_ymax = torch.zeros(batch, dtype=pen.dtype, device=device)
            stroke_active = torch.zeros(batch, dtype=torch.bool, device=device)
            st_xmin = torch.zeros(batch, dtype=pen.dtype, device=device)
            st_xmax = torch.zeros(batch, dtype=pen.dtype, device=device)
            st_ymin = torch.zeros(batch, dtype=pen.dtype, device=device)
            st_ymax = torch.zeros(batch, dtype=pen.dtype, device=device)
            st_arc = torch.zeros(batch, dtype=pen.dtype, device=device)

        for _ in range(max_len - 1):
            current = tokens[:, -1]
            delta = self.delta_table[current]
            pen = pen + delta
            if abort_bounds is not None:
                kind = self.token_kinds[current]
                active = ~done
                is_jy = active & (kind == 3)
                is_step = active & (kind == 1)
                is_jx = active & (kind == 2)
                has_pt = is_jy | is_step
                if bool(has_pt.any()):
                    first_pt = has_pt & (~ink_started)
                    px, py = pen[:, 0], pen[:, 1]
                    ink_xmin = torch.where(first_pt, px, torch.where(has_pt, torch.minimum(ink_xmin, px), ink_xmin))
                    ink_xmax = torch.where(first_pt, px, torch.where(has_pt, torch.maximum(ink_xmax, px), ink_xmax))
                    ink_ymin = torch.where(first_pt, py, torch.where(has_pt, torch.minimum(ink_ymin, py), ink_ymin))
                    ink_ymax = torch.where(first_pt, py, torch.where(has_pt, torch.maximum(ink_ymax, py), ink_ymax))
                    ink_started = ink_started | first_pt
                if bool(is_jy.any()):
                    px, py = pen[:, 0], pen[:, 1]
                    st_xmin = torch.where(is_jy, px, st_xmin)
                    st_xmax = torch.where(is_jy, px, st_xmax)
                    st_ymin = torch.where(is_jy, py, st_ymin)
                    st_ymax = torch.where(is_jy, py, st_ymax)
                    st_arc = torch.where(is_jy, torch.zeros_like(st_arc), st_arc)
                    stroke_active = stroke_active | is_jy
                if bool(is_step.any()):
                    px, py = pen[:, 0], pen[:, 1]
                    st_xmin = torch.where(is_step, torch.minimum(st_xmin, px), st_xmin)
                    st_xmax = torch.where(is_step, torch.maximum(st_xmax, px), st_xmax)
                    st_ymin = torch.where(is_step, torch.minimum(st_ymin, py), st_ymin)
                    st_ymax = torch.where(is_step, torch.maximum(st_ymax, py), st_ymax)
                    st_arc = torch.where(is_step, st_arc + torch.hypot(delta[:, 0], delta[:, 1]), st_arc)
                if bool(is_jx.any()):
                    stroke_active = stroke_active & (~is_jx)
                bad = torch.zeros(batch, dtype=torch.bool, device=device)
                if max_iw > 0:
                    bad = bad | (ink_started & ((ink_xmax - ink_xmin) > max_iw))
                if max_ih > 0:
                    bad = bad | (ink_started & ((ink_ymax - ink_ymin) > max_ih))
                if max_sx > 0:
                    bad = bad | (stroke_active & ((st_xmax - st_xmin) > max_sx))
                if max_sd > 0:
                    bad = bad | (stroke_active & (torch.hypot(st_xmax - st_xmin, st_ymax - st_ymin) > max_sd))
                if max_sa > 0:
                    bad = bad | (stroke_active & (st_arc > max_sa))
                done = done | (active & bad)
                if bool(done.all()):
                    break
            x = self._embed_ink(current[:, None], pen[:, None, :], source)
            for i, layer in enumerate(self.decoder):
                x, caches[i] = layer.step(x, caches[i], cross_kvs[i], cross_mask)
            logits = self.head(self.dec_norm(x))[:, 0].float()
            logits = logits.masked_fill(~self._grammar_mask(current), float("-inf"))
            if temperature <= 0:
                choice = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sorted_probs, order = probs.sort(dim=-1, descending=True)
                    keep = sorted_probs.cumsum(dim=-1) - sorted_probs < top_p
                    keep[:, 0] = True  # top_p <= 0: greedy among the allowed tokens, never all-zero
                    sorted_probs = sorted_probs * keep
                    probs = torch.zeros_like(probs).scatter(1, order, sorted_probs)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                # sample on CPU: identical streams on every backend
                choice = torch.multinomial(probs.cpu(), 1, generator=generator)[:, 0].to(device)
            choice = torch.where(done, torch.full_like(choice, PAD), choice)
            tokens = torch.cat([tokens, choice[:, None]], dim=1)
            done = done | (choice == EOS)
            if bool(done.all()):
                break
        out = []
        for row in tokens.tolist():
            if EOS in row:
                row = row[: row.index(EOS) + 1]
            out.append([t for t in row if t != PAD])
        return out
