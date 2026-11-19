"""LaTeX -> ink transformer (encoder-decoder, autoregressive over ink tokens).

The decoder sees, besides the previous tokens, the absolute pen position
reached so far (computed exactly from the tokens, see ``InkCodec``). Tokens
are relative moves, so this is what lets the model place a superscript, come
back to the baseline or close a fraction bar without integrating hundreds of
small steps itself.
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
    max_ink_len: int = 1100
    pos_octaves: int = 10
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


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2)

    def keys_values(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(memory).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """``mask``: bool, True = may attend, broadcastable to (B, H, Tq, Tk)."""
        q = self._split(self.q(x))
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
        self.norm1 = nn.LayerNorm(c.d_model)
        self.self_attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.d_model)
        self.cross_attn = Attention(c.d_model, c.n_heads, c.dropout)
        self.norm3 = nn.LayerNorm(c.d_model)
        self.ff = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cross_kv, cross_mask, self_mask=None):
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, *self.self_attn.keys_values(h), mask=self_mask, causal=True))
        x = x + self.drop(self.cross_attn(self.norm2(x), *cross_kv, mask=cross_mask))
        return x + self.ff(self.norm3(x))

    def step(self, x, cache, cross_kv, cross_mask):
        """One new position; ``cache`` holds this layer's self-attention K/V."""
        h = self.norm1(x)
        k, v = self.self_attn.keys_values(h)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        x = x + self.self_attn(h, k, v)
        x = x + self.cross_attn(self.norm2(x), *cross_kv, mask=cross_mask)
        return x + self.ff(self.norm3(x)), (k, v)


class InkTransformer(nn.Module):
    def __init__(self, config: ModelConfig, codec: InkCodec):
        super().__init__()
        self.config = c = config
        if codec.vocab_size != c.ink_vocab:
            raise ValueError("codec and config disagree on the ink vocabulary size")
        self.register_buffer("delta_table", torch.from_numpy(codec.delta_table()), persistent=False)
        self.register_buffer("token_kinds", torch.from_numpy(codec.token_kinds()), persistent=False)
        freqs = 2 * math.pi / (0.2 * 2.0 ** np.arange(c.pos_octaves))  # wavelengths 0.2u .. ~100u
        self.register_buffer("pos_freqs", torch.tensor(freqs, dtype=torch.float32), persistent=False)

        self.latex_emb = nn.Embedding(c.latex_vocab, c.d_model, padding_idx=0)
        self.latex_pos = nn.Embedding(c.max_latex_len, c.d_model)
        self.source_emb = nn.Embedding(c.n_sources, c.d_model)
        self.encoder = nn.ModuleList(EncoderLayer(c) for _ in range(c.enc_layers))
        self.enc_norm = nn.LayerNorm(c.d_model)

        self.ink_emb = nn.Embedding(c.ink_vocab, c.d_model, padding_idx=PAD)
        self.ink_pos = nn.Embedding(c.max_ink_len, c.d_model)
        self.pen_proj = nn.Linear(4 * c.pos_octaves + 2, c.d_model)
        self.decoder = nn.ModuleList(DecoderLayer(c) for _ in range(c.dec_layers))
        self.dec_norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.ink_vocab, bias=False)
        self.head.weight = self.ink_emb.weight  # tied
        self.drop = nn.Dropout(c.dropout)
        self.apply(self._init)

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

    def _embed_ink(self, tokens: torch.Tensor, pen: torch.Tensor, first_index: int = 0) -> torch.Tensor:
        positions = torch.arange(first_index, first_index + tokens.shape[1], device=tokens.device)
        scale = math.sqrt(self.config.d_model)
        x = self.ink_emb(tokens) * scale + self.ink_pos(positions) + self.pen_proj(self.pen_features(pen))
        return self.drop(x)

    # ---- training ------------------------------------------------------------
    def forward(self, latex: torch.Tensor, source: torch.Tensor, ink: torch.Tensor) -> torch.Tensor:
        """Teacher forcing. ``ink`` is (B, T) with BOS..EOS; returns logits for
        positions 1..T-1 given 0..T-2, shape (B, T-1, vocab)."""
        memory, cross_mask = self.encode(latex, source)
        inputs = ink[:, :-1]
        pen = self.delta_table[inputs].cumsum(dim=1)
        x = self._embed_ink(inputs, pen)
        cross_kvs = [layer.cross_attn.keys_values(memory) for layer in self.decoder]
        for layer, cross_kv in zip(self.decoder, cross_kvs):
            x = layer(x, cross_kv, cross_mask)
        return self.head(self.dec_norm(x))

    def loss(self, latex: torch.Tensor, source: torch.Tensor, ink: torch.Tensor) -> torch.Tensor:
        logits = self(latex, source, ink)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ink[:, 1:].reshape(-1), ignore_index=PAD)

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
    ) -> list[list[int]]:
        """Sample ink tokens for a batch of LaTeX id rows (PAD-padded).

        Returns one token list per row, starting with BOS and ending with EOS
        when the model finished within ``max_len``.
        """
        was_training = self.training
        self.eval()
        device = latex.device
        batch = latex.shape[0]
        if source is None:
            source = torch.zeros(batch, dtype=torch.long, device=device)
        max_len = min(max_len, self.config.max_ink_len)
        memory, cross_mask = self.encode(latex, source)
        cross_kvs = [layer.cross_attn.keys_values(memory) for layer in self.decoder]
        caches: list = [None] * len(self.decoder)

        tokens = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
        pen = torch.zeros(batch, 2, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        for index in range(max_len - 1):
            current = tokens[:, -1]
            pen = pen + self.delta_table[current]
            x = self._embed_ink(current[:, None], pen[:, None, :], first_index=index)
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
        if was_training:
            self.train()
        out = []
        for row in tokens.tolist():
            if EOS in row:
                row = row[: row.index(EOS) + 1]
            out.append([t for t in row if t != PAD])
        return out
