"""LaTeX tokenizer and vocabulary for the formula model's text encoder.

Tokenization follows the scheme published with MathWriting: a command
(``\\frac``, ``\\mathbb{R}``, ``\\begin{matrix}``) is one token, every other
character is its own token.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

_COMMAND_RE = re.compile(r"\\(mathbb\{[a-zA-Z]\}|begin\{[a-z]+\}|end\{[a-z]+\}|operatorname\*|[a-zA-Z]+|.)", re.S)

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def tokenize(latex: str) -> list[str]:
    tokens: list[str] = []
    i, n = 0, len(latex)
    while i < n:
        ch = latex[i]
        if ch == "\\":
            match = _COMMAND_RE.match(latex, i)
            token = match.group(0) if match else ch
        elif ch.isspace():
            i += 1
            continue
        else:
            token = ch
        tokens.append(token)
        i += len(token)
    return tokens


class LatexVocab:
    def __init__(self, tokens: list[str]):
        if tokens[: len(SPECIALS)] != SPECIALS:
            raise ValueError("vocabulary must start with the special tokens")
        self.tokens = list(tokens)
        self.index = {token: i for i, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, labels: Iterable[str], min_count: int = 1) -> "LatexVocab":
        counts: Counter[str] = Counter()
        for label in labels:
            counts.update(tokenize(label))
        kept = sorted(token for token, count in counts.items() if count >= min_count)
        return cls(SPECIALS + kept)

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, latex: str) -> list[int]:
        """Token ids wrapped in BOS/EOS; unknown tokens map to UNK."""
        return [BOS, *(self.index.get(token, UNK) for token in tokenize(latex)), EOS]

    def unknown_tokens(self, latex: str) -> list[str]:
        return [token for token in tokenize(latex) if token not in self.index]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i >= len(SPECIALS))
