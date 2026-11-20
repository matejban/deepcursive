"""LaTeX canonicalization into MathWriting ``normalizedLabel`` form.

Both formula-recognizer predictions and ground-truth labels pass through
:func:`canonicalize` before token-level edit distance is computed, so
semantically identical LaTeX variants (brace style on single-token scripts,
``_``/``^`` order, delimiter sizing, matrix wrappers, command synonyms,
spacing commands, operator names) are not counted as recognition errors.

The rules are derived empirically from MathWriting ``valid`` (comparing raw
``label`` against ``normalizedLabel``) and common recognizer outputs (such as
TexTeller 3.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<CMD>\\(?:operatorname\*|[a-zA-Z]+|.))
    | (?P<LBRACE>\{)
    | (?P<RBRACE>\})
    | (?P<SUB>_)
    | (?P<SUP>\^)
    | (?P<PRIME>')
    | (?P<TILDE>~)
    | (?P<CHAR>.)
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass(frozen=True)
class _Tok:
    kind: str
    value: str


def _lex(latex: str) -> list[_Tok]:
    out: list[_Tok] = []
    for m in _TOKEN_RE.finditer(latex):
        kind = m.lastgroup
        assert kind is not None
        if kind == "WS":
            continue
        out.append(_Tok(kind, m.group(0)))
    return out


# ---------------------------------------------------------------------------
# Command tables
# ---------------------------------------------------------------------------

# Sizing modifiers: stripped. \left/\right/\middle also consume a following ".".
_DELIM_EXTENSIBLE = frozenset({r"\left", r"\right", r"\middle"})
_DELIM_SIZING = frozenset(
    {
        r"\big",
        r"\Big",
        r"\bigg",
        r"\Bigg",
        r"\bigl",
        r"\bigr",
        r"\Bigl",
        r"\Bigr",
        r"\biggl",
        r"\biggr",
        r"\Biggl",
        r"\Biggr",
        r"\bigm",
        r"\Bigm",
        r"\biggm",
        r"\Biggm",
    }
)

# Spacing, display-style, and layout-only commands with zero arguments: stripped.
_DROP_ZERO_ARG = frozenset(
    {
        r"\,",
        r"\;",
        r"\:",
        r"\!",
        r"\ ",
        r"\quad",
        r"\qquad",
        r"\enspace",
        r"\thinspace",
        r"\medspace",
        r"\thickspace",
        r"\negthinspace",
        r"\negmedspace",
        r"\negthickspace",
        r"\limits",
        r"\nolimits",
        r"\displaystyle",
        r"\textstyle",
        r"\scriptstyle",
        r"\scriptscriptstyle",
        r"\rm",
        r"\bf",
        r"\it",
        r"\cal",
        r"\sf",
        r"\tt",
        r"\tiny",
        r"\scriptsize",
        r"\footnotesize",
        r"\small",
        r"\normalsize",
        r"\large",
        r"\Large",
        r"\LARGE",
        r"\huge",
        r"\Huge",
        r"\nonumber",
        r"\notag",
        r"\allowbreak",
        r"\centering",
        r"\relax",
    }
)

# Commands whose single mandatory argument is discarded completely (phantoms / color).
_DROP_ONE_ARG = frozenset(
    {
        r"\phantom",
        r"\hphantom",
        r"\vphantom",
        r"\color",
    }
)

# Spacing commands taking a TeX dimension or glue argument (braced like \hspace{1em}
# or unbraced like \kern2pt, \mkern-3mu, \mskip3mu plus1mu minus2mu).
_DROP_DIMEN_ARG = frozenset(
    {
        r"\hspace",
        r"\vspace",
        r"\kern",
        r"\mkern",
        r"\mskip",
        r"\hskip",
        r"\vskip",
    }
)
_GLUE_CMDS = frozenset({r"\mskip", r"\hskip", r"\vskip"})
_TEX_UNITS = frozenset(
    {"pt", "pc", "in", "bp", "cm", "mm", "dd", "cc", "sp", "em", "ex", "mu", "px"}
)

# Font/text/math-class wrappers whose single argument is unwrapped inline.
# \mathcal, \mathfrak, and \mathscr are preserved as distinct glyphs in _UNARY_CANON.
_UNWRAP_UNARY = frozenset(
    {
        r"\mathrm",
        r"\mathbf",
        r"\mathit",
        r"\mathsf",
        r"\mathtt",
        r"\mathnormal",
        r"\mathord",
        r"\mathrel",
        r"\mathbin",
        r"\mathop",
        r"\mathopen",
        r"\mathclose",
        r"\mathpunct",
        r"\mathinner",
        r"\text",
        r"\textrm",
        r"\textbf",
        r"\textit",
        r"\textsf",
        r"\texttt",
        r"\textnormal",
        r"\textup",
        r"\mbox",
        r"\hbox",
        r"\operatorname",
        r"\operatorname*",
        r"\bm",
        r"\boldsymbol",
        r"\pmb",
    }
)

# Kept unary commands (their argument is always braced in output), with alias map.
_UNARY_CANON: dict[str, str] = {
    r"\hat": r"\hat",
    r"\widehat": r"\hat",
    r"\tilde": r"\tilde",
    r"\widetilde": r"\tilde",
    r"\bar": r"\overline",
    r"\overline": r"\overline",
    r"\underline": r"\underline",
    r"\vec": r"\vec",
    r"\overrightarrow": r"\vec",
    r"\dot": r"\dot",
    r"\ddot": r"\ddot",
    r"\mathbb": r"\mathbb",
    r"\mathcal": r"\mathcal",
    r"\mathfrak": r"\mathfrak",
    r"\mathscr": r"\mathscr",
}

_FRAC_CMDS = frozenset({r"\frac", r"\dfrac", r"\tfrac", r"\cfrac"})
_BINOM_CMDS = frozenset({r"\binom", r"\tbinom", r"\dbinom"})

# Operator names written bare (no backslash) in MathWriting normalizedLabel.
_BARE_OPERATORS: dict[str, str] = {
    f"\\{name}": name
    for name in (
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "coth",
        "exp",
        "log",
        "ln",
        "lg",
        "lim",
        "limsup",
        "liminf",
        "sup",
        "inf",
        "max",
        "min",
        "arg",
        "deg",
        "det",
        "dim",
        "gcd",
        "hom",
        "ker",
        "Pr",
        "mod",
        "bmod",
        "Re",
        "Im",
        "sgn",
        "tr",
        "rank",
        "diag",
        "lcm",
    )
}

# Blackboard-bold shorthands seen in raw labels.
_BB_MACROS: dict[str, str] = {
    r"\R": "R",
    r"\Z": "Z",
    r"\N": "N",
    r"\Q": "Q",
    r"\C": "C",
}

# Zero-arg command -> canonical replacement sequence of (kind, text) items.
# Items starting with "\" are emitted as commands; otherwise as characters.
_CMD_SYNONYMS: dict[str, tuple[str, ...]] = {
    r"\leq": (r"\le",),
    r"\leqslant": (r"\le",),
    r"\geq": (r"\ge",),
    r"\geqslant": (r"\ge",),
    r"\neq": (r"\ne",),
    r"\to": (r"\rightarrow",),
    r"\gets": (r"\leftarrow",),
    r"\implies": (r"\Rightarrow",),
    r"\impliedby": (r"\Leftarrow",),
    r"\Longleftrightarrow": (r"\Leftrightarrow",),
    r"\varepsilon": (r"\epsilon",),
    r"\varrho": (r"\rho",),
    r"\vartheta": (r"\theta",),
    r"\varpi": (r"\pi",),
    r"\lvert": ("|",),
    r"\rvert": ("|",),
    r"\vert": ("|",),
    r"\mid": ("|",),
    r"\shortmid": ("|",),
    r"\lVert": ("|", "|"),
    r"\rVert": ("|", "|"),
    r"\Vert": ("|", "|"),
    r"\|": ("|", "|"),
    r"\lbrace": (r"\{",),
    r"\rbrace": (r"\}",),
    r"\ast": ("*",),
    r"\star": ("*",),
    r"\colon": (":",),
    r"\ell": ("l",),
    r"\setminus": (r"\backslash",),
    r"\smallsetminus": (r"\backslash",),
    r"\lnot": (r"\neg",),
    r"\lor": (r"\vee",),
    r"\land": (r"\wedge",),
    r"\varnothing": (r"\emptyset",),
    r"\ldots": (".", ".", "."),
    r"\dots": (".", ".", "."),
    r"\dotsc": (".", ".", "."),
    r"\dotsb": (".", ".", "."),
    r"\dotsm": (".", ".", "."),
    r"\dotsi": (".", ".", "."),
    r"\dotso": (".", ".", "."),
    r"\cdots": (r"\cdot", r"\cdot", r"\cdot"),
    r"\cdotp": (r"\cdot",),
    r"\centerdot": (r"\cdot",),
    r"\lt": ("<",),
    r"\gt": (">",),
    r"\le": (r"\le",),
    r"\ge": (r"\ge",),
    r"\ne": (r"\ne",),
}

# Matrix-like environments mapped to (left_delim, right_delim) around \begin{matrix}...\end{matrix}.
# Delimiters are sequences of raw token strings (e.g. ("(",) or (r"\{",) or ("|", "|")).
_MATRIX_ENVS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "matrix": ((), ()),
    "matrix*": ((), ()),
    "smallmatrix": ((), ()),
    "array": ((), ()),
    "pmatrix": (("(",), (")",)),
    "pmatrix*": (("(",), (")",)),
    "bmatrix": (("[",), ("]",)),
    "bmatrix*": (("[",), ("]",)),
    "Bmatrix": ((r"\{",), (r"\}",)),
    "Bmatrix*": ((r"\{",), (r"\}",)),
    "vmatrix": (("|",), ("|",)),
    "vmatrix*": (("|",), ("|",)),
    "Vmatrix": (("|", "|"), ("|", "|")),
    "Vmatrix*": (("|", "|"), ("|", "|")),
    "cases": ((r"\{",), ()),
}

# Known zero-argument math symbols (Greek letters, relations, binary/big operators,
# arrows, delimiters, misc symbols). A following ``{...}`` is a regular group, NOT a
# command argument — whereas unknown commands outside all tables preserve braced args.
_ZERO_ARG_SYMBOLS: frozenset[str] = frozenset(
    {
        # Lowercase & uppercase Greek
        r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon",
        r"\zeta", r"\eta", r"\theta", r"\vartheta", r"\iota", r"\kappa",
        r"\varkappa", r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi",
        r"\rho", r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon",
        r"\phi", r"\varphi", r"\chi", r"\psi", r"\omega",
        r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi",
        r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi", r"\Omega",
        # Big operators
        r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\iiint", r"\iiiint",
        r"\oint", r"\bigcap", r"\bigcup", r"\bigoplus", r"\bigotimes", r"\bigodot",
        r"\biguplus", r"\bigsqcup", r"\bigwedge", r"\bigvee",
        # Binary operators
        r"\pm", r"\mp", r"\times", r"\div", r"\cdot", r"\circ", r"\bullet",
        r"\cap", r"\cup", r"\uplus", r"\sqcap", r"\sqcup", r"\vee", r"\wedge",
        r"\oplus", r"\ominus", r"\otimes", r"\oslash", r"\odot", r"\dagger",
        r"\ddagger", r"\amalg", r"\wr", r"\diamond", r"\triangleleft", r"\triangleright",
        r"\bigtriangleup", r"\bigtriangledown", r"\ltimes", r"\rtimes",
        r"\boxplus", r"\boxminus", r"\boxtimes", r"\boxdot", r"\backslash",
        # Relations
        r"\le", r"\ge", r"\ne", r"\equiv", r"\approx", r"\sim", r"\simeq",
        r"\cong", r"\propto", r"\asymp", r"\doteq", r"\ll", r"\gg", r"\lll", r"\ggg",
        r"\prec", r"\preceq", r"\succ", r"\succeq", r"\subset", r"\subseteq",
        r"\subsetneq", r"\supset", r"\supseteq", r"\supsetneq", r"\sqsubset",
        r"\sqsubseteq", r"\sqsupset", r"\sqsupseteq", r"\in", r"\notin", r"\ni",
        r"\vdash", r"\dashv", r"\vDash", r"\Vdash", r"\models", r"\perp",
        r"\parallel", r"\bowtie", r"\smile", r"\frown", r"\lesssim", r"\gtrsim",
        r"\triangleq", r"\nless", r"\ngtr", r"\nleq", r"\ngeq", r"\nsim", r"\ncong",
        r"\nmid", r"\nparallel", r"\nvdash", r"\nvDash", r"\nVdash",
        # Arrows
        r"\leftarrow", r"\rightarrow", r"\leftrightarrow",
        r"\Leftarrow", r"\Rightarrow", r"\Leftrightarrow",
        r"\longleftarrow", r"\longrightarrow", r"\longleftrightarrow",
        r"\Longleftarrow", r"\Longrightarrow", r"\iff",
        r"\mapsto", r"\longmapsto", r"\hookrightarrow", r"\hookleftarrow",
        r"\uparrow", r"\downarrow", r"\updownarrow",
        r"\Uparrow", r"\Downarrow", r"\Updownarrow",
        r"\nearrow", r"\searrow", r"\swarrow", r"\nwarrow",
        r"\rightharpoonup", r"\rightharpoondown", r"\leftharpoonup", r"\leftharpoondown",
        r"\rightleftharpoons", r"\leftrightharpoons",
        r"\rightrightarrows", r"\leftleftarrows", r"\leftrightarrows", r"\rightleftarrows",
        r"\twoheadrightarrow", r"\twoheadleftarrow",
        r"\nleftarrow", r"\nrightarrow", r"\nleftrightarrow",
        r"\nLeftarrow", r"\nRightarrow", r"\nLeftrightarrow",
        # Delimiters
        r"\langle", r"\rangle", r"\lceil", r"\rceil", r"\lfloor", r"\rfloor",
        r"\ulcorner", r"\urcorner", r"\llcorner", r"\lrcorner",
        # Misc math symbols
        r"\infty", r"\partial", r"\nabla", r"\forall", r"\exists", r"\nexists",
        r"\neg", r"\emptyset", r"\aleph", r"\beth", r"\gimel", r"\daleth",
        r"\hbar", r"\hslash", r"\imath", r"\jmath", r"\wp", r"\mho",
        r"\prime", r"\backprime", r"\top", r"\bot", r"\angle", r"\measuredangle",
        r"\sphericalangle", r"\triangle", r"\square", r"\blacksquare", r"\Box",
        r"\Diamond", r"\surd", r"\flat", r"\natural", r"\sharp",
        r"\clubsuit", r"\diamondsuit", r"\heartsuit", r"\spadesuit",
        r"\therefore", r"\because", r"\vdots", r"\ddots", r"\complement",
        r"\checkmark", r"\diagup", r"\diagdown",
    }
)


# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------


class _Node:
    pass


@dataclass
class _Seq(_Node):
    items: list[_Node]


@dataclass
class _Group(_Node):
    body: _Seq


@dataclass
class _Char(_Node):
    ch: str


@dataclass
class _Cmd(_Node):
    name: str


@dataclass
class _Frac(_Node):
    num: _Seq
    den: _Seq


@dataclass
class _Sqrt(_Node):
    index: _Seq | None
    body: _Seq


@dataclass
class _Unary(_Node):
    cmd: str
    arg: _Seq


@dataclass
class _CmdCall(_Node):
    cmd: str
    opt: _Seq | None
    args: tuple[_Seq, ...]


@dataclass
class _Matrix(_Node):
    left: tuple[str, ...]
    right: tuple[str, ...]
    body: _Seq


@dataclass
class _Script(_Node):
    base: _Node
    sub: _Seq | None
    sup: _Seq | None


def _nodes_from_str(s: str) -> list[_Node]:
    return [_Char(c) for c in s]


def _nodes_from_tokens(toks: tuple[str, ...]) -> list[_Node]:
    out: list[_Node] = []
    for t in toks:
        if t.startswith("\\"):
            out.append(_Cmd(t))
        else:
            out.append(_Char(t))
    return out


# ---------------------------------------------------------------------------
# Recursive-descent parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: list[_Tok]) -> None:
        self.toks = tokens
        self.pos = 0
        self.n = len(tokens)

    def _peek(self, offset: int = 0) -> _Tok | None:
        idx = self.pos + offset
        return self.toks[idx] if 0 <= idx < self.n else None

    def _next(self) -> _Tok:
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def _consume_keyword(self, word: str) -> bool:
        """Consume an exact ASCII keyword made of ``CHAR`` tokens (case-insensitive)."""
        end = self.pos + len(word)
        if end > self.n:
            return False
        for offset, ch in enumerate(word):
            tok = self.toks[self.pos + offset]
            if tok.kind != "CHAR" or tok.value.lower() != ch:
                return False
        self.pos = end
        return True

    def _consume_single_dimen(self, *, allow_fil: bool = False) -> bool:
        """Consume an unbraced TeX dimension like ``2pt``, ``-1.5em``, ``.5ex``, ``3mu``."""
        saved = self.pos
        while self.pos < self.n and self.toks[self.pos].kind == "CHAR" and self.toks[self.pos].value in "+-":
            self.pos += 1

        has_digit = False
        while self.pos < self.n and self.toks[self.pos].kind == "CHAR" and self.toks[self.pos].value.isdigit():
            has_digit = True
            self.pos += 1
        if self.pos < self.n and self.toks[self.pos].kind == "CHAR" and self.toks[self.pos].value in ".,":
            self.pos += 1
            while self.pos < self.n and self.toks[self.pos].kind == "CHAR" and self.toks[self.pos].value.isdigit():
                has_digit = True
                self.pos += 1

        if not has_digit:
            self.pos = saved
            return False

        if allow_fil and self._consume_keyword("fil"):
            # Consume optional extra 'l's for fill / filll
            for _ in range(2):
                nxt = self._peek()
                if nxt is not None and nxt.kind == "CHAR" and nxt.value.lower() == "l":
                    self.pos += 1
                else:
                    break
            return True

        # Optional 'true' prefix before standard 2-letter TeX unit
        before_true = self.pos
        self._consume_keyword("true")
        if self.pos + 1 < self.n:
            t1, t2 = self.toks[self.pos], self.toks[self.pos + 1]
            if t1.kind == "CHAR" and t2.kind == "CHAR":
                unit = (t1.value + t2.value).lower()
                if unit in _TEX_UNITS:
                    self.pos += 2
                    return True
        self.pos = before_true
        self.pos = saved
        return False

    def _consume_dimen_arg(self, cmd: str) -> None:
        """Consume a braced or unbraced dimension/glue argument after a spacing command."""
        if cmd in (r"\hspace", r"\vspace"):
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == "*":
                self._next()
        tok = self._peek()
        if tok is None or tok.kind == "RBRACE":
            return
        if tok.kind == "LBRACE":
            self._parse_arg()
            return
        if self._consume_single_dimen(allow_fil=False):
            if cmd in _GLUE_CMDS:
                for kw in ("plus", "minus"):
                    saved = self.pos
                    if self._consume_keyword(kw) and self._consume_single_dimen(allow_fil=True):
                        continue
                    self.pos = saved
            return
        # Fallback for dimension register commands (e.g. \kern\medskipamount) or bare 0.
        self._parse_arg()

    def _skip_dropped(self) -> None:
        """Advance past dropped zero-arg commands, spacing dimens, and tildes."""
        while self.pos < self.n:
            tok = self.toks[self.pos]
            if tok.kind == "TILDE":
                self.pos += 1
            elif tok.kind == "CMD" and tok.value in _DROP_ZERO_ARG:
                self.pos += 1
            elif tok.kind == "CMD" and tok.value in _DROP_DIMEN_ARG:
                self.pos += 1
                self._consume_dimen_arg(tok.value)
            elif tok.kind == "CMD" and tok.value in _DELIM_SIZING:
                self.pos += 1
            elif tok.kind == "CMD" and tok.value in _DELIM_EXTENSIBLE:
                self.pos += 1
                nxt = self._peek()
                if nxt is not None and nxt.kind == "CHAR" and nxt.value == ".":
                    self.pos += 1
            else:
                break

    def _read_braced_text(self) -> str | None:
        """Read ``{literal}`` as plain text (for \\begin{...}, \\end{...}, array colspec)."""
        if self._peek() is None or self._peek().kind != "LBRACE":  # type: ignore[union-attr]
            return None
        self._next()
        depth = 1
        parts: list[str] = []
        while self.pos < self.n and depth > 0:
            t = self._next()
            if t.kind == "LBRACE":
                depth += 1
                parts.append("{")
            elif t.kind == "RBRACE":
                depth -= 1
                if depth > 0:
                    parts.append("}")
            else:
                parts.append(t.value)
        return "".join(parts)

    def _peek_is_end(self, env_name: str | None) -> bool:
        tok = self._peek()
        if tok is None or tok.kind != "CMD" or tok.value != r"\end":
            return False
        if env_name is None:
            return False
        # Peek inside {name} without consuming
        if self.pos + 1 >= self.n or self.toks[self.pos + 1].kind != "LBRACE":
            return False
        parts: list[str] = []
        j = self.pos + 2
        while j < self.n and self.toks[j].kind != "RBRACE":
            parts.append(self.toks[j].value)
            j += 1
        return "".join(parts) == env_name

    def parse_seq(self, *, stop_rbrace: bool = False, stop_env: str | None = None) -> _Seq:
        items: list[_Node] = []
        while self.pos < self.n:
            tok = self._peek()
            assert tok is not None
            if stop_rbrace and tok.kind == "RBRACE":
                self._next()
                break
            if stop_env is not None and self._peek_is_end(stop_env):
                self._next()  # \end
                self._read_braced_text()
                break
            # Orphan closing brace at top-level or inside env: skip cleanly.
            if tok.kind == "RBRACE":
                self._next()
                continue
            atom = self._parse_atom()
            if atom is None:
                continue
            atom = self._parse_scripts(atom)
            items.append(atom)
        return self._resolve_infix(_Seq(items))

    def _resolve_infix(self, seq: _Seq) -> _Seq:
        """Convert TeX infix ``\\over`` / ``\\choose`` within a sequence or matrix cell."""
        items = seq.items
        if not any(isinstance(n, _Cmd) and n.name in (r"\over", r"\choose") for n in items):
            return seq
        # Split by matrix delimiters (& and \\) so \over only applies inside a cell.
        out: list[_Node] = []
        cell: list[_Node] = []

        def flush_cell() -> None:
            if not cell:
                return
            for idx, node in enumerate(cell):
                if isinstance(node, _Cmd) and node.name in (r"\over", r"\choose"):
                    left = _Seq(cell[:idx])
                    right = _Seq(cell[idx + 1 :])
                    if node.name == r"\over":
                        out.append(_Frac(left, right))
                    else:
                        out.append(_Matrix(("(",), (")",), _Seq([*left.items, _Cmd(r"\\"), *right.items])))
                    return
            out.extend(cell)

        for node in items:
            if (isinstance(node, _Char) and node.ch == "&") or (
                isinstance(node, _Cmd) and node.name == r"\\"
            ):
                flush_cell()
                cell = []
                out.append(node)
            else:
                cell.append(node)
        flush_cell()
        return _Seq(out)

    def _parse_arg(self) -> _Seq:
        """Read one mandatory TeX argument as a ``_Seq``."""
        self._skip_dropped()
        tok = self._peek()
        if tok is None or tok.kind == "RBRACE":
            return _Seq([])
        if tok.kind == "LBRACE":
            self._next()
            return self.parse_seq(stop_rbrace=True)
        atom = self._parse_atom()
        if atom is None:
            return _Seq([])
        return _Seq([atom])

    def _parse_optional_brackets(self) -> _Seq | None:
        """Read optional ``[...]`` argument if present."""
        self._skip_dropped()
        tok = self._peek()
        if tok is None or tok.kind != "CHAR" or tok.value != "[":
            return None
        self._next()  # consume '['
        items: list[_Node] = []
        bracket_depth = 1
        while self.pos < self.n and bracket_depth > 0:
            t = self._peek()
            assert t is not None
            if t.kind == "CHAR" and t.value == "]":
                bracket_depth -= 1
                self._next()
                if bracket_depth == 0:
                    break
                items.append(_Char("]"))
                continue
            if t.kind == "CHAR" and t.value == "[":
                bracket_depth += 1
                self._next()
                items.append(_Char("["))
                continue
            if t.kind == "RBRACE":
                break
            atom = self._parse_atom()
            if atom is None:
                continue
            atom = self._parse_scripts(atom)
            items.append(atom)
        return self._resolve_infix(_Seq(items))

    def _parse_atom(self) -> _Node | None:
        tok = self._peek()
        if tok is None:
            return None

        if tok.kind == "TILDE":
            self._next()
            return None

        if tok.kind == "LBRACE":
            self._next()
            body = self.parse_seq(stop_rbrace=True)
            return _Group(body)

        if tok.kind == "PRIME":
            # Bare prime with no base (e.g. inside x^{'}): convert to \prime.
            self._next()
            return _Cmd(r"\prime")

        if tok.kind in ("SUB", "SUP"):
            # Script without preceding base (e.g. _{1}X or malformed input): attach to empty seq.
            return self._parse_scripts(_Seq([]))

        if tok.kind == "CHAR":
            self._next()
            return _Char(tok.value)

        # Command token
        self._next()
        cmd = tok.value

        if cmd in _DROP_ZERO_ARG or cmd in _DELIM_SIZING:
            return None

        if cmd in _DELIM_EXTENSIBLE:
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == ".":
                self._next()
            return None

        if cmd in _DROP_DIMEN_ARG:
            self._consume_dimen_arg(cmd)
            return None

        if cmd in _DROP_ONE_ARG:
            # Consume optional * then 1 mandatory argument.
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == "*":
                self._next()
            self._parse_arg()
            return None

        if cmd == r"\\":
            # Consume optional row-spacing bracket like \\[4pt]
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == "*":
                self._next()
            # Only eat [len] if content looks like a spacing dimension (e.g. 2pt, 0.5em, -1ex)
            saved = self.pos
            opt = self._parse_optional_brackets()
            if opt is not None:
                opt_str = "".join(n.ch for n in opt.items if isinstance(n, _Char))
                if not re.fullmatch(r"[+-]?\d*(?:\.\d+)?(?:pt|em|ex|mm|cm|in|mu|bp|pc|dd|cc|sp)", opt_str):
                    self.pos = saved
            return _Cmd(r"\\")

        if cmd == r"\not":
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == "=":
                self._next()
                return _Cmd(r"\ne")
            if nxt is not None and nxt.kind == "CMD" and nxt.value == r"\in":
                self._next()
                return _Cmd(r"\notin")
            return _Cmd(cmd)

        if cmd in _FRAC_CMDS:
            num = self._parse_arg()
            den = self._parse_arg()
            return _Frac(num, den)

        if cmd in _BINOM_CMDS:
            top = self._parse_arg()
            bot = self._parse_arg()
            return _Matrix(("(",), (")",), _Seq([*top.items, _Cmd(r"\\"), *bot.items]))

        if cmd == r"\sqrt":
            idx = self._parse_optional_brackets()
            body = self._parse_arg()
            return _Sqrt(idx, body)

        if cmd in _UNARY_CANON:
            arg = self._parse_arg()
            return _Unary(_UNARY_CANON[cmd], arg)

        if cmd in _UNWRAP_UNARY:
            # Optional * after \operatorname (if tokenized separately)
            if cmd == r"\operatorname":
                nxt = self._peek()
                if nxt is not None and nxt.kind == "CHAR" and nxt.value == "*":
                    self._next()
            arg = self._parse_arg()
            return _Seq(arg.items)

        if cmd == r"\pmod":
            arg = self._parse_arg()
            return _Seq([_Char("("), *_nodes_from_str("mod"), *arg.items, _Char(")")])

        if cmd in _BARE_OPERATORS:
            return _Seq(_nodes_from_str(_BARE_OPERATORS[cmd]))

        if cmd in _BB_MACROS:
            return _Unary(r"\mathbb", _Seq([_Char(_BB_MACROS[cmd])]))

        if cmd in _CMD_SYNONYMS:
            return _Seq(_nodes_from_tokens(_CMD_SYNONYMS[cmd]))

        if cmd == r"\begin":
            env_name = self._read_braced_text() or ""
            # Optional alignment [t]/[b]/[c] + column spec {cc} for array; optional [l]/[r]/[c] for matrix*
            if env_name == "array":
                self._parse_optional_brackets()
                self._read_braced_text()
            elif env_name.endswith("*") and env_name in _MATRIX_ENVS:
                self._parse_optional_brackets()
            body = self.parse_seq(stop_env=env_name)
            if env_name in _MATRIX_ENVS:
                left, right = _MATRIX_ENVS[env_name]
                return _Matrix(left, right, body)
            # Alignment environments (aligned, align, align*, gathered, split): keep body as matrix or flat?
            if env_name in ("aligned", "align", "align*", "gathered", "gather", "gather*", "split", "eqnarray", "eqnarray*"):
                return _Matrix((), (), body)
            # Unknown environment: preserve \begin{env}...\end{env}
            return _Seq([_Cmd(f"\\begin{{{env_name}}}"), *body.items, _Cmd(f"\\end{{{env_name}}}")])

        if cmd == r"\end":
            # Unmatched \end{...}: consume its name and skip.
            self._read_braced_text()
            return None

        # Unknown alphabetic commands not in any known table (e.g. \overset, \boxed,
        # \cancel, \stackrel, \underbrace, \overbrace) preserve immediately following
        # braced arguments (and an optional [...] right before them) so distinct
        # formulas like \overset{ab}{c} and \overset{a}{bc} cannot collapse together.
        if len(cmd) > 1 and cmd[1].isalpha() and cmd not in _ZERO_ARG_SYMBOLS:
            saved = self.pos
            self._skip_dropped()
            opt: _Seq | None = None
            nxt = self._peek()
            if nxt is not None and nxt.kind == "CHAR" and nxt.value == "[":
                opt_cand = self._parse_optional_brackets()
                self._skip_dropped()
                nxt_after = self._peek()
                if nxt_after is not None and nxt_after.kind == "LBRACE":
                    opt = opt_cand
                else:
                    self.pos = saved
            args: list[_Seq] = []
            while True:
                before_arg = self.pos
                self._skip_dropped()
                nxt = self._peek()
                if nxt is not None and nxt.kind == "LBRACE":
                    self._next()
                    args.append(self.parse_seq(stop_rbrace=True))
                else:
                    self.pos = before_arg
                    break
            if args:
                return _CmdCall(cmd=cmd, opt=opt, args=tuple(args))
            self.pos = saved

        return _Cmd(cmd)

    def _parse_scripts(self, base: _Node) -> _Node:
        sub: _Seq | None = None
        sup: _Seq | None = None
        while True:
            self._skip_dropped()
            tok = self._peek()
            if tok is None:
                break
            if tok.kind == "PRIME":
                self._next()
                if sup is None:
                    sup = _Seq([_Cmd(r"\prime")])
                else:
                    sup.items.append(_Cmd(r"\prime"))
            elif tok.kind == "SUB":
                self._next()
                arg = self._parse_arg()
                if sub is None:
                    sub = arg
                else:
                    sub.items.extend(arg.items)
            elif tok.kind == "SUP":
                self._next()
                arg = self._parse_arg()
                if sup is None:
                    sup = arg
                else:
                    sup.items.extend(arg.items)
            else:
                break
        if sub is None and sup is None:
            return base
        return _Script(base=base, sub=sub, sup=sup)


# ---------------------------------------------------------------------------
# AST Normalization
# ---------------------------------------------------------------------------


def _flatten_seq(items: list[_Node]) -> list[_Node]:
    flat: list[_Node] = []
    for item in items:
        if isinstance(item, _Seq):
            flat.extend(_flatten_seq(item.items))
        elif isinstance(item, _Group):
            # A standalone { ... } not acting as a script base is redundant in MathWriting.
            flat.extend(_flatten_seq(item.body.items))
        else:
            flat.append(item)
    return flat


def _strip_trailing_matrix_newlines(items: list[_Node]) -> list[_Node]:
    """Remove trailing ``\\\\`` rows right before ``\\end{matrix}``."""
    end = len(items)
    while end > 0 and isinstance(items[end - 1], _Cmd) and items[end - 1].name == r"\\":
        end -= 1
    return items[:end]


def _normalize_seq(seq: _Seq) -> _Seq:
    out: list[_Node] = []
    for item in _flatten_seq(seq.items):
        normed = _normalize_node(item)
        if isinstance(normed, _Seq):
            out.extend(normed.items)
        else:
            out.append(normed)
    return _Seq(out)


def _normalize_node(node: _Node) -> _Node:
    if isinstance(node, _Seq):
        return _normalize_seq(node)

    if isinstance(node, _Group):
        return _normalize_seq(node.body)

    if isinstance(node, _Frac):
        return _Frac(_normalize_seq(node.num), _normalize_seq(node.den))

    if isinstance(node, _Sqrt):
        idx = _normalize_seq(node.index) if node.index is not None else None
        return _Sqrt(idx, _normalize_seq(node.body))

    if isinstance(node, _Unary):
        arg = _normalize_seq(node.arg)
        # Drop accent/style over completely empty arg? Keep if non-empty.
        return _Unary(node.cmd, arg)

    if isinstance(node, _CmdCall):
        opt = _normalize_seq(node.opt) if node.opt is not None else None
        args = tuple(_normalize_seq(arg) for arg in node.args)
        return _CmdCall(node.cmd, opt, args)

    if isinstance(node, _Matrix):
        body = _normalize_seq(node.body)
        body = _Seq(_strip_trailing_matrix_newlines(body.items))
        has_grid = any(
            (isinstance(n, _Char) and n.ch == "&") or (isinstance(n, _Cmd) and n.name == r"\\")
            for n in body.items
        )
        if not has_grid:
            # Trivial 1x1 matrix wrapper (e.g. \begin{bmatrix} -P^T | I \end{bmatrix}): unwrap.
            return _Seq(
                [*_nodes_from_tokens(node.left), *body.items, *_nodes_from_tokens(node.right)]
            )
        return _Matrix(node.left, node.right, body)

    if isinstance(node, _Script):
        sub = _normalize_seq(node.sub) if node.sub is not None else None
        sup = _normalize_seq(node.sup) if node.sup is not None else None
        if sub is not None and not sub.items:
            sub = None
        if sup is not None and not sup.items:
            sup = None

        # Normalize base. Unwrap redundant grouping around plain alphanumeric
        # identifiers ({NPV}_{0} -> NPV_{0}) or single non-script, non-delimited
        # atoms ({\tilde{C}}_{8} -> \tilde{C}_{8}), while keeping semantic groups
        # like {X_{1}}^{2}, {\Lambda^{\mu}}_{\nu}, or {(\begin{matrix}...\end{matrix})}^{-1}.
        base = node.base
        if isinstance(base, _Group):
            inner = _normalize_seq(base.body)
            if len(inner.items) == 0:
                base = _Seq([])
            elif len(inner.items) == 1 and not isinstance(inner.items[0], _Script):
                single = inner.items[0]
                if isinstance(single, _Matrix) and (single.left or single.right):
                    base = _Group(inner)
                else:
                    base = single
            elif all(isinstance(x, _Char) and x.ch.isalnum() for x in inner.items):
                base = inner
            else:
                base = _Group(inner)
        else:
            base = _normalize_node(base)

        if sub is None and sup is None:
            return base

        # Collapse nested _Script without explicit grouping (rare, e.g. from parser recovery).
        if isinstance(base, _Script):
            if base.sub is not None and sub is None:
                sub = base.sub
                if base.sup is not None:
                    sup = _Seq([*base.sup.items, *(sup.items if sup else [])])
                base = base.base
            elif base.sup is not None and sup is None:
                sup = base.sup
                if base.sub is not None:
                    sub = _Seq([*base.sub.items, *(sub.items if sub else [])])
                base = base.base

        return _Script(base=base, sub=sub, sup=sup)

    return node


# ---------------------------------------------------------------------------
# Serializer (MathWriting normalizedLabel spacing rules)
# ---------------------------------------------------------------------------


def _emit_pieces(node: _Node, pieces: list[str]) -> None:
    if isinstance(node, _Seq):
        for item in node.items:
            _emit_pieces(item, pieces)
    elif isinstance(node, _Group):
        pieces.append("{")
        _emit_pieces(node.body, pieces)
        pieces.append("}")
    elif isinstance(node, _Char):
        pieces.append(node.ch)
    elif isinstance(node, _Cmd):
        pieces.append(node.name)
    elif isinstance(node, _Frac):
        pieces.append(r"\frac")
        pieces.append("{")
        _emit_pieces(node.num, pieces)
        pieces.append("}")
        pieces.append("{")
        _emit_pieces(node.den, pieces)
        pieces.append("}")
    elif isinstance(node, _Sqrt):
        pieces.append(r"\sqrt")
        if node.index is not None:
            pieces.append("[")
            _emit_pieces(node.index, pieces)
            pieces.append("]")
        pieces.append("{")
        _emit_pieces(node.body, pieces)
        pieces.append("}")
    elif isinstance(node, _Unary):
        pieces.append(node.cmd)
        pieces.append("{")
        _emit_pieces(node.arg, pieces)
        pieces.append("}")
    elif isinstance(node, _CmdCall):
        pieces.append(node.cmd)
        if node.opt is not None:
            pieces.append("[")
            _emit_pieces(node.opt, pieces)
            pieces.append("]")
        for arg in node.args:
            pieces.append("{")
            _emit_pieces(arg, pieces)
            pieces.append("}")
    elif isinstance(node, _Matrix):
        for tok in node.left:
            pieces.append(tok)
        pieces.append(r"\begin{matrix}")
        _emit_pieces(node.body, pieces)
        pieces.append(r"\end{matrix}")
        for tok in node.right:
            pieces.append(tok)
    elif isinstance(node, _Script):
        _emit_pieces(node.base, pieces)
        if node.sub is not None:
            pieces.append("_")
            pieces.append("{")
            _emit_pieces(node.sub, pieces)
            pieces.append("}")
        if node.sup is not None:
            pieces.append("^")
            pieces.append("{")
            _emit_pieces(node.sup, pieces)
            pieces.append("}")


def _is_alpha_cmd(piece: str) -> bool:
    return len(piece) > 1 and piece[0] == "\\" and piece[1].isalpha() and not piece.endswith("}")


def _join_pieces(pieces: list[str]) -> str:
    """Join serialized pieces using MathWriting's exact minimal spacing rules:

    - A single space after an alphabetic ``\\command`` when followed by an ASCII letter.
    - A single space after ``\\\\`` (matrix row break).
    """
    if not pieces:
        return ""
    out: list[str] = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        if prev == r"\\":
            out.append(" ")
        elif _is_alpha_cmd(prev) and cur and cur[0].isascii() and cur[0].isalpha():
            out.append(" ")
        out.append(cur)
    return "".join(out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def canonicalize(latex: str) -> str:
    """Canonicalize a LaTeX math string to MathWriting ``normalizedLabel`` form.

    Parameters
    ----------
    latex:
        Raw LaTeX math expression (without outer ``$``/``\\[`` delimiters,
        though matching outer ``$...$`` / ``\\[...\\]`` are stripped safely).

    Returns
    -------
    str
        Canonical MathWriting-style LaTeX string.
    """
    if not latex:
        return ""
    s = latex.strip()
    # Strip a single matching outer math-mode wrapper if present.
    for left, right in ((r"\[", r"\]"), ("$$", "$$"), (r"\(", r"\)"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
            inner = s[len(left) : -len(right)].strip()
            if left not in inner and right not in inner:
                s = inner
                break

    tokens = _lex(s)
    ast = _Parser(tokens).parse_seq()
    norm_ast = _normalize_seq(ast)
    pieces: list[str] = []
    _emit_pieces(norm_ast, pieces)
    return _join_pieces(pieces)
