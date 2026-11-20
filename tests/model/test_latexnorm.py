"""Unit and dataset tests for LaTeX canonicalization (deepcursive.latexnorm)."""

from __future__ import annotations

import pytest

from deepcursive import mathwriting
from deepcursive.latexnorm import canonicalize

# Table of (raw_input, expected_canonical) covering MathWriting valid patterns
# and recognizer differences documented in docs/eval-judges.md.
CANONICALIZE_CASES = [
    # Empty & whitespace
    ("", ""),
    ("   ", ""),
    ("a + b = c", "a+b=c"),
    (r"\int x \cdot dx", r"\int x\cdot dx"),
    # Outer math delimiters
    (r"\[ x^2 + 1 \]", "x^{2}+1"),
    (r"$a + b$", "a+b"),
    (r"\( y_1 \)", "y_{1}"),
    # Braces around single-token subscripts & superscripts
    ("x_1 + y^2", "x_{1}+y^{2}"),
    (r"F_x[f(x)]", "F_{x}[f(x)]"),
    (r"\int_0^\tau X(s) ds", r"\int_{0}^{\tau}X(s)ds"),
    (r"\frac{d^2x}{dt^2}", r"\frac{d^{2}x}{dt^{2}}"),
    (r"\frac1{\sqrt{\pi N}}", r"\frac{1}{\sqrt{\pi N}}"),
    (r"\sqrt[3]z", r"\sqrt[3]{z}"),
    (r"\tilde E = \underline q", r"\tilde{E}=\underline{q}"),
    # Subscript / superscript canonical order (_ before ^)
    (r"\int^T_0 dy_2 dt", r"\int_{0}^{T}dy_{2}dt"),
    (r"w^h_u", "w_{u}^{h}"),
    (r"\tilde{E}^3_i", r"\tilde{E}_{i}^{3}"),
    (r"\int^{1}_{-1} x^{-1} dx", r"\int_{-1}^{1}x^{-1}dx"),
    # Primes and combined prime + superscript
    (r"f'(x) + g''(x)", r"f^{\prime}(x)+g^{\prime\prime}(x)"),
    (r"\tfrac{\sqrt{3}}{4}a'^2", r"\frac{\sqrt{3}}{4}a^{\prime2}"),
    (r"\overline y'^i", r"\overline{y}^{\prime i}"),
    (r"\prod {A_i}'", r"\prod{A_{i}}^{\prime}"),
    # Command synonyms
    (r"a \leq b \leqslant c \geq d \geqslant e \neq f", r"a\le b\le c\ge d\ge e\ne f"),
    (r"x \not= y \not\in S", r"x\ne y\notin S"),
    (r"f: X \to Y \gets Z", r"f:X\rightarrow Y\leftarrow Z"),
    (r"\varepsilon + \varrho", r"\epsilon+\rho"),
    (r"\widehat{f}(k) + \widetilde{X} + \bar{z}", r"\hat{f}(k)+\tilde{X}+\overline{z}"),
    (r"x \ast y \star z", "x*y*z"),
    (r"p \mid n, \vert x \vert, \Vert y \Vert, \|z\|", "p|n,|x|,||y||,||z||"),
    (r"A \setminus B, \lnot P \lor Q \land R", r"A\backslash B,\neg P\vee Q\wedge R"),
    (r"\lbrace x \colon x \in \ell \rbrace", r"\{x:x\in l\}"),
    (r"(x_1, \ldots, x_n) + (y_1 + \cdots + y_n)", r"(x_{1},...,x_{n})+(y_{1}+\cdot\cdot\cdot+y_{n})"),
    (r"x_1, \dots, x_n", "x_{1},...,x_{n}"),
    # Bare function / operator names
    (r"\int_{0}^{\infty} \frac{\sin(x)}{x} dx", r"\int_{0}^{\infty}\frac{sin(x)}{x}dx"),
    (r"\cos(x) + \tan^2\theta + \log(n) + \ln(x) + \exp(t)", r"cos(x)+tan^{2}\theta+log(n)+ln(x)+exp(t)"),
    (r"\arg\max_W \lim_{n \to \infty} \det(A)", r"argmax_{W}lim_{n\rightarrow\infty}det(A)"),
    (r"(m^d)^e \mod n = m", "(m^{d})^{e}modn=m"),
    (r"\operatorname{sin}(x)", "sin(x)"),
    # Delimiter sizing & invisible delimiters
    (r"\left( \frac{a}{b} \right) + \Bigg[\frac{\alpha}{\pi}\Bigg]", r"(\frac{a}{b})+[\frac{\alpha}{\pi}]"),
    (r"\biggl|x - \sum_{n=0}^{N} x_n\biggr|", r"|x-\sum_{n=0}^{N}x_{n}|"),
    (r"\left. \frac{d}{dt} f(t) \right|_{t=0}", r"\frac{d}{dt}f(t)|_{t=0}"),
    # Matrices, arrays, binomials, trailing \\
    (r"\begin{pmatrix} k-1 \\ D-1 \end{pmatrix}", r"(\begin{matrix}k-1\\ D-1\end{matrix})"),
    (r"\begin{bmatrix} a & b \\ c & d \\ \end{bmatrix}", r"[\begin{matrix}a&b\\ c&d\end{matrix}]"),
    (r"\left[ \begin{matrix} a&b \\ c&d \end{matrix} \right]", r"[\begin{matrix}a&b\\ c&d\end{matrix}]"),
    (r"\begin{Bmatrix} 4 \\ 3 \end{Bmatrix}", r"\{\begin{matrix}4\\ 3\end{matrix}\}"),
    (r"\begin{vmatrix} a & b \\ c & d \end{vmatrix}", r"|\begin{matrix}a&b\\ c&d\end{matrix}|"),
    (r"\begin{Vmatrix} x & y \\ z & v \end{Vmatrix}", r"||\begin{matrix}x&y\\ z&v\end{matrix}||"),
    (r"\left(\begin{array}{cc} 3 & 1 \\ 2 & 0 \\ \end{array}\right)", r"(\begin{matrix}3&1\\ 2&0\end{matrix})"),
    (r"\binom{n}{k} + \tbinom nk + \dbinom{a}{b}", r"(\begin{matrix}n\\ k\end{matrix})+(\begin{matrix}n\\ k\end{matrix})+(\begin{matrix}a\\ b\end{matrix})"),
    (r"{n \choose k} = {n^{\underline{k}} \over k!}", r"(\begin{matrix}n\\ k\end{matrix})=\frac{n^{\underline{k}}}{k!}"),
    # Spacing, style wrappers, blackboard bold, calligraphic/fraktur/script
    (r"\int f \, dx \; dy \! dz \quad + \qquad x ~ y", r"\int fdxdy dz+xy".replace("dy dz", "dydz")),
    (r"\mathcal{A} + \mathbf{C} + \mathrm{Ne} + \bm{v} + \text{foo}", r"\mathcal{A}+C+Ne+v+foo"),
    (r"\mathcal L + \mathfrak{g} + \mathscr{F}", r"\mathcal{L}+\mathfrak{g}+\mathscr{F}"),
    (r"\underline{x} \in \R^n \cap \Z", r"\underline{x}\in\mathbb{R}^{n}\cap\mathbb{Z}"),
    (r"{\mathbb R}^n", r"\mathbb{R}^{n}"),
    (r"\sum\limits_{i=1}^n \displaystyle \frac{1}{i}", r"\sum_{i=1}^{n}\frac{1}{i}"),
    # Dimension/glue spacing commands (braced and unbraced)
    (r"\kern2pt x + \mkern3mu y", "x+y"),
    (r"\kern-1.5pt x + \kern .5em y + \kern{2pt}z", "x+y+z"),
    (r"\mkern -18mu a + \mskip 3mu plus 1mu minus 2mu b + \hskip 1em c", "a+b+c"),
    (r"\hspace{1em}x + \hspace*{2mm}y + \vspace{3pt}z", "x+y+z"),
    (r"x\kern1pt^2 + f\mkern-2mu'(x)", r"x^{2}+f^{\prime}(x)"),
    # Unknown commands preserve braced arguments
    (r"\overset{ab}{c}", r"\overset{ab}{c}"),
    (r"\overset{a}{bc}", r"\overset{a}{bc}"),
    (r"\boxed{x + y}", r"\boxed{x+y}"),
    (r"\cancel{x} + \stackrel{?}{=}", r"\cancel{x}+\stackrel{?}{=}"),
    (r"\underbrace{a + b}_{n} + \overbrace{x + y}^{k}", r"\underbrace{a+b}_{n}+\overbrace{x+y}^{k}"),
    (r"\underbrace{ab}_{n}", r"\underbrace{ab}_{n}"),
    (r"\xrightarrow[below]{above}", r"\xrightarrow[below]{above}"),
    # Known zero-arg symbols still unwrap redundant braces around following expressions
    (r"\int{P dV} + \frac{\partial}{\partial{c}}f", r"\int PdV+\frac{\partial}{\partial c}f"),
    (r"\{\{1,2\}\}", r"\{\{1,2\}\}"),
    # Redundant braces vs semantic tensor/power groups
    (r"{\tilde{C}}_{8} + 0\leq{k}\leq{n}", r"\tilde{C}_{8}+0\le k\le n"),
    (r"{NPV}_{0} < 0", "NPV_{0}<0"),
    (r"A = {X_{1}}^{2}", "A={X_{1}}^{2}"),
    (r"f(x) = \prod_i^{}(x + \alpha_i)", r"f(x)=\prod_{i}(x+\alpha_{i})"),
]


@pytest.mark.parametrize("raw,expected", CANONICALIZE_CASES)
def test_canonicalize_table(raw: str, expected: str):
    got = canonicalize(raw)
    assert got == expected
    # Strict idempotence on every output
    assert canonicalize(got) == got


@pytest.mark.parametrize(
    "gt,pred",
    [
        (r"\xi_{[t]}=(\xi_{1},...,\xi_{t})", r"\xi_{[t]}=( \xi_1, \ldots, \xi_t)"),
        (r"(\begin{matrix}k-1\\ D-1\end{matrix})", r"\begin{pmatrix}k-1\\ D-1 \end{pmatrix}"),
        (r"[\begin{matrix}a&b\\ c&d\\ \end{matrix}]", r"\left[ \begin{matrix} a&b \\ c&d \end{matrix} \right]"),
        (r"\int_{0}^{\infty}\frac{sin(x)}{x}dx", r"\int_{0}^{ \infty} \frac{ \sin(x)}{x}dx"),
        (r"\sum_{0\le k\le n}(\begin{matrix}n\\ k\end{matrix})=2^{n}", r"\sum_{0 \leq k \leq n}( \begin{matrix}n\\ k \end{matrix})=2^{n}"),
        (r"F_{x}[f(x)]", r"F_x[f(x)]"),
        (r"\hat{f}(k)", r"\widehat{f}(k)"),
    ],
)
def test_canonicalize_judge_equivalent_pairs(gt: str, pred: str):
    """All 7 equivalence pairs documented in docs/eval-judges.md must collapse identically."""
    assert canonicalize(gt) == canonicalize(pred)


def test_canonicalize_preserves_meaningful_distinctions():
    """Semantically distinct expressions must remain distinct."""
    assert canonicalize(r"\phi") != canonicalize(r"\varphi")
    assert canonicalize(r"a \cdot b") != canonicalize(r"a \times b")
    assert canonicalize(r"\overline{z}=1-i\sqrt{\nu}") != canonicalize(r"\overline{z}=1-i\sqrt{v}")
    assert canonicalize(r"x_{1}") != canonicalize(r"x^{1}")
    # Finding 3: unknown commands keep braced argument boundaries
    assert canonicalize(r"\overset{ab}{c}") != canonicalize(r"\overset{a}{bc}")
    assert canonicalize(r"\stackrel{ab}{c}") != canonicalize(r"\stackrel{a}{bc}")
    assert canonicalize(r"\boxed{a}+b") != canonicalize(r"\boxed{a+b}")
    assert canonicalize(r"\cancel{a}+b") != canonicalize(r"\cancel{a+b}")
    assert canonicalize(r"\underbrace{a}+b") != canonicalize(r"\underbrace{a+b}")
    assert canonicalize(r"\overbrace{a}+b") != canonicalize(r"\overbrace{a+b}")
    # Finding 4: \mathcal, \mathfrak, \mathscr are distinct from plain letters and each other;
    # \mathbf and \mathrm remain unwrapped
    assert canonicalize(r"\mathcal{L}") == r"\mathcal{L}"
    assert canonicalize(r"\mathfrak{g}") == r"\mathfrak{g}"
    assert canonicalize(r"\mathscr{F}") == r"\mathscr{F}"
    assert canonicalize(r"\mathcal{L}") != canonicalize("L")
    assert canonicalize(r"\mathfrak{g}") != canonicalize("g")
    assert canonicalize(r"\mathscr{F}") != canonicalize("F")
    assert len(
        {
            canonicalize(r"\mathbb{L}"),
            canonicalize(r"\mathcal{L}"),
            canonicalize(r"\mathfrak{L}"),
            canonicalize(r"\mathscr{L}"),
            canonicalize("L"),
        }
    ) == 5
    assert canonicalize(r"\mathbf{x}") == "x"
    assert canonicalize(r"\mathrm{x}") == "x"
    # Finding 5: unbraced dimensions after \kern / \mkern do not leak unit tokens
    assert canonicalize(r"\kern2pt x") == "x"
    assert canonicalize(r"\mkern3mu x") == "x"
    assert canonicalize(r"\kern-1.5pt x") == "x"
    assert canonicalize(r"\mkern -2mu y") == "y"


@pytest.mark.data
@pytest.mark.skipif(not mathwriting.is_available(), reason="MathWriting dataset not available")
def test_canonicalize_agreement_on_mathwriting_valid():
    """Verify >= 97% agreement and idempotence on the full MathWriting valid split."""
    paths = mathwriting.list_split("valid")
    assert len(paths) > 1000
    agree = 0
    norm_unchanged = 0
    for path in paths:
        ink = mathwriting.read_inkml(path)
        lbl = ink.annotations.get("label", "")
        norm = ink.annotations.get("normalizedLabel", "")
        cl = canonicalize(lbl)
        cn = canonicalize(norm)
        assert canonicalize(cl) == cl
        assert canonicalize(cn) == cn
        if cl == cn:
            agree += 1
        if cn == norm:
            norm_unchanged += 1
    assert agree / len(paths) >= 0.97
    assert norm_unchanged / len(paths) >= 0.97
