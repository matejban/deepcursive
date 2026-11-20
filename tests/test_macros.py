from deepcursive.macros import expand_macros


def test_newcommand_without_arguments():
    text, issues = expand_macros(r"\newcommand{\R}{\mathbb{R}} $x \in \R$ i $\R^n$")
    assert text.strip() == r"$x \in \mathbb{R}$ i $\mathbb{R}^n$"
    assert issues == []


def test_arguments_and_unbraced_name():
    text, _ = expand_macros(r"\newcommand\abs[1]{\left|#1\right|} $\abs{x+1} + \abs y$")
    assert text.strip() == r"$\left|x+1\right| + \left|y\right|$"


def test_optional_default_argument():
    src = r"\newcommand{\vek}[2][n]{#2_{#1}} $\vek{x}$ i $\vek[k]{y}$"
    text, _ = expand_macros(src)
    assert text.strip() == r"$x_{n}$ i $y_{k}$"


def test_renew_and_provide():
    src = (r"\newcommand{\a}{A}\renewcommand{\a}{B}\providecommand{\a}{C}"
           r"\providecommand{\b}{D} \a\b")
    text, _ = expand_macros(src)
    assert text.strip() == "BD"


def test_redefinition_applies_from_where_it_stands():
    text, _ = expand_macros(r"\newcommand{\x}{1}\x \renewcommand{\x}{2}\x")
    assert text.replace(" ", "") == "12"


def test_def_and_declare_math_operator():
    src = r"\def\pol#1#2{\frac{#1}{#2}} \DeclareMathOperator{\sgn}{sgn} $\pol ab \sgn x$"
    text, _ = expand_macros(src)
    assert text.strip() == r"$\frac{a}{b} \operatorname{sgn} x$"


def test_nested_macros_and_text_mode():
    src = r"\newcommand{\ime}{Ana}\newcommand{\pozdrav}[1]{Bok, #1!} \pozdrav{\ime}"
    text, _ = expand_macros(src)
    assert text.strip() == "Bok, Ana!"


def test_control_word_body_stays_separated_from_letters():
    text, _ = expand_macros(r"\newcommand{\e}{\varepsilon}$\e x$ $\e{}y$")
    assert r"\varepsilon x" in text and r"\varepsilon{}y" in text


def test_recursion_is_guarded():
    text, issues = expand_macros(r"\def\a{x\a} \a kraj")
    # The runaway expansion is left out (and reported), not written 20,000 times.
    assert issues and issues[0].kind == "lost"
    assert "kraj" in text
    assert len(text) < 20 and "x" not in text


def test_verbatim_is_not_expanded():
    src = "\\newcommand{\\x}{Y}\n\\begin{verbatim}\n\\x\n\\end{verbatim}\n\\x"
    text, _ = expand_macros(src)
    assert "\\begin{verbatim}\n\\x\n\\end{verbatim}" in text
    assert text.rstrip().endswith("Y")


def test_newenvironment():
    src = r"\newenvironment{zad}[1]{\textbf{Zadatak #1.}}{\par} \begin{zad}{3}Tekst\end{zad}"
    text, _ = expand_macros(src)
    assert text.strip() == r"\textbf{Zadatak 3.}Tekst\par"


def test_hash_escape_and_missing_argument():
    text, issues = expand_macros(r"\newcommand{\h}[1]{##1-#1}\h{a}")
    assert text == "#1-a"
    text, issues = expand_macros(r"\newcommand{\h}[1]{#1}" "\\h")
    assert issues and "missing argument" in issues[0].reason
