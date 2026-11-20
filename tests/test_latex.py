from deepcursive.document import Heading, LineBreak, Math, MathRows, Paragraph, Text
from deepcursive.latex import latex_to_text, parse_latex

DOC = r"""
\documentclass{article}
\usepackage{amsmath}
\title{Bilje\v{s}ke}
\begin{document}
\maketitle
\section{Uvod} % comment
Tekst s $x^2$ i \(y\), \textbf{masno} i \emph{koso}.

Drugi odlomak.
\subsection*{Detalji}
\[ a = b \]
\begin{equation}
  E = mc^2 \label{eq:e}
\end{equation}
\begin{align*}
  f &= g \\
    &= h
\end{align*}
\begin{itemize}
  \item prvi
  \item drugi
  \begin{enumerate}
    \item ugniježđen
  \end{enumerate}
\end{itemize}
\begin{verbatim}
code here
\end{verbatim}
\end{document}
"""


def test_parse_latex_document_structure():
    blocks = parse_latex(DOC).blocks
    kinds = [type(b).__name__ for b in blocks]
    assert kinds == [
        "Heading", "Heading", "Paragraph", "Paragraph", "Heading",
        "DisplayMath", "DisplayMath", "MathRows", "ListBlock", "CodeBlock",
    ]
    title, sec, p1, p2, sub = blocks[:5]
    assert title.inlines == [Text("Bilješke")] and title.level == 1
    assert sec.level == 2 and sub.level == 3  # sections move down below the title
    assert sec.inlines == [Text("1. Uvod")] and sub.inlines == [Text("Detalji")]  # numbered unless starred
    assert p1.inlines == [Text("Tekst s "), Math("x^2"), Text(" i "), Math("y"), Text(", "), Text("masno", "b"),
                          Text(" i "), Text("koso", "i"), Text(".")]
    assert p2.inlines == [Text("Drugi odlomak.")]
    assert [(b.latex, b.tag) for b in blocks[5:7]] == [("a = b", None), ("E = mc^2", "(1)")]
    assert blocks[7].rows == [["f", "= g"], ["", "= h"]] and blocks[7].tags == [None, None]
    items = blocks[8].items
    assert [(it.marker, it.level, it.inlines[0].text) for it in items] == [
        ("-", 0, "prvi"), ("-", 0, "drugi"), ("1.", 1, "ugniježđen"),
    ]
    assert blocks[9].lines == ["code here"]


def test_without_document_environment_whole_text_is_body():
    blocks = parse_latex(r"\section{A} tekst $a$").blocks
    assert isinstance(blocks[0], Heading) and blocks[0].level == 1
    assert isinstance(blocks[1], Paragraph)


def test_croatian_accent_commands():
    assert latex_to_text(r"\v{c}a\v{s}a \'cup \v z \dj ak \DJ{}ura") == "čaša ćup ž đak Đura"


def test_text_commands_dashes_and_quotes():
    assert latex_to_text(r"a--b --- ``c'' 50\% \ref{x}~d") == "a–b — “c” 50% (?) d"


def test_percent_inside_verbatim_is_not_a_comment():
    doc = parse_latex("\\begin{verbatim}\nx = a % b\n\\end{verbatim}\n")
    assert doc.blocks[0].lines == ["x = a % b"]


def test_comment_after_an_escaped_backslash_is_removed():
    doc = parse_latex("prvi\\\\% komentar\ndrugi 50\\% posto\n")
    text = "".join(i.text for i in doc.blocks[0].inlines if isinstance(i, Text))
    assert "komentar" not in text
    assert "50% posto" in text


def test_trailing_backslash_does_not_crash():
    assert parse_latex("tekst \\").blocks


def test_dollar_after_a_line_break_opens_math():
    doc = parse_latex(r"a\\$x$ i \$5")
    assert doc.blocks[0].inlines == [Text("a"), LineBreak(), Math("x"), Text(" i $5")]


def test_display_math_and_text_after_a_nested_list_stay_in_an_item():
    from deepcursive.document import DisplayMath, ListBlock

    doc = parse_latex(
        r"""\begin{enumerate}
\item prvi \[ a = b \] nastavak
\item drugi
  \begin{itemize} \item ugniježđen \end{itemize}
  poslije
\end{enumerate}"""
    )
    kinds = [type(b) for b in doc.blocks]
    assert kinds == [ListBlock, DisplayMath, ListBlock]
    assert doc.blocks[1].latex == "a = b"
    assert [(it.marker, it.level, it.inlines[0].text) for it in doc.blocks[0].items] == [("1.", 0, "prvi")]
    assert [(it.marker, it.level, it.inlines[0].text) for it in doc.blocks[2].items] == [
        ("", 0, "nastavak"), ("2.", 0, "drugi"), ("-", 1, "ugniježđen"), ("", 0, "poslije"),
    ]
