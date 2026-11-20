from deepcursive.document import CodeBlock, DisplayMath, Heading, ListBlock, Math, Paragraph, Text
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
        "DisplayMath", "DisplayMath", "DisplayMath", "DisplayMath", "ListBlock", "CodeBlock",
    ]
    title, sec, p1, p2, sub = blocks[:5]
    assert title.inlines == [Text("Bilješke")] and title.level == 1
    assert sec.level == 2 and sub.level == 3  # sections move down below the title
    assert p1.inlines == [Text("Tekst s "), Math("x^2"), Text(" i "), Math("y"), Text(", masno i koso.")]
    assert p2.inlines == [Text("Drugi odlomak.")]
    assert [b.latex for b in blocks[5:9]] == ["a = b", "E = mc^2", "f = g", "= h"]
    items = blocks[9].items
    assert [(it.marker, it.level, it.inlines[0].text) for it in items] == [
        ("-", 0, "prvi"), ("-", 0, "drugi"), ("1.", 1, "ugniježđen"),
    ]
    assert blocks[10].lines == ["code here"]


def test_without_document_environment_whole_text_is_body():
    blocks = parse_latex(r"\section{A} tekst $a$").blocks
    assert isinstance(blocks[0], Heading) and blocks[0].level == 1
    assert isinstance(blocks[1], Paragraph)


def test_croatian_accent_commands():
    assert latex_to_text(r"\v{c}a\v{s}a \'cup \v z \dj ak \DJ{}ura") == "čaša ćup ž đak Đura"


def test_text_commands_dashes_and_quotes():
    assert latex_to_text(r"a--b --- ``c'' 50\% \ref{x}~d") == 'a–b — "c" 50% d'
