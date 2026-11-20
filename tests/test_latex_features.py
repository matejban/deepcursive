"""LaTeX constructs of real homework: title block, numbering, references,
footnotes, tables, figures, environments, and reporting of what is not understood."""

from deepcursive.document import (
    DisplayMath,
    Figure,
    Footnote,
    Heading,
    LineBreak,
    ListBlock,
    MathRows,
    Note,
    PageBreak,
    Paragraph,
    Space,
    Table,
    Text,
    VSpace,
    plain_text,
)
from deepcursive.latex import parse_latex


def _body(src: str, preamble: str = "") -> list:
    doc = parse_latex(preamble + "\\begin{document}\n" + src + "\n\\end{document}")
    return doc.blocks


def _content(blocks):
    return [b for b in blocks if not isinstance(b, Note)]


def _notes(blocks):
    return [b.issue for b in blocks if isinstance(b, Note)]


def test_title_block_keeps_line_breaks_author_and_date():
    pre = r"\title{Prva zadaća\\ rješenja} \author{Ana \and Ivo} \date{studeni 2026}"
    blocks = _content(_body(r"\maketitle \section{Uvod} tekst", pre))
    title, author, date, sec = blocks[:4]
    assert isinstance(title, Heading) and title.level == 1
    assert title.inlines == [Text("Prva zadaća"), LineBreak(), Text("rješenja")]
    assert plain_text(author.inlines) == "Ana, Ivo"
    assert plain_text(date.inlines) == "studeni 2026"
    assert sec.level == 2 and plain_text(sec.inlines) == "1. Uvod"


def test_section_numbering_and_starred_sections():
    blocks = _content(_body(r"\section{A}\subsection{B}\subsection*{C}\subsubsection{D}\section{E}\subsection{F}"))
    assert [plain_text(b.inlines) for b in blocks] == ["1. A", "1.1. B", "C", "1.1.1. D", "2. E", "2.1. F"]


def test_equation_numbers_tags_and_references():
    src = r"""Vidi \eqref{eq:b} i \ref{eq:a}.
\begin{equation} a = 1 \label{eq:a} \end{equation}
\begin{align}
x &= 1 \nonumber \\
y &= 2 \label{eq:b} \\
z &= 3 \tag{*}
\end{align}
\[ q = 0 \]"""
    blocks = _content(_body(src))
    assert plain_text(blocks[0].inlines) == "Vidi (2) i 1."
    assert isinstance(blocks[1], DisplayMath) and blocks[1].tag == "(1)"
    rows = blocks[2]
    assert isinstance(rows, MathRows) and rows.kind == "align"
    assert rows.rows == [["x", "= 1"], ["y", "= 2"], ["z", "= 3"]]
    assert rows.tags == [None, "(2)", "(*)"]
    assert blocks[3].tag is None


def test_unknown_reference_is_written_and_reported():
    blocks = _body(r"Kao u \ref{nema}.")
    assert plain_text(_content(blocks)[0].inlines) == "Kao u (?)."
    assert [i.kind for i in _notes(blocks)] == ["unknown"]


def test_equation_with_split_has_one_number():
    src = r"""\begin{equation}\begin{split} a &= b + c \\ &= d \end{split}\label{s}\end{equation} \eqref{s}"""
    blocks = _content(_body(src))
    assert isinstance(blocks[0], MathRows) and blocks[0].block_tag == "(1)"
    assert blocks[0].rows == [["a", "= b + c"], ["", "= d"]]
    assert plain_text(blocks[1].inlines) == "(1)"


def test_gather_multline_and_eqnarray():
    src = r"""\begin{gather*} a \\ b \end{gather*}
\begin{multline} a + b \\ + c \end{multline}
\begin{eqnarray} x &=& 1 \end{eqnarray}"""
    g, m, e = _content(_body(src))
    assert (g.kind, g.rows, g.tags) == ("gather", [["a"], ["b"]], [None, None])
    assert (m.kind, m.tags) == ("multline", [None, "(1)"])
    assert (e.kind, e.rows, e.tags) == ("eqnarray", [["x", "=", "1"]], ["(2)"])


def test_footnotes_are_numbered():
    blocks = _content(_body(r"Prvo\footnote{Bilješka \emph{jedan}.} i drugo\footnote{Dva.}"))
    notes = [i for i in blocks[0].inlines if isinstance(i, Footnote)]
    assert [n.number for n in notes] == [1, 2]
    assert notes[0].inlines == (Text("Bilješka "), Text("jedan", "i"), Text("."))


def test_emphasis_styles_and_declarations():
    blocks = _content(_body(r"\textbf{a} \textit{b} \underline{c} {\bfseries d} \emph{\textbf{e}}"))
    styled = [(i.text, i.style) for i in blocks[0].inlines if isinstance(i, Text) and i.style]
    assert styled == [("a", "b"), ("b", "i"), ("c", "u"), ("d", "b"), ("e", "bi")]


def test_text_spacing_quotes_and_symbols():
    blocks = _content(_body(r"a\quad b\hspace{1cm}c ,,navodnici'' 5\,kg 50\% \& \_ \# \$ x~y \dots"))
    inl = blocks[0].inlines
    assert sum(isinstance(i, Space) for i in inl) == 2
    text = plain_text(inl)
    assert "„navodnici”" in text and "50% & _ # $" in text and "x\u00a0y" in text and "..." in text


def test_forced_line_breaks_in_text():
    blocks = _content(_body(r"prvi\\ drugi\newline treći"))
    assert blocks[0].inlines == [Text("prvi"), LineBreak(), Text("drugi"), LineBreak(), Text("treći")]


def test_tabular_with_rules_multicolumn_and_caption():
    src = r"""\begin{table}[h]
\centering
\caption{Dimenzije}\label{tab:d}
\begin{tabular}{|l|c|r|}
\hline
\multicolumn{2}{|c|}{Veličina} & Dim. \\ \hline
sila & $F$ & $MLT^{-2}$ \\
\cline{2-3}
put & $s$ & $L$ \\ \hline
\end{tabular}
\end{table}
Tablica \ref{tab:d}."""
    blocks = _content(_body(src, r"\usepackage[croatian]{babel}"))
    table = blocks[0]
    assert isinstance(table, Table)
    assert table.align == ["l", "c", "r"] and table.vrules == [1, 1, 1, 1]
    assert table.hrules == [1, 1, 0, 1] and table.clines == {2: [(1, 2)]}
    assert table.rows[0][0].span == 2 and table.rows[0][0].align == "c"
    assert plain_text(table.rows[1][2].inlines) == "$MLT^{-2}$"
    assert table.caption_above and plain_text(table.caption) == "Tablica 1: Dimenzije"
    assert plain_text(blocks[1].inlines) == "Tablica 1."


def test_p_columns_and_tabular_outside_a_float():
    blocks = _content(_body(r"\begin{center}\begin{tabular}{p{3cm}l}a & b\\ c & d\end{tabular}\end{center}"))
    table = blocks[0]
    assert table.align == ["p", "l"] and 0.2 < table.widths[0] < 0.3
    assert [[plain_text(c.inlines) for c in row] for row in table.rows] == [["a", "b"], ["c", "d"]]
    assert table.caption is None


def test_figure_is_a_placeholder_with_caption():
    src = r"""\begin{figure}\centering\includegraphics[width=0.5\textwidth]{slike/krug.png}
\caption{Shema kruga}\label{fig:k}\end{figure} Slika \ref{fig:k}."""
    blocks = _body(src)
    fig = _content(blocks)[0]
    assert isinstance(fig, Figure) and fig.what == "slike/krug.png" and abs(fig.width - 0.5) < 1e-6
    assert plain_text(fig.caption) == "Figure 1: Shema kruga"
    assert plain_text(_content(blocks)[1].inlines) == "Slika 1."
    assert [i.kind for i in _notes(blocks)] == ["placeholder"]


def test_unknown_command_and_environment_are_reported_but_text_is_kept():
    blocks = _body(r"\nepoznata{tekst} i \begin{okvir}sadržaj\end{okvir}")
    text = " ".join(plain_text(b.inlines) for b in _content(blocks))
    assert "tekst" in text and "sadržaj" in text
    assert sorted(i.kind for i in _notes(blocks)) == ["unknown", "unknown"]


def test_lists_quote_center_and_paragraph():
    src = r"""\begin{description}\item[Pojam] objašnjenje\end{description}
\begin{quote}citat\end{quote}
\begin{center}sredina\end{center}
\paragraph{Napomena.} Tekst odlomka."""
    blocks = _content(_body(src))
    assert isinstance(blocks[0], ListBlock) and blocks[0].items[0].kind == "description"
    assert blocks[0].items[0].marker == "Pojam"
    assert blocks[1].indent == 2 and blocks[2].align == "center"
    assert blocks[3].inlines[0] == Text("Napomena.", "b")


def test_vspace_newpage_and_theorems():
    pre = r"\newtheorem{zad}{Zadatak}"
    src = r"""\begin{zad}Prvi.\end{zad}\vspace{1cm}\newpage\begin{zad}[Teži]Drugi.\end{zad}
\begin{proof}Jasno.\end{proof}"""
    blocks = _content(_body(src, pre))
    assert blocks[0].inlines[0] == Text("Zadatak 1. ", "b")
    assert isinstance(blocks[1], VSpace) and isinstance(blocks[2], PageBreak)
    assert plain_text(blocks[3].inlines).startswith("Zadatak 2 (Teži). ")
    assert blocks[4].inlines[0] == Text("Proof. ", "i")


def test_bibliography_and_citations():
    src = r"""Prema \cite{knuth}.
\begin{thebibliography}{9}\bibitem{knuth} D. Knuth, TeX.\end{thebibliography}"""
    blocks = _content(_body(src, r"\usepackage[croatian]{babel}"))
    assert plain_text(blocks[0].inlines) == "Prema [1]."
    assert plain_text(blocks[1].inlines) == "Literatura"
    assert blocks[2].items[0].marker == "[1]"


def test_macros_are_expanded_in_text_and_math():
    pre = r"\newcommand{\R}{\mathbb{R}}\newcommand{\naziv}{Signali}"
    blocks = _content(_body(r"\section{\naziv} $x \in \R$", pre))
    assert plain_text(blocks[0].inlines) == "1. Signali"
    assert plain_text(blocks[1].inlines) == r"$x \in \mathbb{R}$"


def test_input_file_is_reported_as_lost():
    blocks = _body(r"tekst \input{poglavlje}")
    assert [i.kind for i in _notes(blocks)] == ["lost"]
