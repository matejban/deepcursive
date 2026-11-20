from deepcursive.document import CodeBlock, DisplayMath, Heading, ListBlock, Math, Paragraph, Rule, Text
from deepcursive.markdown import parse_inline, parse_markdown, strip_emphasis


def test_headings_paragraphs_and_lists():
    doc = parse_markdown(
        "# Naslov\n\n## Pod\n\n### Treći\n\nPrvi red\ndrugi red.\n\n- a\n- b\n\n1. jedan\n2. dva\n"
    )
    kinds = [type(b) for b in doc.blocks]
    assert kinds == [Heading, Heading, Heading, Paragraph, ListBlock, ListBlock]
    assert [b.level for b in doc.blocks[:3]] == [1, 2, 3]
    assert doc.blocks[3].inlines == [Text("Prvi red drugi red.")]
    assert [it.marker for it in doc.blocks[4].items] == ["-", "-"]
    assert [it.marker for it in doc.blocks[5].items] == ["1.", "2."]


def test_inline_and_display_math():
    doc = parse_markdown("Neka je $x_i^2$ i \\(y\\).\n\n$$\\frac{a}{b}$$\n\n\\[\nc = d\n\\]\n")
    para, d1, d2 = doc.blocks
    assert para.inlines == [Text("Neka je "), Math("x_i^2"), Text(" i "), Math("y"), Text(".")]
    assert isinstance(d1, DisplayMath) and d1.latex == r"\frac{a}{b}"
    assert isinstance(d2, DisplayMath) and d2.latex == "c = d"


def test_dollar_amounts_are_not_math():
    assert parse_inline("cijena je 5$ ili 6 $") == [Text("cijena je 5$ ili 6 $")]


def test_emphasis_is_kept_as_style():
    assert strip_emphasis("**jako** i *koso* i `kod`") == "jako i koso i kod"
    doc = parse_markdown("Ovo je **važno**: $a$, *ovo* ne.")
    assert doc.blocks[0].inlines == [Text("Ovo je "), Text("važno", "b"), Text(": "), Math("a"), Text(", "),
                                     Text("ovo", "i"), Text(" ne.")]


def test_fenced_code_and_rule():
    doc = parse_markdown("```python\nx = 1\n  y = 2\n```\n\n---\n")
    code, rule = doc.blocks
    assert isinstance(code, CodeBlock) and code.lines == ["x = 1", "  y = 2"]
    assert isinstance(rule, Rule)


def test_nested_list_levels():
    doc = parse_markdown("- a\n  - b\n- c\n")
    assert [(it.level, it.inlines[0].text) for it in doc.blocks[0].items] == [(0, "a"), (1, "b"), (0, "c")]


def test_aligned_display_keeps_rows_and_alignment():
    doc = parse_markdown("$$\n\\begin{aligned} a &= b \\\\ &= c \\end{aligned}\n$$")
    assert [b.rows for b in doc.blocks] == [[["a", "= b"], ["", "= c"]]]
    doc = parse_markdown("$$\\begin{align} x &= 1 \\\\ y &= 2 \\end{align}$$")
    assert doc.blocks[0].tags == ["(1)", "(2)"]


def test_pipe_table():
    from deepcursive.document import Table

    doc = parse_markdown("Prije\n\n| Veličina | Dim. |\n|:---|---:|\n| sila | $MLT^{-2}$ |\n| put | $L$ |\n\nPoslije")
    table = doc.blocks[1]
    assert isinstance(table, Table) and table.align == ["l", "r"]
    assert table.hrules == [0, 1, 0, 0]
    assert [[c.inlines for c in row] for row in table.rows] == [
        [[Text("Veličina")], [Text("Dim.")]], [[Text("sila")], [Math("MLT^{-2}")]], [[Text("put")], [Math("L")]],
    ]
    assert doc.blocks[2].inlines == [Text("Poslije")]


def test_dollars_inside_inline_code_are_not_math():
    assert parse_inline("Run `$a` and `$b` now") == [Text("Run $a and $b now")]


def test_underscores_inside_inline_code_are_kept():
    assert parse_inline("metoda `__init__` i **jako**") == [Text("metoda __init__ i "), Text("jako", "b")]
    assert strip_emphasis("`__init__`") == "__init__"


def test_bracket_math_in_the_middle_of_a_line():
    assert parse_inline(r"vrijedi \[a = b\] uvijek") == [Text("vrijedi "), Math("a = b"), Text(" uvijek")]
