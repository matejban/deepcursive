from deepcursive.model.latex_tokens import BOS, EOS, UNK, LatexVocab, tokenize


def test_tokenize_commands_and_characters():
    assert tokenize(r"\frac{a}{b}") == ["\\frac", "{", "a", "}", "{", "b", "}"]
    assert tokenize(r"x_{i}^{2}") == ["x", "_", "{", "i", "}", "^", "{", "2", "}"]
    assert tokenize(r"\mathbb{R}") == ["\\mathbb{R}"]
    assert tokenize(r"\begin{matrix}a\\ b\end{matrix}") == ["\\begin{matrix}", "a", "\\\\", "b", "\\end{matrix}"]
    assert tokenize(r"\{ a \}") == ["\\{", "a", "\\}"]
    assert tokenize("a  b") == ["a", "b"]  # whitespace carries no ink
    assert tokenize("\\") == ["\\"]


def test_vocab_encode_decode_and_unknowns():
    vocab = LatexVocab.build([r"\frac{a}{b}", r"a+b"])
    ids = vocab.encode(r"\frac{a}{b}")
    assert ids[0] == BOS and ids[-1] == EOS
    assert vocab.decode(ids) == r"\frac{a}{b}"
    assert UNK in vocab.encode(r"\alpha+a")
    assert vocab.unknown_tokens(r"\alpha+a") == ["\\alpha"]
    assert LatexVocab(vocab.tokens).index == vocab.index


def test_vocab_min_count():
    vocab = LatexVocab.build(["aab", "ac"], min_count=2)
    assert "a" in vocab.index and "b" not in vocab.index
