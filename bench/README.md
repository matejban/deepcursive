# Coverage benchmark

A fixed, hand-written list of items that touches every symbol, formula
construct and kind of text DeepCursive claims to write. Any system (generic
print renderer, personal style pack, formula model, cursive text model) writes
the same items, so a result reads as "these 14 symbols and these 3 constructs
fail". Design and metrics: decision note `2026-11-21-benchmark-pokrivenosti`
in the project vault. No runner exists yet.

## Files

| File | Items | Content |
|---|---|---|
| `symbols.tsv` | 365 | every single symbol, alone (`latex`) and in a minimal carrier formula (`carrier`) |
| `formulas.tsv` | 262 | level 1: one construct (97); level 2: two nested (55); level 3: formulas students write (60); level 4: stress (50) |
| `text_hr.tsv` | 450 | Croatian letters, digraphs, punctuation, words, joins, pangrams, sentences, numbers, inline math, markdown structure |
| `text_en.tsv` | 310 | the same for English |
| `documents/*.md` | 3 | short documents with headings, lists, a table, inline and display math, a footnote and a formula that must break |

All files are UTF-8. The `.tsv` files are tab-separated, with comment lines
starting with `#` (they state the verified coverage), then one header row,
then one item per row. `id` is stable: never renumber; retire an item by
leaving its row and adding a note, add new items at the end of their group.
Text items are written in cursive and in print; the mode is a run setting,
not a column.

### Columns

- `symbols.tsv`: `id, latex, category, carrier, in_model_vocab,
  in_model_vocab_after_rewrite, carrier_in_model_vocab, in_renderer,
  renderer_how, carrier_in_renderer, carrier_renderer_how, in_tinf_bank`.
- `formulas.tsv`: `id, level, constructs, latex, tokens_in_model_vocab,
  in_model_vocab_after_rewrite, in_renderer, renderer_how, n_tokens,
  oov_tokens`.
- `text_*.tsv`: `id, kind, text`.

Flags were computed, not written by hand (2026-11-21):

- `*_model_vocab`: every token, in the MathWriting tokenizer scheme, is in
  the formula model's 257-token vocabulary (`data/prepared/v2/meta.json`).
- `*_after_rewrite`: the same after a fixed rewrite to MathWriting label
  conventions: drop `\left`, `\right`, `\big…`, `\displaystyle`, spacing
  commands; `\to`→`\rightarrow`, `\bar`→`\overline`, `\leq`→`\le` (and the
  other synonyms), `'`→`^{\prime}`, `\ldots`→`. . .`; function names
  (`\sin`, `\log`, `\lim`, `\max`…) and `\text{}`, `\mathrm{}`,
  `\operatorname{}` spelled as letters; `pmatrix`, `bmatrix`, `vmatrix`,
  `Vmatrix`, `Bmatrix`, `cases`, `array`, `aligned` as delimiters around
  `matrix`. `oov_tokens` lists what is still missing after it.
- `in_renderer`: matplotlib mathtext lays the item out (the mathtext engine's
  own preprocessing included) and every glyph gets a handwritten stroke from
  the generic bank, a look-alike substitute or a procedural shape. `no` when
  layout fails or any glyph falls back to a font outline. `renderer_how`
  shows which kinds were used; `lookalike` can mean a different symbol (for
  example `\mathcal{A}` written as a plain `A`), so `yes` is not a pass.
  `\begin{aligned}` is handled by the document renderer, not the formula
  engine, so it is `no` here.
- `in_tinf_bank`: the personal style pack `tinf` has this exact label; other
  symbols fall back to the generic hand.

### Level 2 design

Constructs are grouped into four behaviour classes: V vertical stacks
(`frac`, `binom`, `pmatrix`, `cases`), S scripts and limits (`sup`, `sub`,
`subsup`, `sum_limits`, `int_limits`, `lim`), E enclosures (`sqrt`, `nroot`,
`\left…\right`, `abs`, `boxed`) and M marks above or below (`overline`,
`hat`, `vec`, `bar`, `tilde`, `underbrace`). Every ordered pair of classes
(outer, inner), 16 cells, has at least two items, and every construct appears
at least once as the outer and once as the inner construct. All ordered pairs
of the 21 constructs would be 420 items; the failures we expect depend on the
class (height, shrinking, bar length, marks), so covering class pairs keeps the
set small. Self-nesting deeper than two levels is in level 4.

### Level 4

`bar_length` items form graded series (1, 2, 4, 8, 16 terms) under a
fraction bar (numerator and denominator), a square root and an overline, plus
two items where a long bar is followed by more content. The largest length
that still passes is the result for that series.

## Licence

All items and documents were written for this project; nothing is copied from
MathWriting or any other dataset. They are under the repository's code
licence (MIT). Results computed with MathWriting-derived banks or weights
inherit those artefacts' licence (CC BY-NC-SA 4.0), not this one.
