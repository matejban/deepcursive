# DeepCursive v2 / alpha1: Cursive Text Model

This document covers the cursive text backend (`deepcursive.textmodel`),
licensing constraints, general Croatian diacritic handling (`č ć š ž đ`), and
the fine-tuning workflow (`scripts/finetune_text.py`).

## 1. Model Choice & Licensing

- **Model:** `Levos06/Scrawler-open` (`bilingual` checkpoint: `u4s2` + `planner7` + `semb4` + `ctc6` + `stylecls`, ~95 MB total).
- **Installation location (never committed to git):**
  - Checkout & weights: `data/ext/Scrawler-open/`
  - Dedicated Python 3.11 environment: `data/ext/venv-text/` (separate from `.venv/`).
- **Licences:**
  - DeepCursive source code: **MIT**.
  - Scrawler-open source code: **Apache-2.0**.
  - Scrawler-open `bilingual` weights (`ckpt_dl/u4s2`, `ckpt_semb4`, `ckpt_ctc6`) and the **BRUSH** dataset (Brown University, 170 writers, 27,649 online samples, public Google Drive ZIP without registration): **CC BY-NC 4.0 + non-commercial research use only**.
  - Any weights or checkpoints fine-tuned from `bilingual` inherit the **non-commercial research only** restriction and are never shipped in the git repository (downloaded/trained locally under `$DEEPCURSIVE_DATA`).

## 2. General Multi-Document Input & Style Storage

`deepcursive.textmodel` is writer- and document-agnostic:

- `deepcursive style add <file_or_dir>... --name NAME [--pages 1-5] [--force | --append]
  [--min-width W] [--max-gap G] [--keep-drawings] [--transcriptions tr1.json ...] [--max-refs N]`
  is the single command shared with the symbol-bank/ink-import work (same flags as on
  `feat/alpha1-ink`). It cuts lines from one or multiple reMarkable vector PDFs, `.json`, `.jsonl`,
  directories and (with `deepcursive.inkio`) `.rm`/`.rmdoc`/InkML/`.xopp`, and stores them under
  `$DEEPCURSIVE_DATA/styles/NAME/`:
  - `lines.jsonl`: all cut lines, one JSON record each: `id` (`<source stem>:pPP-NNN`, unique;
    a clash on `--append` gets `<stem>~2:pPP-NNN`, `~3`...), `source`, `format`, `page`, `index`, `unit`, `bbox`,
    `strokes` (`[[x, y], ...]` per stroke, y down), optional `annotations`, and optional `text`
    (transcription, from `--transcriptions`);
  - `meta.json`: line counts (`lines`, `lines_pages`, ..., optional `max_refs`), merged into any existing symbol-bank meta;
  - for the text model: `text_style.json`, `ref_lines.jsonl` (up to `--max-refs` clean reference lines
    maximizing unique letter coverage, same record format), `ref_primary.npy`, optional
    `diacritics.json` (writer diacritic strokes, mined when transcriptions are available) and
    optional `text_ckpt.pt`. Also exports `deepcursive.textmodel.add_style_from_lines` for the
    `feat/alpha1-ink` CLI extension point.
- `deepcursive.textmodel.write_line(text, style, ...)` returns `list[Stroke]`
  (or `WriteResult` with `return_result=True`).

## 3. Croatian Diacritics (`č ć š ž đ Č Ć Š Ž Đ`)

Stock `Scrawler-open` (`bilingual`, 362 tokens) has no Croatian diacritics;
`SiteModel.clean()` silently drops them (`"Šećer, đak, žaba, čvor, ćup"`
becomes `"eer, ak, aba, vor, up"`).

### Path A — Zero-training workaround (works immediately for any new writer)
`write_line(..., diacritics="overlay")` (default when the model vocab lacks
Croatian tokens):
1. Folds missing Croatian letters to their ASCII base (`č/ć→c`, `š→s`, `ž→z`, `đ→d`).
2. Generates the line with Scrawler and inspects Scrawler's exact per-character
   `durations` array to find the point slice `[p0:p1]` of each folded letter.
3. Places a writer-mined (or fallback parametric) caron, acute, or `đ`-crossbar
   stroke directly over/across that letter.
   - *Diacritic mining note (`extract_diacritic_marks`):* when CTC forced-alignment
     `durations` are available (e.g. during `finetune_scrawler` or via
     `durations_by_id`), each target character's exact aligned point slice is used
     to locate its diacritic mark. In zero-dependency mode (when no CTC model is
     loaded), character horizontal position is estimated linearly along the line
     (`(char_idx + 0.5) / len(text)`) with aspect-ratio filtering that rejects
     flat horizontal strokes such as *t*-crossbars when searching for carons or
     acutes.

### Path B — General native diacritics (all writers, without forgetting)
Built into `deepcursive.textmodel.training` and `scripts/finetune_text.py`:
1. **Vocabulary expansion (`--expand-hr-vocab`, default on):** expands
   `SiteDenoiser` (`ec`, `ep`, `en`, keeping `null_token` at the last row) and
   `Planner.emb` by +10 tokens (`č ć š ž đ Č Ć Š Ž Đ`), initialized from their
   ASCII base-letter embeddings (`č←c`, `ć←c`, `š←s`, `ž←z`, `đ←d`) + `1e-3` noise.
2. **Anti-forgetting multi-writer replay (`--brush-dir` / `--replay-lines` + `--replay-ratio 0.5`):**
   mixes multi-writer English/Russian samples (BRUSH is downloadable directly
   from Google Drive without registration: 566.6 MB ZIP, non-commercial research
   only) with Croatian lines, pairing every sample with a *different* line of
   the same `writer_id` as reference. Because the style conditioning stays
   multi-writer, the model learns the 10 Croatian characters while preserving
   zero-shot style transfer for unseen writers.
3. **Selective-freeze / adapter mode (`--train-mode adapter` or `embeddings`):**
   freezes the ConvNeXt + BiGRU backbone and updates only character embeddings,
   style/reference cross-attention projections, and the output head (~10–15% of
   parameters), giving a low-risk alternative when replay data is not present.

## 4. Fine-Tuning Command (M4 MPS, ready once GPU is free)

Multi-document dataset loading (`deepcursive.textmodel.dataset.load_dataset` and `scripts/finetune_text.py`):
- **Line kinds (`--kinds prose [code]`) vs `--all-lines`:** transcription files may carry a per-line `kind` mapping (e.g. `"kind": {"p01-001": "prose", "p11-004": "code"}` in JSON or `"kind"` per JSONL row); lines without a `kind` default to `prose`. In `scripts/finetune_text.py` these two filters are orthogonal: `--kinds` (default `prose`) always selects which line kinds are included, while `--all-lines` only disables the clean-prose line filter (short, mostly-uppercase, or math-symbol lines). Passing `--all-lines` alone still excludes `kind: "code"` lines; add `--kinds prose code` to train on code as well. Before training starts, the script prints the active filter settings along with a per-kind and per-document summary of kept and discarded lines.
- **Unique multi-document IDs & per-document transcriptions:** when multiple line files (such as several `retci.json` files in per-document folders) are loaded together, unprefixed line IDs are automatically prefixed with their document label (`<document>:pPP-NNN`, matching `lines.jsonl` — e.g. `baze:p11-021`, `nummat:p45-012`), and transcriptions are paired per document so overlapping `pPP-NNN` IDs never collide in `--holdout-ids` or CTC duration alignment.
- **Holdout IDs (`--holdout-ids`):** accepts prefixed `<document>:pPP-NNN` IDs (recommended for multi-document runs) as well as unprefixed `pPP-NNN` IDs when unambiguous (e.g. a single document). An ambiguous unprefixed ID that matches multiple documents, or any holdout ID that matches no line in the dataset, exits with an error listing the conflicting or unmatched IDs.

Personal fine-tuning (single writer, one or more documents):

```bash
PYTHONPATH=src data/ext/venv-text/bin/python scripts/finetune_text.py \
  --name my-hand \
  --lines path/to/doc1/retci.json path/to/doc2/retci.json \
  --transcriptions path/to/doc1/transkripcija.json path/to/doc2/transkripcija.json \
  --kinds prose \
  --holdout-ids doc1:p01-005 doc2:p02-010 \
  --steps 2000 --batch-size 4 --grad-accum 4 \
  --lr 1e-4 --new-token-lr-mult 3.0 --warmup-steps 50 \
  --planner-steps 300 --sample-every 250 --save-every 250 \
  --device mps
```

General Croatian diacritic fine-tuning with BRUSH replay (for alpha1 unseen writers):

```bash
PYTHONPATH=src data/ext/venv-text/bin/python scripts/finetune_text.py \
  --name hr-base \
  --lines path/to/notes.pdf \
  --transcriptions path/to/transcriptions.json \
  --brush-dir data/ext/brush/writers \
  --replay-ratio 0.5 \
  --steps 3000 --batch-size 4 --grad-accum 4 \
  --planner-steps 400 --sample-every 300 --save-every 300 \
  --device mps
```

Resume after interruption by adding `--resume` with the same `--name`.
Progress is logged to `$DEEPCURSIVE_DATA/styles/<NAME>/loss.jsonl` and periodic
6-sentence snapshots to `$DEEPCURSIVE_DATA/styles/<NAME>/samples/step_NNNNNN.png`.
