# Formula Recognition Judges (Evaluation Subsystem)

Offline image-to-LaTeX recognizers ("judges") used to measure legibility of
generated handwritten formulas on Apple Silicon (M4, 24 GB unified memory).

## 1. Environment Setup (`.venv-eval`)

The main project `.venv` runs Python 3.15 and contains no recognizer
dependencies. Judges run in an isolated Python 3.11 environment (`.venv-eval/`,
gitignored) via a persistent worker subprocess (`scripts/judge_worker.py`)
driven by `src/deepcursive/eval/judges.py` over line-delimited JSON on
stdin/stdout (images passed as PNG files in per-batch temporary directories).

```bash
/opt/homebrew/bin/python3.11 -m venv .venv-eval
.venv-eval/bin/pip install -r requirements-eval.txt
```

Key installed versions (`requirements-eval.txt`):

| Package | Version | Role |
|---|---|---|
| Python | 3.11.15 | Isolated eval interpreter |
| `onnxruntime` | 1.32.0 | Direct ONNX inference (CPU / CoreML providers) |
| `transformers` | 5.23.0 | Tokenizers, PyTorch fallback, Qwen3.5 classes |
| `tokenizers` | 0.23.3 | Direct `tokenizer.json` loading for Pix2Text |
| `torch` / `torchvision` | 2.15.0 / 0.29.2 | TexTeller image transform & optional PyTorch MPS |
| `huggingface_hub` | 2.4.0 | Selective weight downloads into HF cache |
| `accelerate` / `safetensors` | 1.16.0 / 0.8.0 | Ready for PyTorch / Uni-MuMER weights |

**Why not `pip install texteller` or `optimum-onnx`?**
- `texteller` pins `transformers==4.47` and drags in `ray[serve]`, `streamlit`,
  `opencv-python-headless`, and PaddleOCR dependencies.
- `optimum-onnx==0.1.0` pins `transformers<4.58.0`, which conflicts with
  `transformers>=5` required by Uni-MuMER-Qwen3.5-2B.
- Implementing greedy ONNX decoding directly on `onnxruntime.InferenceSession`
  (stateless for Pix2Text, KV-cached with active-row compaction for TexTeller's
  `decoder_model_merged.onnx`) avoids both dependency chains, downloads only
  the needed ONNX files (~1.25 GB for TexTeller, ~120 MB for Pix2Text), and
  matches PyTorch `VisionEncoderDecoderModel.generate()` token-for-token.

## 2. Speed, Device Support & Memory (Apple M4, 24 GB)

Measured on the first 16 formulas of `mathwriting-2024/valid` (`height=128`,
default line width, `batch_size=8` unless noted) after a 1-image warmup, with
no concurrent training or benchmark processes:

| Judge & Runtime | Device | Works? | Load (s) | Throughput (img/s) | Peak Worker RSS (MB) | Notes |
|---|---|---|---:|---:|---:|---|
| TexTeller 3.0 ONNX (`batch_size=8`) | CPU | Yes | 2.01 | **3.57** | 4,484 | Fastest overall; leaves GPU free |
| TexTeller 3.0 ONNX (`batch_size=4`, 60 imgs) | CPU | Yes | 2.05 | **3.34** | **3,143** | Default: 1.4 GB less RAM, ~6% slower |
| TexTeller 3.0 ONNX | CoreML | Yes | 2.21 | 1.59 | 11,983 | Avoid: recompiles/caches per KV length |
| TexTeller 3.0 PyTorch (`model.safetensors`) | CPU | Yes | 2.07 | 1.21 | 2,012 | 3× slower than ONNX CPU |
| TexTeller 3.0 PyTorch (`model.safetensors`) | MPS | Yes | 1.88 | 2.18 | 557* | Slower than ONNX CPU; *excludes Metal GPU allocs |
| Pix2Text MFR 1.5 ONNX (`batch_size=8`) | CPU | Yes | 0.21 | **11.99** | **725** | Very fast and light; ONNX-only repo |
| Pix2Text MFR 1.5 ONNX | CoreML | **No** | — | — | — | Fails with ORT CoreML error `-1` on dynamic decoder |

**Conclusion on compute device:** CPU ONNX (`CPUExecutionProvider`) is both the
fastest and safest backend for both judges on M4. At 3.34 img/s, a 200-formula
development set evaluates in ~60 seconds on CPU without touching MPS.

## 3. Accuracy Across Rasterization Settings (60 MathWriting `valid` Formulas)

Dataset slice: first 60 files of `data/mathwriting-2024/valid/` sorted by
filename (`00000b332dcd6fe5.inkml` through `01058e873802b3d2.inkml`), 881
reference tokens total under `deepcursive.model.latex_tokens.tokenize`.

**Metric (rough, pre-canonicalization):** token-level Levenshtein edit distance
over `tokenize(pred)` vs `tokenize(ref)` (which strips inter-token whitespace
without merging LaTeX commands into following letters), divided by total
reference tokens (881). `ExpRate` is the fraction of formulas with 0 token
edits. All inputs are black ink on white background from
`deepcursive.raster.rasterize`.

| Judge | Setting (`height`, `line_width`, `padding`) | Rough CER | Exact Match (ExpRate) | Speed (img/s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|
| **TexTeller 3.0 (`trim_border=False`)** | **`h192_1x` (192 px, 4.00 px, pad 0.12)** | **0.0658** | **37/60 (61.7%)** | 3.34 (`b=4`) / 3.57 (`b=8`) | 3,143 / 4,578 |
| TexTeller 3.0 (`trim_border=False`) | `h128_1x` (128 px, 2.67 px, pad 0.12) | 0.0749 | 33/60 (55.0%) | 3.56 | 4,558 |
| TexTeller 3.0 (`trim_border=False`) | `h192_1x_pad25` (192 px, 4.00 px, pad 0.25) | 0.0863 | 31/60 (51.7%) | 3.38 (`b=4`) | 3,150 |
| TexTeller 3.0 (`trim_border=False`) | `h64_1x` (64 px, 1.50 px, pad 0.12) | 0.0988 | 30/60 (50.0%) | 3.58 | 4,578 |
| TexTeller 3.0 (`trim_border=False`) | `h96_1x` (96 px, 2.00 px, pad 0.12) | 0.1044 | 29/60 (48.3%) | 3.60 | 4,578 |
| TexTeller 3.0 (`trim_border=False`) | `h128_1x_pad25` (128 px, 2.67 px, pad 0.25) | 0.1101 | 31/60 (51.7%) | 3.62 | 4,728 |
| TexTeller 3.0 (`trim_border=False`) | `h192_2x` (192 px, 8.00 px, pad 0.12) | 0.1271 | 21/60 (35.0%) | 3.27 (`b=4`) | 3,150 |
| TexTeller 3.0 (`trim_border=True`) | `h128_1x` (128 px, 2.67 px, pad 0.12) | 0.0931 | 30/60 (50.0%) | 3.54 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h128_1x_pad25` (128 px, 2.67 px, pad 0.25) | 0.0965 | 29/60 (48.3%) | 3.56 | 4,734 |
| TexTeller 3.0 (`trim_border=True`) | `h64_1x` (64 px, 1.50 px, pad 0.12) | 0.0999 | 31/60 (51.7%) | 3.51 | 4,305 |
| TexTeller 3.0 (`trim_border=True`) | `h96_1x` (96 px, 2.00 px, pad 0.12) | 0.1135 | 30/60 (50.0%) | 3.53 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h192_1x` (192 px, 4.00 px, pad 0.12) | 0.1146 | 25/60 (41.7%) | 3.47 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h64_2x` (64 px, 3.00 px, pad 0.12) | 0.1169 | 26/60 (43.3%) | 3.56 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h96_2x` (96 px, 4.00 px, pad 0.12) | 0.1180 | 23/60 (38.3%) | 3.49 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h128_2x` (128 px, 5.33 px, pad 0.12) | 0.1430 | 21/60 (35.0%) | 3.47 | 4,729 |
| TexTeller 3.0 (`trim_border=True`) | `h192_2x` (192 px, 8.00 px, pad 0.12) | 0.1430 | 19/60 (31.7%) | 3.42 | 4,729 |
| Pix2Text MFR 1.5 | `h96_1x` (96 px, 2.00 px, pad 0.12) | 0.3530 | 7/60 (11.7%) | 11.48 | 764 |
| Pix2Text MFR 1.5 | `h128_1x` (128 px, 2.67 px, pad 0.12) | 0.3644 | 5/60 (8.3%) | 10.78 | 766 |
| Pix2Text MFR 1.5 | `h64_1x` (64 px, 1.50 px, pad 0.12) | 0.3666 | 6/60 (10.0%) | 11.21 | 751 |
| Pix2Text MFR 1.5 | `h64_2x` (64 px, 3.00 px, pad 0.12) | 0.4313 | 3/60 (5.0%) | 11.88 | 764 |
| Pix2Text MFR 1.5 | `h96_2x` (96 px, 4.00 px, pad 0.12) | 0.4347 | 3/60 (5.0%) | 11.65 | 764 |
| Pix2Text MFR 1.5 | `h128_2x` (128 px, 5.33 px, pad 0.12) | 0.4858 | 2/60 (3.3%) | 10.70 | 766 |
| Pix2Text MFR 1.5 | `h192_2x` (192 px, 8.00 px, pad 0.12) | 0.4972 | 1/60 (1.7%) | 10.62 | 768 |
| Pix2Text MFR 1.5 | `h192_1x` (192 px, 4.00 px, pad 0.12) | 0.5369* | 4/60 (6.7%) | 9.38 | 768 |
| Pix2Text MFR 1.5 | `h128_1x_pad25` (128 px, 2.67 px, pad 0.25) | 0.5369* | 7/60 (11.7%) | 9.46 | 772 |

\* Pix2Text `h192_1x` and `h128_1x_pad25` each suffered a single runaway
repetition loop (`\textcircled{2}...`, ~149 extra tokens on one formula),
inflating corpus CER by ~0.17.

## 4. Sample Errors (Label → Prediction) & Canonicalization Needs

Ten representative non-exact examples from `TexTeller 3.0 (trim_border=False, h192_1x)`:

| # | Ground Truth Label | TexTeller 3.0 Prediction | Edits | Category |
|---|---|---|---:|---|
| 1 | `\xi_{[t]}=(\xi_{1},...,\xi_{t})` | `\xi_{[t]}=( \xi_1, \ldots, \xi_t)` | 7 | Equivalent: missing `{}` on 1-char scripts + `...` vs `\ldots` |
| 2 | `(\begin{matrix}k-1\\ D-1\end{matrix})` | `\begin{pmatrix}k-1\\ D-1 \end{pmatrix}` | 4 | Equivalent: `(\begin{matrix}...)` vs `\begin{pmatrix}...` |
| 3 | `[\begin{matrix}a&b\\ c&d\\ \end{matrix}]` | `\left[ \begin{matrix} a&b \\ c&d \end{matrix} \right]` | 3 | Equivalent: `\left`/`\right` + trailing `\\` in matrix |
| 4 | `\int_{0}^{\infty}\frac{sin(x)}{x}dx` | `\int_{0}^{ \infty} \frac{ \sin(x)}{x}dx` | 3 | Equivalent: `sin` vs `\sin` |
| 5 | `\sum_{0\le k\le n}(\begin{matrix}n\\ k\end{matrix})=2^{n}` | `\sum_{0 \leq k \leq n}( \begin{matrix}n\\ k \end{matrix})=2^{n}` | 2 | Equivalent: `\le` vs `\leq` |
| 6 | `F_{x}[f(x)]` | `F_x[f(x)]` | 2 | Equivalent: unbraced single-token subscript |
| 7 | `\hat{f}(k)` | `\widehat{f}(k)` | 1 | Equivalent: `\hat` vs `\widehat` |
| 8 | `\overline{z}=1-i\sqrt{\nu}` | `\overline{z}=1-i \sqrt{v}` | 1 | Genuine visual confusion (`\nu` vs `v`) |
| 9 | `r=a-\|n\|\lfloor\frac{a}{\|n\|}\rfloor` | `r=a- \ln\| \lfloor \frac{a}{ \vert n \vert} \rfloor` | 4 | Mixed: `\|` vs `\vert` (equiv.) + `\|n\|` → `\ln\|` (OCR error) |
| 10 | `Q:=\bigcup_{\sigma\in\sigma(T_{0})}Q_{\sigma}` | `Q:= \bigcup_{ \sigma \in \sigma}Q_{ \sigma}` | 7 | Genuine omission of dense `(T_{0})` in subscript |

Seven of the 23 non-exact formulas in this 60-formula slice are purely
canonicalization differences (22 of 58 total token edits); canonicalizing them
would bring human-handwriting CER down to ~0.041 and ExpRate to ~73%.

**Rules the upcoming canonicalizer should cover:**
1. Always wrap single-token subscripts/superscripts in braces (`_x` → `_{x}`, `^2` → `^{2}`) and normalize `_{a}^{b}` vs `^{b}_{a}` order.
2. Strip delimiter sizing (`\left`, `\right`, `\big`, `\Big`, etc.) and normalize matrix wrappers (`\begin{pmatrix}...\end{pmatrix}` ↔ `(\begin{matrix}...\end{matrix})`, drop trailing `\\` before `\end{matrix}`).
3. Normalize command synonyms (`\le`↔`\leq`, `\ge`↔`\geq`, `\ne`↔`\neq`, `\to`↔`\rightarrow`, `\vert`↔`|`, `...`↔`\ldots`/`\cdots`/`\dots`, `\hat`↔`\widehat`, `\tilde`↔`\widetilde`, `\bar`↔`\overline`).
4. Normalize bare vs escaped operator names (`sin`↔`\sin`, `cos`↔`\cos`, `log`↔`\log`, `exp`↔`\exp`, `lim`↔`\lim`, etc.) and strip spacing commands (`\,`, `\;`, `\!`, `\ `).

## 5. Recommendation

- **Primary dev judge:** `TexTellerJudge(device="cpu", use_onnx=True, trim_border=False, batch_size=4)` (now the class defaults). It achieves **0.0658 rough CER** (well below the 0.30 usability threshold) at **3.34 img/s** and **3.14 GB peak RSS** on CPU alone.
- **Rasterization setting:** `rasterize(strokes, height=192, padding=0.12, line_width=None)` (default 1× stroke width = 4.0 px, black ink on white with 12% white border). Doubling stroke width hurts every height across both judges because thick strokes merge tight characters.
- **Pix2Text MFR 1.5 (`Pix2TextJudge`):** fast and tiny (11–12 img/s, 0.76 GB RAM), but **0.353 rough CER** on handwritten MathWriting `valid` puts it above the 0.30 usability bar; keep only as a lightweight sanity-check/fallback judge.

## 6. Uni-MuMER-Qwen3.5-2B Compatibility Check (No Weights Downloaded)

Checked `phxember/Uni-MuMER-Qwen3.5-2B` (4.43 GB `model.safetensors`, Apache-2.0)
metadata and package compatibility without downloading weights or running inference:

- **Can share `.venv-eval`?** **Yes.** Because `.venv-eval` does not install
  `optimum-onnx` or `texteller`, it already runs `transformers==5.23.0`,
  `torch==2.15.0`, `accelerate==1.16.0`, and `safetensors==0.8.0`.
- **Verified in `.venv-eval`:** `Qwen3_5Config`,
  `Qwen3_5ForConditionalGeneration`, `Qwen3VLProcessor`, `Qwen2VLImageProcessor`,
  and `AutoConfig.from_pretrained("phxember/Uni-MuMER-Qwen3.5-2B")` all load
  without error (`model_type="qwen3_5"`).
- **What is needed to run it later (for final `test` evaluation):**
  - Download `model.safetensors` (4.43 GB) + `tokenizer.json` (20 MB) + processor/template JSONs.
  - Run via `transformers` (`Qwen3_5ForConditionalGeneration` in `bfloat16` on MPS or Colab GPU). Do **not** install `vllm` in `.venv-eval` (CUDA-oriented and requires `transformers<5`).
  - Optional: `mlx-vlm>=0.8.0` (`mlx>=0.32.4`, compatible with `transformers>=5.14.0`) for faster quantized/bf16 Apple Silicon inference.
  - Memory budget: ~6–8 GB unified memory on M4 — run only when no training process is active, or run on Colab for the one-shot 500-formula `test` table.

## 7. Known Pitfalls

1. **TexTeller `decoder_start_token_id` trap:** `OleehyO/TexTeller`'s
   `config.json` sets `decoder.decoder_start_token_id = 2` (`</s>`), which
   corrupts ONNX decoding if used directly. Both `generation_config.json` and
   PyTorch `VisionEncoderDecoderModel.generate()` start from `bos_token_id = 0`
   (`<s>`). `scripts/judge_worker.py` explicitly uses `bos_token_id = 0` and
   matches PyTorch output token-for-token.
2. **TexTeller 3.0 outer `\[ ... \]` delimiters:** TexTeller 3.0 wraps isolated
   formulas in display-math `\[ ... \]`. `TexTellerJudge` strips matching outer
   delimiters by default (`strip_delimiters=True`).
3. **TexTeller white-border trimming:** TexTeller's default `trim_white_border`
   crops ink flush to the top/left border before ViT patching and hurt CER at
   every resolution (`0.1146` vs `0.0658` at 192 px). `TexTellerJudge` defaults
   to `trim_border=False` for `rasterize()` inputs; pass `trim_border=True`
   only for uncropped page/scan crops.
4. **TexTeller test-set contamination:** Per the TexTeller 3.0 README, its
   handwritten training mixture includes public handwritten test sets. Use it
   for `valid` development/checkpoint selection only, and reserve Uni-MuMER for
   the final `test` benchmark.
5. **Pix2Text + `transformers>=5`:** `breezedeus/pix2text-mfr-1.5`'s
   `tokenizer_config.json` stores `"extra_special_tokens": {}` (dict), causing
   `TrOCRProcessor.from_pretrained` to fail under `transformers==5.x`.
   `scripts/judge_worker.py` loads `tokenizer.json` directly via `tokenizers`
   and resizes via PIL/NumPy, avoiding this breakage.
6. **CoreML ONNX provider:** Never enable `device="coreml"` for autoregressive
   decoders here — CoreML fails outright on Pix2Text and balloons TexTeller to
   12 GB RSS at half CPU speed.
