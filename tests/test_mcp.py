"""Tests for :mod:`deepcursive.mcp_tools` and ``deepcursive mcp``."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli, mcp_tools, render
from deepcursive.symbols import BANK_VERSION, SymbolBank

SAMPLE_MD = """# Naslov

Kratka bilješka s formulom $H(X) = -\\sum_x p(x) \\log p(x)$ i dijakriticima čćšžđ.
"""

SAMPLE_TEX = r"""\section{Uvod}
Vrijedi $a^2 + b^2 = c^2$.
\[
  \int_0^1 x^2 \, dx = \frac{1}{3}
\]
"""


@pytest.fixture
def fake_default_bank(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


def test_napisi_markdown_text_default_output_dir(tmp_path, monkeypatch, fake_default_bank):
    monkeypatch.chdir(tmp_path)
    res = mcp_tools.napisi(SAMPLE_MD)
    out = Path(res["putanja"])
    assert out == (tmp_path / "outputs" / "mcp" / "dokument.pdf").resolve()
    assert out.is_file()
    assert out.read_bytes().startswith(b"%PDF")
    assert res["format"] == "pdf"
    assert res["stil"] == "generic"
    assert res["stranice"] >= 1
    assert res["potezi"] > 0
    assert res["strict_ok"] is True
    assert res["upozorenja"] == []
    assert "page" in res["sazetak"] and str(out) in res["sazetak"]


def test_napisi_from_file_path_and_settings(tmp_path, fake_default_bank):
    src = tmp_path / "biljeske.tex"
    src.write_text(SAMPLE_TEX, encoding="utf-8")
    out_dir = tmp_path / "izlaz"

    res_a = mcp_tools.napisi(
        putanja=str(src),
        postavke={"layout": "compact", "slant": 6.0, "seed": 4, "grid": True, "format": "pdf"},
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    res_b = mcp_tools.napisi(
        putanja=src,
        postavke={"layout": "compact", "slant": 6.0, "seed": 4, "grid": True, "format": "pdf"},
        izlaz="drugi.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    res_c = mcp_tools.napisi(
        putanja=src,
        postavke={"layout": "airy", "slant": 0.0, "seed": 5, "grid": False},
        izlaz="treci.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )

    path_a = Path(res_a["putanja"])
    path_b = Path(res_b["putanja"])
    path_c = Path(res_c["putanja"])
    assert path_a.name == "biljeske.pdf"
    assert path_b.name == "drugi.pdf"
    assert path_a.read_bytes() == path_b.read_bytes()
    assert path_a.read_bytes() != path_c.read_bytes()


def test_napisi_rmdoc_format(tmp_path, fake_default_bank):
    pytest.importorskip("rmscene", reason="optional 'rmscene' package not installed")
    res = mcp_tools.napisi(
        SAMPLE_MD,
        postavke={"format": "rmdoc", "grid": True, "seed": 1},
        output_dir=tmp_path,
    )
    out = Path(res["putanja"])
    assert out.suffix == ".rmdoc"
    assert out.is_file()
    assert res["format"] == "rmdoc"
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert any(n.endswith(".content") for n in names)
        assert any(n.endswith(".rm") for n in names)


def test_napisi_reports_strict_warnings(tmp_path, fake_default_bank):
    bad_tex = r"\section{Test} Nepoznato \nepoznatanaredba{abc} i $\begin{tikzcd} x \end{tikzcd}$."
    res = mcp_tools.napisi(
        bad_tex,
        output_dir=tmp_path,
    )
    assert res["strict_ok"] is False
    assert len(res["upozorenja"]) >= 2
    joined = "\n".join(res["upozorenja"])
    assert "unknown" in joined
    assert "raw" in joined
    assert "strict warning" in res["sazetak"]


def test_napisi_validates_settings(tmp_path, fake_default_bank):
    with pytest.raises(ValueError, match="unknown layout"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"layout": "huge"}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="slant"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"slant": 45.0}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="seed"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"seed": -1}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="seed"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"seed": True}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="grid"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"grid": "yes"}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="format"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"format": "docx"}, output_dir=tmp_path)
    with pytest.raises(ValueError, match="unknown setting"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"nepoznato": 1}, output_dir=tmp_path)


def test_napisi_refuses_style_and_scrawler_ref_outside_sandbox(tmp_path, fake_default_bank):
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "text_style.json").write_text("{}", encoding="utf-8")
    ref_outside = outside / "ref.npy"
    np.save(ref_outside, np.zeros((3, 3), dtype=np.float32))

    for bad_style in ("../outside", "../../etc", str(outside), "a/b", "..", ".hidden", "x..y"):
        with pytest.raises(ValueError, match="not a style name"):
            mcp_tools.napisi(SAMPLE_MD, stil=bad_style, output_dir=allowed, allowed_dirs=[allowed])

    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(SAMPLE_MD, scrawler_ref=str(ref_outside), output_dir=allowed, allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(SAMPLE_MD, postavke={"scrawler_ref": str(outside)}, output_dir=allowed, allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="path traversal"):
        mcp_tools.napisi(SAMPLE_MD, scrawler_ref="../outside/ref.npy", output_dir=allowed, allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(SAMPLE_MD, scrawler_ref="~/ref.npy", output_dir=allowed, allowed_dirs=[allowed])


def test_napisi_blocks_path_traversal_and_outside_dirs(tmp_path, fake_default_bank):
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_md = outside / "secret.md"
    secret_md.write_text("# Tajna", encoding="utf-8")

    # Input traversal via '..'
    with pytest.raises(ValueError, match="path traversal"):
        mcp_tools.napisi(putanja="../outside/secret.md", output_dir=allowed, allowed_dirs=[allowed])

    # Input outside allowed roots via absolute path
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(putanja=secret_md, output_dir=allowed, allowed_dirs=[allowed])

    # Input symlink escaping allowed roots
    link_in = allowed / "link.md"
    link_in.symlink_to(secret_md)
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(putanja=link_in, output_dir=allowed, allowed_dirs=[allowed])

    # Output traversal via '..'
    with pytest.raises(ValueError, match="path traversal"):
        mcp_tools.napisi(SAMPLE_MD, izlaz="../escape.pdf", output_dir=allowed, allowed_dirs=[allowed])

    # Output outside base_output_dir via absolute path
    with pytest.raises(ValueError, match="escapes the allowed output directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz=outside / "escape.pdf", output_dir=allowed, allowed_dirs=[allowed])

    # Output symlink escaping allowed output dir
    link_out_dir = allowed / "out_link"
    link_out_dir.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes the allowed output directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz="out_link/escape.pdf", output_dir=allowed, allowed_dirs=[allowed])

    # Disallowed output extension
    with pytest.raises(ValueError, match="unsupported output extension"):
        mcp_tools.napisi(SAMPLE_MD, izlaz="evil.py", output_dir=allowed, allowed_dirs=[allowed])


def test_napisi_blocks_case_insensitive_protected_dirs_and_file_symlink(tmp_path, fake_default_bank):
    repo_root = mcp_tools.REPO_ROOT.resolve()
    outside = tmp_path / "outside"
    outside.mkdir()
    allowed = tmp_path / "workspace"
    allowed.mkdir()

    # Protected directory names in mixed/upper case (macOS APFS case-insensitive bypass)
    with pytest.raises(ValueError, match="protected directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz=".GIT/evil.pdf", output_dir=allowed, allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="protected directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz=".Venv/evil.pdf", output_dir=allowed, allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="protected directory"):
        mcp_tools.napisi(SAMPLE_MD, output_dir=repo_root / ".GIT", allowed_dirs=[repo_root])

    # Package source directory in upper/mixed case
    with pytest.raises(ValueError, match="package source directory"):
        mcp_tools.napisi(SAMPLE_MD, output_dir=repo_root / "SRC", allowed_dirs=[repo_root])
    with pytest.raises(ValueError, match="package source directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz="SRC/deepcursive/evil.pdf", output_dir=repo_root, allowed_dirs=[repo_root])

    # Output file itself is a symlink pointing outside allowed output directory
    target_outside = outside / "pwn.pdf"
    link_file = allowed / "dokument.pdf"
    link_file.symlink_to(target_outside)
    with pytest.raises(ValueError, match="escapes the allowed output directory"):
        mcp_tools.napisi(SAMPLE_MD, output_dir=allowed, allowed_dirs=[allowed])
    assert not target_outside.exists()


def test_default_allowed_roots_excludes_filesystem_root(tmp_path, monkeypatch, fake_default_bank):
    secret = tmp_path / "secret.md"
    secret.write_text("# Tajna", encoding="utf-8")
    out_dir = tmp_path / "out"

    monkeypatch.setattr(Path, "cwd", classmethod(lambda cls: Path("/")))

    roots = mcp_tools._default_allowed_roots()
    assert Path("/") not in roots

    # Reading a file outside REPO_ROOT / data_dir must be rejected when cwd is '/'
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.napisi(putanja=secret, output_dir=out_dir)

    # Default output directory falls back under REPO_ROOT, not '/outputs/mcp'
    default_out = mcp_tools._resolve_output_dir(None, roots)
    assert default_out == (mcp_tools.REPO_ROOT / mcp_tools.DEFAULT_OUTPUT_SUBDIR).resolve()

    # Explicitly passing filesystem root is rejected
    with pytest.raises(ValueError, match="filesystem root"):
        mcp_tools.napisi(SAMPLE_MD, output_dir="/")
    with pytest.raises(ValueError, match="filesystem root"):
        mcp_tools.napisi(SAMPLE_MD, output_dir=out_dir, allowed_dirs=["/"])


def test_napisi_accepts_unicode_nfd_path_under_nfc_root(tmp_path, fake_default_bank):
    nfc_root = tmp_path / unicodedata.normalize("NFC", "bilješke")
    nfc_root.mkdir()
    note = nfc_root / "test.md"
    note.write_text(SAMPLE_MD, encoding="utf-8")

    nfd_note = tmp_path / unicodedata.normalize("NFD", "bilješke") / "test.md"
    if not nfd_note.is_file():
        pytest.skip("filesystem distinguishes NFC and NFD path names")

    out_dir = nfc_root / unicodedata.normalize("NFC", "izlaž")
    nfd_izlaz = tmp_path / unicodedata.normalize("NFD", "bilješke") / unicodedata.normalize("NFD", "izlaž") / "gotovo.pdf"

    res = mcp_tools.napisi(
        putanja=nfd_note,
        izlaz=nfd_izlaz,
        output_dir=out_dir,
        allowed_dirs=[nfc_root],
    )
    assert Path(res["putanja"]).is_file()
    assert Path(res["putanja"]).read_bytes().startswith(b"%PDF")


def test_create_mcp_server_output_dir_matches_napisi(tmp_path, monkeypatch, fake_default_bank):
    class _DummyServer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tools: dict[str, object] = {}
            self.ran_transport: str | None = None

        def tool(self, *, name: str):
            def _decorator(fn):
                self.tools[name] = fn
                return fn

            return _decorator

        def run(self, *, transport: str) -> None:
            self.ran_transport = transport

    monkeypatch.setattr(mcp_tools, "require_mcp", lambda: _DummyServer)

    # output_dir outside default roots works just like napisi(output_dir=...)
    custom_out = tmp_path / "custom_out"
    server = mcp_tools.create_mcp_server(output_dir=custom_out)
    res = server.tools["napisi"](dokument=SAMPLE_MD)
    assert Path(res["putanja"]) == (custom_out / "dokument.pdf").resolve()
    assert Path(res["putanja"]).is_file()

    # Explicit allowed_dirs sandboxes both output_dir and input reads, like napisi()
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.md"
    secret.write_text("# Tajna", encoding="utf-8")

    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.create_mcp_server(output_dir=outside, allowed_dirs=[allowed])

    sandboxed = mcp_tools.create_mcp_server(output_dir=allowed / "out", allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="outside allowed directories"):
        sandboxed.tools["napisi"](putanja=str(secret))

    # Protected directory check still applies
    with pytest.raises(ValueError, match="package source directory"):
        mcp_tools.create_mcp_server(output_dir=mcp_tools.REPO_ROOT / "SRC")

    # CLI --allow-dir is additive and does not break default output_dir
    monkeypatch.chdir(allowed)
    code = cli.main(["mcp", "--allow-dir", str(outside)])
    assert code == 0


def test_napisi_never_treats_dokument_as_path(tmp_path, fake_default_bank):
    out_dir = tmp_path / "out"
    real = tmp_path / "biljeske.md"
    real.write_text("# Stvarna datoteka\n\nSadrzaj s puno teksta i formulom $x^2 + y^2 = z^2$.\n", encoding="utf-8")

    # Single-line Markdown that looks like a path or filename must be rendered as text
    res_strike = mcp_tools.napisi("~~precrtano~~", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_strike["putanja"]) == (out_dir / "dokument.pdf").resolve()
    assert Path(res_strike["putanja"]).is_file()

    res_mention = mcp_tools.napisi("Vidi biljeske.md", izlaz="mention.pdf", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_mention["putanja"]) == (out_dir / "mention.pdf").resolve()
    assert Path(res_mention["putanja"]).is_file()

    # Passing an existing file path string in 'dokument' renders the literal text, not the file
    res_lit = mcp_tools.napisi(dokument=str(real), izlaz="lit.pdf", output_dir=out_dir, allowed_dirs=[tmp_path])
    res_file = mcp_tools.napisi(putanja=str(real), izlaz="file.pdf", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_lit["putanja"]).read_bytes() != Path(res_file["putanja"]).read_bytes()

    # Path objects must be passed via 'putanja', never 'dokument'
    with pytest.raises(ValueError, match="putanja"):
        mcp_tools.napisi(dokument=real, output_dir=out_dir, allowed_dirs=[tmp_path])


def test_napisi_resolves_izlaz_relative_to_output_dir_not_cwd(tmp_path, monkeypatch, fake_default_bank):
    cwd_dir = tmp_path / "cwd"
    (cwd_dir / "docs").mkdir(parents=True)
    out_dir = tmp_path / "out"
    (out_dir / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (out_dir / "out_link").symlink_to(outside)

    monkeypatch.chdir(cwd_dir)

    # 'docs' exists in CWD, not in output_dir -> must write out_dir/docs.pdf
    res_docs = mcp_tools.napisi(SAMPLE_MD, izlaz="docs", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_docs["putanja"]) == (out_dir / "docs.pdf").resolve()

    # 'sub' exists in output_dir -> must write out_dir/sub/dokument.pdf
    res_sub = mcp_tools.napisi(SAMPLE_MD, izlaz="sub", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_sub["putanja"]) == (out_dir / "sub" / "dokument.pdf").resolve()

    # Trailing slash with dotted directory name -> must write out_dir/v1.2/dokument.pdf
    res_dotdir = mcp_tools.napisi(SAMPLE_MD, izlaz="v1.2/", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(res_dotdir["putanja"]) == (out_dir / "v1.2" / "dokument.pdf").resolve()

    # Symlink directory escaping output_dir must still be rejected
    with pytest.raises(ValueError, match="escapes the allowed output directory"):
        mcp_tools.napisi(SAMPLE_MD, izlaz="out_link", output_dir=out_dir, allowed_dirs=[tmp_path])


def test_napisi_forwards_layout_and_slant(tmp_path, monkeypatch, fake_default_bank):
    out_dir = tmp_path / "out"

    res_default = mcp_tools.napisi(SAMPLE_MD, izlaz="def.pdf", output_dir=out_dir, allowed_dirs=[tmp_path])
    res_airy = mcp_tools.napisi(
        SAMPLE_MD,
        layout="airy",
        izlaz="airy.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    res_compact_kw = mcp_tools.napisi(
        SAMPLE_MD,
        layout="compact",
        slant=0.0,
        izlaz="compact_kw.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    res_compact_cfg = mcp_tools.napisi(
        SAMPLE_MD,
        postavke={"layout": "compact", "slant": 0.0},
        izlaz="compact_cfg.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    res_slanted = mcp_tools.napisi(
        SAMPLE_MD,
        layout="compact",
        slant=14.0,
        izlaz="slanted.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )

    assert Path(res_default["putanja"]).read_bytes() == Path(res_airy["putanja"]).read_bytes()
    assert Path(res_compact_kw["putanja"]).read_bytes() == Path(res_compact_cfg["putanja"]).read_bytes()
    assert Path(res_airy["putanja"]).read_bytes() != Path(res_compact_kw["putanja"]).read_bytes()
    assert Path(res_compact_kw["putanja"]).read_bytes() != Path(res_slanted["putanja"]).read_bytes()

    with pytest.raises(ValueError, match="unknown layout"):
        mcp_tools.napisi(SAMPLE_MD, layout="invalid", output_dir=out_dir, allowed_dirs=[tmp_path])
    with pytest.raises(ValueError, match="slant"):
        mcp_tools.napisi(SAMPLE_MD, slant=45.0, output_dir=out_dir, allowed_dirs=[tmp_path])

    # Also forwarded by the MCP tool wrapper registered by create_mcp_server
    class _DummyServer:
        def __init__(self, name: str) -> None:
            self.tools: dict[str, object] = {}

        def tool(self, *, name: str):
            def _decorator(fn):
                self.tools[name] = fn
                return fn

            return _decorator

    monkeypatch.setattr(mcp_tools, "require_mcp", lambda: _DummyServer)
    srv = mcp_tools.create_mcp_server(output_dir=out_dir, allowed_dirs=[tmp_path])
    res_tool = srv.tools["napisi"](dokument=SAMPLE_MD, layout="compact", slant=14.0, izlaz="tool_slanted.pdf")
    assert Path(res_tool["putanja"]).read_bytes() == Path(res_slanted["putanja"]).read_bytes()


def test_popis_stilova_lists_all_style_kinds(tmp_path, monkeypatch, capsys, synthetic_bank):
    import numpy as np

    from deepcursive.textmodel import TextLine, save_text_style

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path))

    # 1. Personal symbol pack
    sym_dir = tmp_path / "styles" / "moj_stil"
    synthetic_bank.save(sym_dir / "bank.npz")
    (sym_dir / "meta.json").write_text(
        json.dumps({
            "version": BANK_VERSION,
            "kind": "personal",
            "symbols": len(synthetic_bank.labels()),
            "variants": len(synthetic_bank),
        }),
        encoding="utf-8",
    )

    # 2. Line-only style
    lines_dir = tmp_path / "styles" / "redci_stil"
    lines_dir.mkdir(parents=True)
    line_row = json.dumps({"id": "doc:p01-001", "strokes": [[[0.0, 0.0], [10.0, 0.0]]]})
    (lines_dir / "lines.jsonl").write_text(line_row + "\n" + line_row + "\n", encoding="utf-8")
    (lines_dir / "meta.json").write_text(json.dumps({"version": 1, "kind": "lines", "lines": 2}), encoding="utf-8")

    # 3. Combined symbol + lines style
    combo_dir = tmp_path / "styles" / "kombo_stil"
    synthetic_bank.save(combo_dir / "bank.npz")
    (combo_dir / "lines.jsonl").write_text(line_row + "\n", encoding="utf-8")
    (combo_dir / "meta.json").write_text(
        json.dumps({
            "version": BANK_VERSION,
            "kind": "personal",
            "symbols": len(synthetic_bank.labels()),
            "variants": len(synthetic_bank),
            "lines": 1,
        }),
        encoding="utf-8",
    )

    # 4. Text styles (fine-tuned and base)
    stroke = np.array([[0.0, 0.0], [8.0, 1.0], [16.0, 0.0]], dtype=np.float32)
    ref = TextLine(id="src:p01-001", strokes=[stroke], text="primjer", source="src.pdf", page=1)
    ckpt = tmp_path / "styles" / "kurziv_ft" / "ckpt.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")
    save_text_style("kurziv_ft", [ref], checkpoint=ckpt)
    save_text_style("kurziv_base", [ref])

    stilovi = mcp_tools.popis_stilova()
    by_key = {(s["ime"], s["vrsta"]): s for s in stilovi}

    assert ("moj_stil", "personal") in by_key
    assert by_key[("moj_stil", "personal")]["redci"] == 0

    assert ("redci_stil", "lines") in by_key
    assert by_key[("redci_stil", "lines")]["redci"] == 2
    assert by_key[("redci_stil", "lines")]["simboli"] == 0

    assert ("kombo_stil", "personal") in by_key
    assert by_key[("kombo_stil", "personal")]["redci"] == 1
    assert by_key[("kombo_stil", "personal")]["simboli"] == len(synthetic_bank.labels())

    assert ("kurziv_ft", "text") in by_key
    assert by_key[("kurziv_ft", "text")]["referentni_redci"] == 1
    assert by_key[("kurziv_ft", "text")]["fine_tuned"] is True

    assert ("kurziv_base", "text") in by_key
    assert by_key[("kurziv_base", "text")]["referentni_redci"] == 1
    assert by_key[("kurziv_base", "text")]["fine_tuned"] is False

    # Matches what 'deepcursive styles' prints
    assert cli.main(["styles"]) == 0
    cli_out = capsys.readouterr().out
    for name in ("moj_stil", "redci_stil", "kombo_stil", "kurziv_ft", "kurziv_base"):
        assert name in cli_out
        assert any(s["ime"] == name for s in stilovi)


def test_popis_stilova_and_dodaj_stil_stub(tmp_path, monkeypatch, synthetic_bank):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path))
    style_dir = tmp_path / "styles" / "moj_stil"
    synthetic_bank.save(style_dir / "bank.npz")
    meta = {
        "version": BANK_VERSION,
        "kind": "personal",
        "symbols": len(synthetic_bank.labels()),
        "variants": len(synthetic_bank),
    }
    (style_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    stilovi = mcp_tools.popis_stilova()
    assert len(stilovi) == 1
    assert stilovi[0]["ime"] == "moj_stil"
    assert stilovi[0]["vrsta"] == "personal"
    assert stilovi[0]["simboli"] == len(synthetic_bank.labels())
    assert stilovi[0]["varijante"] == len(synthetic_bank)

    # dodaj_stil is now implemented (no longer a stub): missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="does not exist"):
        mcp_tools.dodaj_stil("uzorak.pdf", "novi", allowed_dirs=[tmp_path, Path.cwd()])


def test_cli_mcp_fails_gracefully_when_sdk_missing(monkeypatch, capsys):
    def _missing():
        raise mcp_tools.McpUnavailable("The local MCP server requires the optional 'mcp' package.")

    monkeypatch.setattr(mcp_tools, "require_mcp", _missing)
    code = cli.main(["mcp"])
    assert code == 1
    assert "optional 'mcp' package" in capsys.readouterr().err


def test_mcp_stdio_server_end_to_end(tmp_path, synthetic_bank):
    mcp = pytest.importorskip("mcp", reason="optional 'mcp' SDK not installed in this environment")

    data_root = tmp_path / "data"
    style_dir = data_root / "styles" / "synth"
    synthetic_bank.save(style_dir / "bank.npz")
    (style_dir / "meta.json").write_text(
        json.dumps({
            "version": BANK_VERSION,
            "kind": "personal",
            "symbols": len(synthetic_bank.labels()),
            "variants": len(synthetic_bank),
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "mcp_out"

    async def _run_client() -> None:
        env = dict(os.environ)
        env["DEEPCURSIVE_DATA"] = str(data_root)
        src_dir = str(Path(mcp_tools.__file__).resolve().parents[1])
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        params = mcp.StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "deepcursive.cli",
                "mcp",
                "--output-dir",
                str(out_dir),
                "--allow-dir",
                str(tmp_path),
            ],
            env=env,
            cwd=str(tmp_path),
        )
        async with mcp.stdio_client(params) as (read_stream, write_stream):
            async with mcp.ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_res = await session.list_tools()
                tool_names = {t.name for t in tools_res.tools}
                assert {"napisi", "popis_stilova", "dodaj_stil", "stanje_stila", "stanje"} <= tool_names

                status_res = await session.call_tool("stanje", {})
                assert not getattr(status_res, "isError", False)
                status_text = "\n".join(getattr(c, "text", "") for c in status_res.content)
                assert "synth" in status_text

                styles_res = await session.call_tool("popis_stilova", {})
                assert not getattr(styles_res, "isError", False)
                styles_text = "\n".join(getattr(c, "text", "") for c in styles_res.content)
                assert "synth" in styles_text

                # Invalid dodaj_stil returns clear MCP error message instead of crashing
                err_res = await session.call_tool("dodaj_stil", {"datoteka": "a.pdf", "ime": "b"})
                assert getattr(err_res, "is_error", getattr(err_res, "isError", False))
                err_text = "\n".join(getattr(c, "text", "") for c in err_res.content)
                assert "does not exist" in err_text or "greska" in err_text

                render_res = await session.call_tool(
                    "napisi",
                    {
                        "dokument": "# Naslov\n\nTekst $x + 1$.",
                        "stil": "synth",
                        "postavke": {"seed": 2, "grid": True, "format": "pdf"},
                        "izlaz": "stdio_test.pdf",
                    },
                )
                assert not getattr(render_res, "is_error", getattr(render_res, "isError", False))
                image_blocks = [c for c in render_res.content if getattr(c, "type", None) == "image"]
                assert len(image_blocks) == 1
                assert getattr(image_blocks[0], "mime_type", getattr(image_blocks[0], "mimeType", None)) == "image/png"
                pdf_path = out_dir / "stdio_test.pdf"
                assert pdf_path.is_file()
                assert pdf_path.read_bytes().startswith(b"%PDF")
                assert (out_dir / "stdio_test.md").is_file()

    asyncio.run(_run_client())


# --------------------------------------------------------------------------
# Extended tests for mcp-beta MCP tools, style import, status, & config
# --------------------------------------------------------------------------


def _write_sample_inkml(path: Path) -> Path:
    """Write a minimal valid W3C InkML file containing one handwritten line."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<ink xmlns="http://www.w3.org/2003/InkML">
  <traceFormat>
    <channel name="X" type="decimal"/>
    <channel name="Y" type="decimal"/>
  </traceFormat>
  <trace id="t0">10 40, 18 32, 24 40, 30 35</trace>
  <trace id="t1">38 30, 40 42, 48 36, 54 40</trace>
  <trace id="t2">62 34, 68 41, 76 33, 84 40</trace>
</ink>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def _write_sample_pdf(path: Path) -> Path:
    """Write a minimal vector PDF with handwritten-style strokes via write_pdf."""
    import numpy as np

    from deepcursive.pdf import Page, write_pdf

    strokes = [
        np.array([[40.0 + i * 18.0, 80.0], [45.0 + i * 18.0, 72.0], [52.0 + i * 18.0, 82.0]], dtype=np.float64)
        for i in range(6)
    ]
    write_pdf(path, [Page(strokes)])
    return path


def test_napisi_saves_inline_source_and_builds_png_preview(tmp_path, fake_default_bank):
    out_dir = tmp_path / "mcp_out"
    payload, png_bytes = mcp_tools._napisi_with_preview(
        SAMPLE_MD,
        izgled="compact",
        sjeme=3,
        grid=True,
        izlaz="biljeska.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    pdf_path = Path(payload["putanja"])
    src_path = Path(payload["izvorna_datoteka"])
    assert pdf_path == (out_dir / "biljeska.pdf").resolve()
    assert src_path == (out_dir / "biljeska.md").resolve()
    assert pdf_path.is_file()
    assert src_path.read_text(encoding="utf-8") == SAMPLE_MD
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert 500 < len(png_bytes) < 500_000
    assert payload["pregled_png_bajtovi"] == len(png_bytes)

    # LaTeX inline input saves as .tex
    tex_payload, _ = mcp_tools._napisi_with_preview(
        SAMPLE_TEX,
        izlaz="uvod.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    assert Path(tex_payload["izvorna_datoteka"]) == (out_dir / "uvod.tex").resolve()


def test_napisi_fallbacks_for_unavailable_scrawler_model_and_cursive_text(
    tmp_path, monkeypatch, fake_default_bank
):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "empty_data"))
    out_dir = tmp_path / "out"

    res = mcp_tools.napisi(
        SAMPLE_MD,
        formule="model",
        znakovi="scrawler",
        tekst="model",
        izlaz="fallbacks.pdf",
        output_dir=out_dir,
        allowed_dirs=[tmp_path],
    )
    assert Path(res["putanja"]).is_file()
    assert res["formule"] == "mathtext"
    assert res["znakovi"] == "bank"
    joined_fb = "\n".join(res["rezerve"]).lower()
    assert "scrawler" in joined_fb
    assert "model" in joined_fb
    assert "cursive" in joined_fb or "tekst" in joined_fb


def test_dodaj_stil_from_inkml_pdf_npy_and_inline_strokes(tmp_path, monkeypatch, fake_default_bank):
    import numpy as np

    data_root = tmp_path / "data"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    workspace = tmp_path / "notes"
    workspace.mkdir()

    # 1. InkML notes file
    inkml = _write_sample_inkml(workspace / "biljeske.inkml")
    res_inkml = mcp_tools.dodaj_stil(datoteka=inkml, ime="ana", allowed_dirs=[workspace])
    assert res_inkml["ok"] is True
    assert res_inkml["ime"] == "ana"
    assert res_inkml["redci"] >= 1
    assert res_inkml["referentni_redci"] >= 1
    assert (data_root / "styles" / "ana" / "text_style.json").is_file()
    assert (data_root / "styles" / "ana" / "ref_primary.npy").is_file()
    assert (data_root / "styles" / "ana" / "lines.jsonl").is_file()

    # Duplicate without zamijeni/dodaj is rejected
    with pytest.raises(Exception, match="already"):
        mcp_tools.dodaj_stil(datoteka=inkml, ime="ana", allowed_dirs=[workspace])

    # Append adds lines
    res_append = mcp_tools.dodaj_stil(datoteka=inkml, ime="ana", dodaj=True, allowed_dirs=[workspace])
    assert res_append["redci"] >= res_inkml["redci"]

    # 2. Vector PDF (reMarkable-like)
    pdf = _write_sample_pdf(workspace / "biljeske.pdf")
    res_pdf = mcp_tools.dodaj_stil(datoteka=pdf, ime="marko", allowed_dirs=[workspace])
    assert res_pdf["ok"] is True
    assert res_pdf["redci"] >= 1
    assert (data_root / "styles" / "marko" / "text_style.json").is_file()

    # 3. Single sample line (.npy delta array)
    deltas = np.array(
        [[0.0, 0.0, 0.0], [0.2, -0.1, 0.0], [0.2, 0.1, 1.0], [0.3, 0.0, 0.0], [0.2, -0.1, 1.0]],
        dtype=np.float32,
    )
    npy_path = workspace / "redak.npy"
    np.save(npy_path, deltas)
    res_npy = mcp_tools.dodaj_stil(datoteka=npy_path, ime="iva_npy", allowed_dirs=[workspace])
    assert res_npy["ok"] is True
    assert res_npy["referentni_redci"] == 1

    # 4. Inline single sample line (uzorak_potezi)
    res_inline = mcp_tools.dodaj_stil(
        ime="petar_inline",
        uzorak_potezi=[[[0.0, 0.0], [10.0, -5.0], [20.0, 0.0]], [[25.0, -4.0], [35.0, 1.0]]],
        tekst_uzorka="primjer",
        allowed_dirs=[workspace],
    )
    assert res_inline["ok"] is True
    assert res_inline["referentni_redci"] == 1

    # Listed in popis_stilova and inspected via stanje_stila
    names = {s["ime"] for s in mcp_tools.popis_stilova()}
    assert {"ana", "marko", "iva_npy", "petar_inline"} <= names

    st = mcp_tools.stanje_stila("ana")
    assert st["postoji"] is True
    assert st["stil_teksta"]["postoji"] is True
    assert st["znakovi_formula"]["status"] in ("unavailable", "pending_on_first_use", "ready")

    # Rendering with a line/text-only style without Scrawler falls back cleanly to generic
    out_dir = tmp_path / "render_out"
    rendered = mcp_tools.napisi(SAMPLE_MD, stil="ana", output_dir=out_dir, allowed_dirs=[tmp_path])
    assert Path(rendered["putanja"]).is_file()
    assert rendered["stil"] == "generic"
    assert any("ana" in r for r in rendered["rezerve"])


def test_dodaj_stil_enforces_name_validation_and_path_sandbox(tmp_path, monkeypatch):
    from deepcursive.styles import StyleError

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = _write_sample_inkml(outside / "secret.inkml")
    ok_file = _write_sample_inkml(allowed / "ok.inkml")

    # Invalid style names (slashes, traversal, reserved, empty)
    for bad_name in ("", "generic", "../evil", "a/b", r"a\b", "bad name"):
        with pytest.raises((ValueError, StyleError)):
            mcp_tools.dodaj_stil(datoteka=ok_file, ime=bad_name, allowed_dirs=[allowed])

    # Path traversal and outside directories blocked
    with pytest.raises(ValueError, match="path traversal"):
        mcp_tools.dodaj_stil(datoteka="../outside/secret.inkml", ime="test1", allowed_dirs=[allowed])
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.dodaj_stil(datoteka=secret, ime="test2", allowed_dirs=[allowed])

    # Symlink escaping allowed directory blocked
    link = allowed / "escape.inkml"
    link.symlink_to(secret)
    with pytest.raises(ValueError, match="outside allowed directories"):
        mcp_tools.dodaj_stil(datoteka=link, ime="test3", allowed_dirs=[allowed])

    # stanje_stila also rejects invalid style names
    with pytest.raises((ValueError, StyleError)):
        mcp_tools.stanje_stila("../etc")


def test_stanje_reports_missing_optional_components_and_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "empty_data"))
    monkeypatch.setattr("deepcursive.eval.judges.eval_env_available", lambda *a, **kw: False)

    st = mcp_tools.stanje()
    assert st["inacica"] == st["verzija"]
    assert st["genericki_simboli"]["dostupno"] is False
    assert st["komponente"]["model_formula"]["dostupno"] is False
    assert st["komponente"]["sudac"]["dostupno"] is False
    assert st["komponente"]["scrawler"]["dostupno"] is False
    assert "--with-model" in st["komponente"]["model_formula"]["naredba"]
    assert "--with-scrawler" in st["komponente"]["scrawler"]["naredba"]
    missing_cmds = " ".join(item["naredba"] for item in st["nedostaje"])
    assert "./scripts/setup.sh --with-model" in missing_cmds
    assert "./scripts/setup.sh --with-scrawler --with-model" in missing_cmds


def test_mcp_config_preview_and_merge_write_with_backup(tmp_path, monkeypatch, capsys):
    from deepcursive import mcp_config

    fake_data = tmp_path / "data"
    fake_out = tmp_path / "outputs" / "mcp"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(fake_data))

    # Preview for claude-code (no files created)
    cfg_code = tmp_path / "project" / ".mcp.json"
    code = cli.main([
        "mcp-config",
        "--client",
        "claude-code",
        "--config-path",
        str(cfg_code),
        "--output-dir",
        str(fake_out),
    ])
    assert code == 0
    out_code = capsys.readouterr().out
    assert not cfg_code.exists()
    assert "claude mcp add deepcursive" in out_code
    assert str(fake_data.resolve()) in out_code
    assert str(fake_out.resolve()) in out_code
    assert "No files were modified" in out_code

    # Preview for claude-desktop shows macOS, Windows, Linux paths and touches nothing
    cfg_desk = tmp_path / "claude" / "claude_desktop_config.json"
    code = cli.main([
        "mcp-config",
        "--client",
        "claude-desktop",
        "--config-path",
        str(cfg_desk),
        "--output-dir",
        str(fake_out),
    ])
    assert code == 0
    out_desk = capsys.readouterr().out
    assert not cfg_desk.exists()
    assert "Library/Application Support/Claude/claude_desktop_config.json" in out_desk
    assert r"%APPDATA%\Claude\claude_desktop_config.json" in out_desk
    assert ".config/Claude/claude_desktop_config.json" in out_desk

    # --write merges into an existing file, preserving unrelated keys/servers and making a backup
    cfg_desk.parent.mkdir(parents=True, exist_ok=True)
    original = {
        "theme": "dark",
        "mcpServers": {
            "other-server": {"command": "/usr/local/bin/other", "args": ["serve"]},
        },
    }
    cfg_desk.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")

    code = cli.main([
        "mcp-config",
        "--client",
        "claude-desktop",
        "--write",
        "--config-path",
        str(cfg_desk),
        "--output-dir",
        str(fake_out),
    ])
    assert code == 0
    out_write = capsys.readouterr().out
    assert "Backup saved to:" in out_write

    merged = json.loads(cfg_desk.read_text(encoding="utf-8"))
    assert merged["theme"] == "dark"
    assert merged["mcpServers"]["other-server"] == original["mcpServers"]["other-server"]
    assert "deepcursive" in merged["mcpServers"]
    assert merged["mcpServers"]["deepcursive"]["env"]["DEEPCURSIVE_DATA"] == str(fake_data.resolve())

    backups = list(cfg_desk.parent.glob("claude_desktop_config.json.bak.*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8")) == original

    # Corrupt existing JSON is refused without modifying file
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    code = cli.main(["mcp-config", "--client", "claude-code", "--write", "--config-path", str(corrupt)])
    assert code == 1
    assert corrupt.read_text(encoding="utf-8") == "{not valid json"

    # Platform path helpers
    home = Path("/Users/tester")
    assert mcp_config.default_config_path("claude-desktop", platform="darwin", home=home) == (
        home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    )
    assert mcp_config.default_config_path(
        "claude-desktop", platform="win32", home=home, env={"APPDATA": r"C:\Users\tester\AppData\Roaming"}
    ) == Path(r"C:\Users\tester\AppData\Roaming") / "Claude" / "claude_desktop_config.json"
    assert mcp_config.default_config_path("claude-desktop", platform="linux", home=home, env={}) == (
        home / ".config" / "Claude" / "claude_desktop_config.json"
    )


def test_setup_with_mcp_flag_and_docs_present(tmp_path):
    import shutil
    import subprocess

    repo = mcp_tools.REPO_ROOT
    setup_sh = repo / "scripts" / "setup.sh"
    setup_ps1 = repo / "scripts" / "setup.ps1"
    skill = repo / ".claude" / "skills" / "napisi-rukom" / "SKILL.md"
    readme = (repo / "README.md").read_text(encoding="utf-8")
    mcp_doc = (repo / "docs" / "mcp.md").read_text(encoding="utf-8")

    assert skill.is_file()
    skill_text = skill.read_text(encoding="utf-8")
    assert "name: napisi-rukom" in skill_text
    assert "napisi" in skill_text

    assert "## S Claudeom (MCP)" in readme
    assert "--with-mcp" in readme
    assert "mcp-config" in readme
    assert "mcp-config" in mcp_doc
    assert "stanje_stila" in mcp_doc
    assert "-WithMcp" in setup_ps1.read_text(encoding="utf-8")

    if shutil.which("bash") is not None:
        proc = subprocess.run(
            ["bash", str(setup_sh), "--dry-run", "--with-mcp", "--data-dir", str(tmp_path / "d")],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert ".[mcp]" in proc.stdout
        assert "mcp-config --client claude-code" in proc.stdout
        assert "mcp-config --client claude-desktop" in proc.stdout
