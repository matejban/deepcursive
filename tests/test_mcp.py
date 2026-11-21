"""Tests for :mod:`deepcursive.mcp_tools` and ``deepcursive mcp``."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unicodedata
import zipfile
from pathlib import Path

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

    stub = mcp_tools.dodaj_stil("uzorak.pdf", "novi")
    assert stub["podrzano"] is False
    assert "nije još podržano" in stub["poruka"]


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
                assert {"napisi", "popis_stilova", "dodaj_stil"} <= tool_names

                styles_res = await session.call_tool("popis_stilova", {})
                assert not getattr(styles_res, "isError", False)
                styles_text = "\n".join(getattr(c, "text", "") for c in styles_res.content)
                assert "synth" in styles_text

                stub_res = await session.call_tool("dodaj_stil", {"datoteka": "a.pdf", "ime": "b"})
                assert not getattr(stub_res, "isError", False)
                stub_text = "\n".join(getattr(c, "text", "") for c in stub_res.content)
                assert "nije još podržano" in stub_text

                render_res = await session.call_tool(
                    "napisi",
                    {
                        "dokument": "# Naslov\n\nTekst $x + 1$.",
                        "stil": "synth",
                        "postavke": {"seed": 2, "grid": True, "format": "pdf"},
                        "izlaz": "stdio_test.pdf",
                    },
                )
                assert not getattr(render_res, "isError", False)
                pdf_path = out_dir / "stdio_test.pdf"
                assert pdf_path.is_file()
                assert pdf_path.read_bytes().startswith(b"%PDF")

    asyncio.run(_run_client())
