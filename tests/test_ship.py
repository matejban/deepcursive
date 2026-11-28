"""Tests for scripts/ship.py on throwaway git repositories (no dataset needed)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ship.py"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")


def _load():
    spec = importlib.util.spec_from_file_location("ship_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod  # dataclasses look the module up while the class is created
    spec.loader.exec_module(mod)
    return mod


ship = _load()


def run(*args: str, cwd: Path) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    return subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, path: str, text: str, msg: str) -> None:
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")
    run("git", "add", "-A", cwd=repo)
    run("git", "commit", "-q", "-m", msg, cwd=repo)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    run("git", "init", "-q", "-b", "main", cwd=r)
    commit(r, "README.md", "hello\n", "Initial commit")
    return r


def test_audit_finds_files_deleted_later_in_the_branch(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/x", cwd=repo)
    commit(repo, "docs/gallery/mmi-dz1-page.png", "png", "Add gallery")
    (repo / "docs/gallery/mmi-dz1-page.png").unlink()
    commit(repo, "docs/ok.md", "fine\n", "Drop homework from gallery")
    problems = ship.audit("feat/x", repo)
    assert any("mmi-dz1" in p for p in problems)


def test_audit_finds_data_weights_and_secrets(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/y", cwd=repo)
    commit(repo, "data/raw/notes.txt", "x", "Add data")
    commit(repo, "model.pt", "w", "Add weights")
    link = "https://" + "temp" + ".sh/abc/k.bin"  # built at runtime so this file does not trip the audit itself
    commit(repo, "src/conf.py", f"URL = '{link}'\n", "Add config")
    problems = "\n".join(ship.audit("feat/y", repo))
    assert "data/raw/notes.txt" in problems
    assert "model.pt" in problems
    assert "possible secret" in problems


def test_audit_clean_branch(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/clean", cwd=repo)
    commit(repo, "src/a.py", "print('a')\n", "Add a")
    assert ship.audit("feat/clean", repo) == []


def test_squashed_branch_counts_as_in_main(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/z", cwd=repo)
    commit(repo, "src/z.py", "z = 1\n", "Add z")
    run("git", "checkout", "-q", "main", cwd=repo)
    run("git", "merge", "--squash", "-q", "feat/z", cwd=repo)
    run("git", "commit", "-q", "-m", "Squash z", cwd=repo)
    st = ship.branch_state("feat/z", repo)
    assert st.ahead == 1
    assert st.adds_changes is False


def test_title_skips_minor_commits_and_respects_override(repo: Path):
    st = ship.BranchState("feat/t", 3, True, "", [("a1", "Fix typo"), ("b2", "Add cursive text engine"), ("c3", "Address review")])
    assert ship.make_title(st) == "Add cursive text engine"
    assert ship.make_title(st, "Ship it") == "Ship it"
    body = ship.make_body(st, tests=["without dataset 10 passed"], review=None, notes=[])
    assert "Squashed from feat/t (3 commits)" in body and "- Add cursive text engine (b2)" in body
    assert body.rstrip().endswith(ship.ATTRIBUTION)


def test_review_blocking_and_stale(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/r", cwd=repo)
    commit(repo, "src/r.py", "r = 1\n", "Add r")
    reviews = repo / "outputs" / "koordinacija"
    reviews.mkdir(parents=True)
    rv = reviews / "claude-review-r.txt"
    rv.write_text("1. **TREBA POPRAVITI.** something\n", encoding="utf-8")
    with pytest.raises(ship.ShipError, match="blocking"):
        ship.check_review("feat/r", None, fixed=False, repo=repo)
    path, notes = ship.check_review("feat/r", None, fixed=True, repo=repo)
    assert path == rv and any("fixed" in n for n in notes)
    rv.write_text("Sve u redu, smije se spojiti.\n", encoding="utf-8")
    os.utime(rv, (1, 1))  # older than the branch tip
    with pytest.raises(ship.ShipError, match="older than the branch tip"):
        ship.check_review("feat/r", None, fixed=False, repo=repo)


def test_end_to_end_squash_push_and_status(repo: Path, tmp_path: Path):
    remote = tmp_path / "remote.git"
    run("git", "init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    run("git", "remote", "add", "origin", str(remote), cwd=repo)
    run("git", "push", "-q", "origin", "main", cwd=repo)
    (repo / "scripts").mkdir()
    shutil.copy(SCRIPT, repo / "scripts" / "ship.py")
    (repo / ".git" / "info" / "exclude").write_text("scripts/\n", encoding="utf-8")
    run("git", "checkout", "-q", "-b", "feat/e2e", cwd=repo)
    commit(repo, "src/e.py", "e = 1\n", "Add the e2e feature")
    commit(repo, "src/e.py", "e = 2\n", "Fix review finding")
    run("git", "checkout", "-q", "main", cwd=repo)

    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    cmd = [sys.executable, "scripts/ship.py"]
    st = subprocess.run(cmd + ["--status"], cwd=repo, env=env, capture_output=True, text=True)
    assert st.returncode == 0 and "feat/e2e" in st.stdout and "+2" in st.stdout

    out = subprocess.run(cmd + ["feat/e2e", "--skip-tests", "--no-review", "--no-board"],
                         cwd=repo, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert run("git", "log", "-1", "--format=%s", "main", cwd=repo) == "Add the e2e feature"
    assert run("git", "log", "-1", "--format=%s", "main", cwd=remote) == "Add the e2e feature"
    assert run("git", "show", "main:src/e.py", cwd=repo) == "e = 2"
    # nothing left to ship, and status hides it
    again = subprocess.run(cmd + ["feat/e2e", "--skip-tests", "--no-review", "--no-board"],
                           cwd=repo, env=env, capture_output=True, text=True)
    assert "nothing to ship" in again.stdout
    st2 = subprocess.run(cmd + ["--status"], cwd=repo, env=env, capture_output=True, text=True)
    assert "feat/e2e" not in st2.stdout


def test_ship_refuses_a_branch_with_forbidden_history(repo: Path):
    (repo / "scripts").mkdir()
    shutil.copy(SCRIPT, repo / "scripts" / "ship.py")
    (repo / ".git" / "info" / "exclude").write_text("scripts/\n", encoding="utf-8")
    run("git", "checkout", "-q", "-b", "feat/bad", cwd=repo)
    commit(repo, "outputs/run.log", "log", "Add log")
    run("git", "checkout", "-q", "main", cwd=repo)
    before = run("git", "rev-parse", "main", cwd=repo)
    out = subprocess.run([sys.executable, "scripts/ship.py", "feat/bad", "--skip-tests", "--no-review",
                          "--no-push", "--no-board"], cwd=repo, capture_output=True, text=True)
    assert out.returncode == 1 and "audit failed" in out.stderr
    assert run("git", "rev-parse", "main", cwd=repo) == before


def test_audit_sees_non_ascii_file_names(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/u", cwd=repo)
    commit(repo, "data/čšž.txt", "x", "Add data with a Croatian name")
    commit(repo, "modelč.pt", "w", "Add weights with a Croatian name")
    problems = "\n".join(ship.audit("feat/u", repo))
    assert "data/čšž.txt" in problems
    assert "modelč.pt" in problems


def test_find_review_matches_the_whole_slug_only(repo: Path):
    run("git", "checkout", "-q", "-b", "feat/x", cwd=repo)
    reviews = repo / "outputs" / "koordinacija"
    reviews.mkdir(parents=True)
    (reviews / "claude-review-mcp-friend.txt").write_text("ok\n", encoding="utf-8")
    (reviews / "claude-review-text-render.txt").write_text("ok\n", encoding="utf-8")
    assert ship.find_review("feat/x", repo) is None
    assert ship.find_review("feat/friend", repo) is None
    assert ship.find_review("feat/mcp-friend", repo).name == "claude-review-mcp-friend.txt"
    own = reviews / "gemini-review-x.txt"
    own.write_text("ok\n", encoding="utf-8")
    assert ship.find_review("feat/x", repo) == own
