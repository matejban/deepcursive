#!/usr/bin/env python3
"""Ship a finished branch to ``main``: check, test, squash, push, log.

    python scripts/ship.py --status                 # table of every branch
    python scripts/ship.py feat/x                   # check + test + squash + push
    python scripts/ship.py feat/x --dry-run         # all checks, change nothing
    python scripts/ship.py feat/x --no-push         # update local main only

Steps (stops at the first one that fails):

1. state: commits on the branch that are not in ``main``; nothing to do if the
   branch adds no change;
2. audit of everything the branch would publish, over its *whole history*
   (``main..branch``), because a file deleted in a later commit still ships with
   a normal merge: nothing under ``data/`` or ``outputs/``, no weights, no
   personal documents (``mmi-dz1``, ``tinf.pdf``, ``data/dokumenti``), no
   secrets (tokens, keys, temp.sh links) and no blob over 5 MB;
3. review: a second-model review file for the branch exists, is newer than the
   branch tip and has no blocking finding (``--review-fixed`` records that the
   blocking findings were fixed after the review);
4. squash onto ``main`` in a temporary detached worktree with a descriptive
   title and body built from the commits, then the test suite with and without
   the dataset on that exact tree;
5. ``main`` is moved atomically (``git update-ref`` with the old value) and
   pushed; a line goes into the board's log.

Written by @claude (2026-11-28) for the DeepCursive coordinator.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = "main"
MAX_BLOB = 5 * 1024 * 1024
REVIEW_DIRS = ("outputs/koordinacija",)
BOARD = Path(os.environ.get("DEEPCURSIVE_BOARD", Path.home() / "dojo/01 Projekti/DeepCursive/zadaci.md"))
ATTRIBUTION = os.environ.get("SHIP_ATTRIBUTION", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")

FORBIDDEN_PATH = re.compile(
    r"(^|/)(data|outputs)/|\.(pt|pth|ckpt|safetensors|npz|bin|onnx)$|mmi-dz1|tinf\.pdf|(^|/)dokumenti/",
    re.IGNORECASE,
)
SECRET = re.compile(
    r"temp\.sh/|access_token\s*[=:]|sk-ant-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
BLOCKING = re.compile(r"TREBA POPRAVITI|blokira spajanje|ne smije se spojiti|must fix|blocking", re.IGNORECASE)
MINOR_SUBJECT = re.compile(r"^(fix|address|review|typo|format|lint|rename|update|merge)\b", re.IGNORECASE)


class ShipError(RuntimeError):
    pass


def git(*args: str, cwd: Path = REPO, check: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise ShipError(f"git {' '.join(args)}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# 1. state


@dataclass
class BranchState:
    name: str
    ahead: int
    adds_changes: bool
    last: str
    commits: list[tuple[str, str]] = field(default_factory=list)  # (sha, subject), oldest first
    conflicts: bool = False


def branch_state(branch: str, repo: Path = REPO) -> BranchState:
    git("rev-parse", "--verify", f"{branch}^{{commit}}", cwd=repo)
    log = git("log", "--reverse", "--format=%h%x09%s", f"{MAIN}..{branch}", cwd=repo)
    commits = [tuple(line.split("\t", 1)) for line in log.splitlines() if line]
    # A branch already squashed into main still has commits "not in main", so
    # compare trees: does merging it change main's tree at all?
    merged = subprocess.run(
        ["git", "merge-tree", "--write-tree", MAIN, branch], cwd=repo, capture_output=True, text=True
    )
    main_tree = git("rev-parse", f"{MAIN}^{{tree}}", cwd=repo)
    conflicts = merged.returncode != 0
    adds = conflicts or merged.stdout.split("\n", 1)[0].strip() != main_tree
    last = git("log", "-1", "--format=%ci", branch, cwd=repo)[:16]
    return BranchState(branch, len(commits), adds, last, commits, conflicts)  # type: ignore[arg-type]


def main_checkout(repo: Path = REPO) -> Path:
    """The primary checkout (holds data/ and outputs/), also when run from a worktree."""
    return Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=repo)).parent


# ---------------------------------------------------------------------------
# 2. audit


def audit(branch: str, repo: Path = REPO) -> list[str]:
    """Problems with what ``main..branch`` would publish, over its whole history."""
    problems: list[str] = []
    rng = f"{MAIN}..{branch}"
    # -z: raw, NUL-separated paths (without it git quotes non-ASCII names such
    # as "data/\304\215.txt", and the patterns below would miss them)
    touched = git("log", "-z", "--format=", "--name-only", "--diff-filter=AMR", rng, cwd=repo)
    for path in sorted({p.strip("\n") for p in touched.split("\0")} - {""}):
        if FORBIDDEN_PATH.search(path):
            problems.append(f"forbidden file in branch history: {path}")
    patch = git("log", "-p", "--format=commit %h", rng, cwd=repo)
    commit = "?"
    for line in patch.splitlines():
        if line.startswith("commit "):
            commit = line.split()[1]
        elif line.startswith("+") and not line.startswith("+++") and SECRET.search(line):
            problems.append(f"possible secret added in {commit}: {line[:80]}")
    objects = git("rev-list", "--objects", rng, cwd=repo)
    if objects:
        proc = subprocess.run(
            ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(rest)"],
            cwd=repo, input=objects + "\n", capture_output=True, text=True, check=True,
        )
        for line in proc.stdout.splitlines():
            kind, size, *rest = line.split(" ", 2)
            if kind == "blob" and int(size) > MAX_BLOB:
                problems.append(f"blob over 5 MB in branch history: {rest[0] if rest else '?'} ({int(size) // 1024} KB)")
    return problems


# ---------------------------------------------------------------------------
# 3. review


def slug(branch: str) -> str:
    return branch.split("/", 1)[-1]


def find_review(branch: str, repo: Path = REPO) -> Path | None:
    """Newest ``[<who>-]review-<slug>.txt``: the name must end exactly with the
    branch slug, so a short branch name never picks up another branch's review."""
    names = {slug(branch).lower(), branch.replace("/", "-").lower()}
    pattern = re.compile(r"(?:^|[-_])review[-_](" + "|".join(re.escape(n) for n in names) + r")$")
    found: list[Path] = []
    for d in REVIEW_DIRS:
        base = main_checkout(repo) / d
        if not base.is_dir():
            continue
        for p in base.glob("*review*.txt"):
            if pattern.search(p.stem.lower()):
                found.append(p)
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def check_review(branch: str, review: Path | None, *, fixed: bool, repo: Path = REPO) -> tuple[Path, list[str]]:
    review = review or find_review(branch, repo)
    if review is None or not review.is_file():
        raise ShipError(f"no review file for {branch} (expected outputs/koordinacija/*review*{slug(branch)}*.txt or --review)")
    notes: list[str] = []
    text = review.read_text(encoding="utf-8", errors="replace")
    tip_time = int(git("log", "-1", "--format=%ct", branch, cwd=repo))
    tip_sha = git("rev-parse", "--short", branch, cwd=repo)
    if review.stat().st_mtime < tip_time and tip_sha not in text:
        if not fixed:
            raise ShipError(f"review {review.name} is older than the branch tip {tip_sha}; review again or pass --review-fixed")
        notes.append(f"commits after the review ({review.name}) only fix its findings")
    if BLOCKING.search(text):
        if not fixed:
            raise ShipError(f"review {review.name} has blocking findings; fix them and pass --review-fixed")
        notes.append("blocking review findings fixed before merging")
    return review, notes


# ---------------------------------------------------------------------------
# 4. message, squash, tests


def make_title(state: BranchState, override: str | None = None) -> str:
    if override:
        return override.strip()
    subjects = [s for _, s in state.commits]
    if not subjects:
        return f"Merge {state.name}"
    major = [s for s in subjects if not MINOR_SUBJECT.match(s)]
    title = (major or subjects)[0]
    return title if len(title) <= 72 else title[:69].rstrip() + "..."


def make_body(state: BranchState, *, tests: list[str], review: Path | None, notes: list[str]) -> str:
    lines = [f"Squashed from {state.name} ({state.ahead} commit{'s' if state.ahead != 1 else ''}):", ""]
    lines += [f"- {s} ({sha})" for sha, s in state.commits]
    lines.append("")
    if review is not None:
        lines.append(f"Reviewed by a second model: {review.name}.")
    lines += notes and [n[0].upper() + n[1:] + "." for n in notes] or []
    if tests:
        lines.append("Tests: " + "; ".join(tests) + ".")
    lines += ["", ATTRIBUTION]
    return "\n".join(lines)


def run_tests(worktree: Path, python: str, data: Path | None) -> list[str]:
    results = []
    runs = [("without dataset", "/nonexistent")]
    if data is not None and data.is_dir():
        runs.append(("with dataset", str(data)))
    for label, data_dir in runs:
        env = {**os.environ, "DEEPCURSIVE_DATA": data_dir, "PYTHONPATH": str(worktree / "src")}
        proc = subprocess.run(
            [python, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=worktree, env=env, capture_output=True, text=True,
        )
        summary = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
        if proc.returncode != 0:
            raise ShipError(f"tests {label} failed: {summary}\n{proc.stdout[-3000:]}")
        results.append(f"{label} {re.sub(r' in [0-9.]+s.*', '', summary)}")
    return results


def default_python() -> str:
    for cand in (REPO / ".venv" / "bin" / "python", main_checkout() / ".venv" / "bin" / "python"):
        if cand.is_file():
            return str(cand)
    return sys.executable


def default_data() -> Path:
    env = os.environ.get("DEEPCURSIVE_DATA")
    if env:
        return Path(env)
    return main_checkout() / "data"


def log_to_board(line: str) -> None:
    if not BOARD.is_file():
        return
    text = BOARD.read_text(encoding="utf-8")
    anchor = "<!-- Najnovije gore. Format: YYYY-MM-DD HH:MM · @agent · što je napravio -->\n"
    if anchor in text:
        BOARD.write_text(text.replace(anchor, anchor + line + "\n", 1), encoding="utf-8")


def ship(args: argparse.Namespace) -> int:
    branch = args.branch
    state = branch_state(branch)
    if not state.adds_changes:
        print(f"{branch}: nothing to ship (no change against {MAIN})")
        return 0
    print(f"{branch}: {state.ahead} commit(s) not in {MAIN}")

    problems = audit(branch)
    if problems:
        raise ShipError("audit failed:\n  " + "\n  ".join(problems))
    print("audit: clean (whole branch history)")

    if args.no_review:
        review, notes = None, ["shipped without a second-model review (--no-review)"]
    else:
        review, notes = check_review(branch, args.review, fixed=args.review_fixed)
    if review is not None:
        print(f"review: {review.name}" + (f" ({'; '.join(notes)})" if notes else ""))

    old_main = git("rev-parse", MAIN)
    title = make_title(state, args.title)
    tmp = Path(tempfile.mkdtemp(prefix="ship-"))
    wt = tmp / "wt"
    try:
        git("worktree", "add", "--detach", str(wt), MAIN)
        merge = subprocess.run(["git", "merge", "--squash", branch], cwd=wt, capture_output=True, text=True)
        if merge.returncode != 0:
            raise ShipError(f"squash conflicts with {MAIN}; rebase {branch} first:\n{merge.stdout}{merge.stderr}")
        tests = [] if args.skip_tests else run_tests(wt, args.python or default_python(), default_data())
        for t in tests:
            print(f"tests: {t}")
        body = make_body(state, tests=tests, review=review, notes=notes)
        if args.dry_run:
            print("\n--- dry run, commit would be ---\n" + title + "\n\n" + body)
            return 0
        msg = tmp / "msg.txt"
        msg.write_text(title + "\n\n" + body + "\n", encoding="utf-8")
        git("commit", "-q", "-F", str(msg), cwd=wt)
        new = git("rev-parse", "HEAD", cwd=wt)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=REPO, capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)

    git("update-ref", f"refs/heads/{MAIN}", new, old_main)
    print(f"{MAIN} -> {new[:7]} {title}")
    if not args.no_push:
        git("push", args.remote, f"{MAIN}:{MAIN}")
        print(f"pushed {MAIN} to {args.remote}")
    if not args.no_board:
        log_to_board(
            f"- {datetime.now():%Y-%m-%d %H:%M} · ship.py · `{MAIN}` = `{new[:7]}`"
            f"{'' if args.no_push else ', pushan'}: {title} (squash `{branch}`, {state.ahead} commit(a); "
            f"{'; '.join(tests) if tests else 'testovi preskočeni'})"
        )
    return 0


# ---------------------------------------------------------------------------
# status


def status(args: argparse.Namespace) -> int:
    refs = git("for-each-ref", "--format=%(refname:short)", "refs/heads")
    names = [n for n in refs.splitlines() if n != MAIN and not n.startswith(("backup/", "tmp/"))]
    states = {n: branch_state(n) for n in names}
    rows = []
    for name in names:
        st = states[name]
        via = ""
        if st.adds_changes:
            # contained in another branch that is itself already in main (squashed together)?
            for other, ost in states.items():
                if other != name and not ost.adds_changes and ost.ahead and subprocess.run(
                    ["git", "merge-base", "--is-ancestor", name, other], cwd=REPO
                ).returncode == 0:
                    via = other
                    break
        if (not st.adds_changes or via) and not args.all:
            continue
        review = find_review(name)
        if review is None:
            rv = "-"
        else:
            text = review.read_text(encoding="utf-8", errors="replace")
            tip = int(git("log", "-1", "--format=%ct", name))
            rv = "blocking" if BLOCKING.search(text) else ("stale" if review.stat().st_mtime < tip else "ok")
        risky = "AUDIT!" if st.adds_changes and not via and audit(name) else ""
        if via:
            state = f"in main via {via}"
        elif not st.adds_changes:
            state = "in main"
        else:
            state = f"+{st.ahead}" + (" conflict" if st.conflicts else "")
        rows.append((st.last, name, state, rv, risky))
    rows.sort(reverse=True)
    print(f"{'last commit':16}  {'branch':28} {'vs main':14} {'review':9} audit")
    for last, name, state, rv, risky in rows:
        print(f"{last:16}  {name:28} {state:14} {rv:9} {risky}")
    print("\nreview: ok = newer than the branch tip, stale = older, blocking = has open findings, - = none found")
    print("conflict = squash onto main conflicts (rebase first, or the branch is old and merged another way)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("branch", nargs="?")
    ap.add_argument("--status", action="store_true", help="table of branches not yet in main")
    ap.add_argument("--all", action="store_true", help="with --status: also branches already in main")
    ap.add_argument("--title", help="commit title (default: derived from the branch's commits)")
    ap.add_argument("--review", type=Path, help="review file (default: outputs/koordinacija/*review*<branch>*.txt)")
    ap.add_argument("--review-fixed", action="store_true", help="blocking review findings were fixed after the review")
    ap.add_argument("--no-review", action="store_true", help="ship without a review file (only for trivial changes)")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="run every check, change nothing")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-board", action="store_true", help="do not write the board log line")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--python", help="interpreter for the tests (default: the repo's .venv)")
    args = ap.parse_args(argv)
    try:
        if args.status:
            return status(args)
        if not args.branch:
            ap.error("give a branch or --status")
        return ship(args)
    except ShipError as exc:
        print(f"ship: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
