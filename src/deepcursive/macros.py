"""Expansion of user macros (``\\newcommand`` and friends) before parsing.

Supported definitions (anywhere in the source, also in the preamble):

* ``\\newcommand``, ``\\renewcommand``, ``\\providecommand`` (also starred),
  with the name braced or not, ``[n]`` arguments ``#1..#9`` and an optional
  default for the first one: ``\\newcommand{\\vek}[2][n]{#2_{#1}}``;
* ``\\def\\name#1#2{...}`` with undelimited parameters;
* ``\\DeclareMathOperator{\\name}{text}`` (also starred) -> ``\\operatorname{text}``;
* ``\\newenvironment{name}[n]{begin}{end}`` and ``\\renewenvironment``.

Definitions are removed from the text and macros are expanded in document
order (a redefinition applies from where it stands), in text and in math
alike. Verbatim material is left alone. An expansion that does not end
(``\\def\\a{\\a}``) stops after :data:`MAX_EXPANSIONS` and is reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .document import Issue

#: Total number of macro expansions in one document before giving up.
MAX_EXPANSIONS = 20000
#: Longest text a single document may grow to through expansion.
MAX_LENGTH = 2_000_000

_DEFINERS = ("newcommand", "renewcommand", "providecommand")
_VERBATIM = re.compile(
    r"\\begin\{(verbatim|lstlisting|minted)\*?\}.*?\\end\{\1\*?\}|\\verb\*?([^A-Za-z\s*]).*?\2",
    re.DOTALL,
)
_CONTROL = re.compile(r"\\([A-Za-z@]+|.)")
_TOKEN = re.compile(r"\\(?:([A-Za-z@]+)|(.))", re.DOTALL)


@dataclass
class Macro:
    nargs: int
    body: str
    default: str | None = None  # default of the optional first argument


@dataclass
class Environment:
    nargs: int
    begin: str
    end: str
    default: str | None = None


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\n":
        i += 1
    return i


def _group(text: str, i: int) -> tuple[str, int] | None:
    """Braced group at ``text[i]`` (spaces skipped): ``(content, index after)``."""
    i = _skip_space(text, i)
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return None


def _optional(text: str, i: int) -> tuple[str, int] | None:
    """``[...]`` at ``text[i]`` (spaces skipped), braces respected."""
    i = _skip_space(text, i)
    if i >= len(text) or text[i] != "[":
        return None
    depth = 0
    j = i + 1
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "]" and depth == 0:
            return text[i + 1 : j], j + 1
        j += 1
    return None


def _argument(text: str, i: int) -> tuple[str, int] | None:
    """A mandatory argument: a braced group or a single token."""
    grp = _group(text, i)
    if grp is not None:
        return grp
    i = _skip_space(text, i)
    if i >= len(text):
        return None
    m = _CONTROL.match(text, i)
    if m:
        return m.group(0), m.end()
    if text[i] in "}":
        return None
    return text[i], i + 1


def _name(text: str, i: int) -> tuple[str, int] | None:
    """Macro name of a definition: ``{\\name}`` or ``\\name``."""
    grp = _group(text, i)
    if grp is not None:
        m = re.fullmatch(r"\s*\\([A-Za-z@]+|.)\s*", grp[0])
        return (m.group(1), grp[1]) if m else None
    i = _skip_space(text, i)
    m = _CONTROL.match(text, i)
    return (m.group(1), m.end()) if m else None


def _substitute(body: str, args: list[str]) -> str:
    def sub(m: re.Match) -> str:
        if m.group(0) == "##":
            return "#"
        k = int(m.group(1)) - 1
        return args[k] if 0 <= k < len(args) else ""

    return re.sub(r"##|#([1-9])", sub, body)


class MacroExpander:
    def __init__(self) -> None:
        self.macros: dict[str, Macro] = {}
        self.envs: dict[str, Environment] = {}
        self.issues: list[Issue] = []
        self.expansions = 0
        self.gave_up = False

    # -- definitions -------------------------------------------------------

    def _define(self, text: str, i: int, cmd: str) -> int | None:
        """Parse a definition whose command name ends at ``i``; returns the index after it."""
        j = i
        if text.startswith("*", j):
            j += 1
        if cmd in _DEFINERS:
            name = _name(text, j)
            if name is None:
                return None
            name_, j = name
            nargs, default = 0, None
            opt = _optional(text, j)
            if opt is not None and opt[0].strip().isdigit():
                nargs, j = int(opt[0].strip()), opt[1]
                opt = _optional(text, j)
                if opt is not None:
                    default, j = opt
            body = _group(text, j)
            if body is None:
                return None
            if not (cmd == "providecommand" and name_ in self.macros):
                self.macros[name_] = Macro(nargs, body[0], default)
            return body[1]
        if cmd == "def":
            j = _skip_space(text, j)
            m = _CONTROL.match(text, j)
            if m is None:
                return None
            params = re.match(r"((?:#[1-9])*)\s*\{", text[m.end() :])
            if params is None:
                self.issues.append(Issue("unknown", text[i - 4 : i + 40],
                                         "\\def with delimited parameters is not supported"))
                return None
            body = _group(text, m.end() + params.end() - 1)
            if body is None:
                return None
            self.macros[m.group(1)] = Macro(len(params.group(1)) // 2, body[0])
            return body[1]
        if cmd == "DeclareMathOperator":
            name = _name(text, j)
            if name is None:
                return None
            body = _group(text, name[1])
            if body is None:
                return None
            self.macros[name[0]] = Macro(0, r"\operatorname{%s}" % body[0])
            return body[1]
        if cmd in ("newenvironment", "renewenvironment"):
            name = _group(text, j)
            if name is None:
                return None
            j = name[1]
            nargs, default = 0, None
            opt = _optional(text, j)
            if opt is not None and opt[0].strip().isdigit():
                nargs, j = int(opt[0].strip()), opt[1]
                opt = _optional(text, j)
                if opt is not None:
                    default, j = opt
            begin = _group(text, j)
            if begin is None:
                return None
            end = _group(text, begin[1])
            if end is None:
                return None
            self.envs[name[0].strip()] = Environment(nargs, begin[0], end[0], default)
            return end[1]
        if cmd == "let":
            m = re.match(r"\s*\\([A-Za-z@]+)\s*=?\s*\\([A-Za-z@]+|.)", text[j:])
            if m is None:
                return None
            target = self.macros.get(m.group(2))
            if target is not None:
                self.macros[m.group(1)] = target
            else:
                self.macros[m.group(1)] = Macro(0, "\\" + m.group(2) + " ")
            return j + m.end()
        return None

    # -- expansion ---------------------------------------------------------

    def _read_args(self, text: str, j: int, nargs: int, default: str | None) -> tuple[list[str], int] | None:
        args: list[str] = []
        if default is not None:
            opt = _optional(text, j)
            if opt is not None:
                args.append(opt[0])
                j = opt[1]
            else:
                args.append(default)
        while len(args) < nargs:
            arg = _argument(text, j)
            if arg is None:
                return None
            args.append(arg[0])
            j = arg[1]
        return args, j

    def expand(self, text: str) -> str:
        """Expand ``text``; verbatim material is copied unchanged."""
        out: list[str] = []
        pos = 0
        for v in _VERBATIM.finditer(text):
            out.append(self._expand(text[pos : v.start()]))
            out.append(v.group(0))
            pos = v.end()
        out.append(self._expand(text[pos:]))
        return "".join(out)

    def _expand(self, text: str) -> str:
        out: list[str] = []
        rest = text
        while rest:
            m = _TOKEN.search(rest)
            if m is None:
                out.append(rest)
                break
            out.append(rest[: m.start()])
            name = m.group(1)
            if name is None:  # control symbol (\\, \{, \%...): copy it
                out.append(m.group(0))
                rest = rest[m.end() :]
                continue
            if name in _DEFINERS or name in ("def", "DeclareMathOperator", "newenvironment",
                                             "renewenvironment", "let"):
                after = self._define(rest, m.end(), name)
                if after is None:
                    out.append(m.group(0))
                    rest = rest[m.end() :]
                else:
                    rest = rest[after:]
                continue
            if name in ("begin", "end") and self.envs:
                grp = _group(rest, m.end())
                env = self.envs.get(grp[0].strip()) if grp else None
                if env is not None and not self.gave_up and self._count(m.group(0)):
                    if name == "begin":
                        parsed = self._read_args(rest, grp[1], env.nargs, env.default)
                        if parsed is not None:
                            rest = _substitute(env.begin, parsed[0]) + rest[parsed[1] :]
                            continue
                    else:
                        rest = env.end + rest[grp[1] :]
                        continue
            macro = self.macros.get(name)
            if macro is None or self.gave_up:
                out.append(m.group(0))
                rest = rest[m.end() :]
                continue
            parsed = self._read_args(rest, m.end(), macro.nargs, macro.default)
            if parsed is None:
                self.issues.append(Issue("raw", rest[m.start() : m.start() + 40],
                                         f"missing argument of macro \\{name}"))
                out.append(m.group(0))
                rest = rest[m.end() :]
                continue
            if not self._count(m.group(0)):
                out.append(rest)
                break
            args, j = parsed
            body = _substitute(macro.body, args)
            # A control word followed by a letter must stay separated from it.
            if re.search(r"\\[A-Za-z@]+$", body) and j < len(rest) and rest[j].isalpha():
                body += " "
            rest = body + rest[j:]
            if len(rest) + sum(map(len, out)) > MAX_LENGTH:
                self.gave_up = True
                self.issues.append(Issue("raw", m.group(0), "macro expansion grows without end"))
        return "".join(out)

    def _count(self, what: str) -> bool:
        self.expansions += 1
        if self.expansions > MAX_EXPANSIONS:
            if not self.gave_up:
                self.gave_up = True
                self.issues.append(Issue("raw", what, "macro expansion does not end (recursive macro?)"))
            return False
        return True


def expand_macros(text: str) -> tuple[str, list[Issue]]:
    """Remove macro definitions from ``text`` and expand the macros."""
    expander = MacroExpander()
    return expander.expand(text), expander.issues
