"""
scripts_secret_scan.py
====================================================================
Refuse to commit a credential.

This project has now shipped two live secrets to a public repository -
a Gemini key that sat as the fallback default of
`config.DEFAULT_GEMINI_API_KEY`, and a Neon DSN with its password in
`rag_cad_codegen.NEON_CONNECTION_STRING`. Neither was pasted in by
mistake; both were written as ordinary defaults, and `git add -A`
cannot tell a credential from code.

So the check belongs where staging happens, not in anyone's memory.
Run over the STAGED content only, so it costs nothing on a big repo and
cannot be fooled by a clean working tree.

    python scripts_secret_scan.py            # scan the index
    python scripts_secret_scan.py --all      # scan every tracked file

Install as a pre-commit hook:

    git config core.hooksPath .githooks
"""

from __future__ import annotations

import re
import subprocess
import sys

PATTERNS = [
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("Google OAuth token", re.compile(r"\bAQ\.[A-Za-z0-9_\-]{20,}")),
    ("OpenAI key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("Groq key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}")),
    ("GitHub token", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("DB URL with password",
     re.compile(r"(postgres(?:ql)?|mysql|mongodb(?:\+srv)?)://[^\s:\"']+"
                r":[^\s@\"']+@")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Clerk secret key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{20,}")),
]

#: this file necessarily contains the patterns it looks for
SKIP = {"scripts_secret_scan.py"}

BINARY = (".stl", ".ipt", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip",
          ".db", ".pyc", ".ico", ".woff", ".woff2", ".ttf")


def _staged_files() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True, text=True,
        encoding="utf-8", errors="replace").stdout
    return [f for f in out.splitlines() if f.strip()]


def _all_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True,
                         text=True, encoding="utf-8",
                         errors="replace").stdout
    return [f for f in out.splitlines() if f.strip()]


def _content(path: str, staged: bool) -> str:
    if staged:
        # errors="replace", NOT the platform default. A single non-UTF-8
        # byte in a staged file otherwise raises UnicodeDecodeError on
        # Windows, and a scanner that dies on a file is a scanner that
        # silently stops checking it.
        r = subprocess.run(["git", "show", f":{path}"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        return r.stdout if r.returncode == 0 else ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def scan(files: list[str], staged: bool) -> list[tuple[str, int, str]]:
    hits = []
    for path in files:
        if path in SKIP or path.lower().endswith(BINARY):
            continue
        text = _content(path, staged)
        if not text:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, rx in PATTERNS:
                if rx.search(line):
                    hits.append((path, lineno, label))
                    break
    return hits


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    every = "--all" in argv
    files = _all_files() if every else _staged_files()
    hits = scan(files, staged=not every)
    if not hits:
        print(f"secret scan: clean ({len(files)} file(s))")
        return 0
    print("COMMIT BLOCKED - credential(s) found:\n", file=sys.stderr)
    for path, lineno, label in hits:
        print(f"  {path}:{lineno}  {label}", file=sys.stderr)
    print("\nMove it to the environment or .env (gitignored). If it was "
          "ever pushed, ROTATE it - removing it does not un-publish it.\n"
          "Override only if you are certain: git commit --no-verify",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
