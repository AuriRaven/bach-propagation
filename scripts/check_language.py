#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Enforce the workspace language convention.

Code files must be written in English: identifiers, comments, docstrings and
any string the program prints. Spanish belongs only in human-facing markdown
(README.md, CLAUDE.md, KB notes), which this checker never inspects.

The rule and its rationale live in bach-propagation-kb/90-meta/code-conventions.md.

Usage:
    python scripts/check_language.py            # exit 1 if Spanish is found
    python scripts/check_language.py --list     # print every flagged line
    python scripts/check_language.py --path src # restrict to a subtree

Suppress a false positive (a proper noun, a quotation) with a trailing
`# lang-ok` comment on the offending line.

The marker is deliberately not `# noqa: lang`: ruff parses any `# noqa:` it
sees and would warn about an unknown rule code.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".yml", ".yaml",
                 ".sh", ".toml", ".json"}
CODE_NAMES = {"Dockerfile", ".gitignore", ".gitattributes", ".dockerignore"}

SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".next",
              ".ruff_cache", ".pytest_cache", ".obsidian", "data", "checkpoints",
              "results", "reports", "notebooks", "dist", "build"}
SKIP_FILES = {"uv.lock", "pnpm-lock.yaml", "package-lock.json", "components.json",
              # This checker holds a Spanish word list as DATA, not as prose.
              "check_language.py"}

# Characters that do not occur in English prose.
ACCENTED = re.compile(r"[áéíóúüñÁÉÍÓÚÜÑ¿¡]")

# Function words with no English homograph. Two or more means Spanish.
STOPWORDS = re.compile(
    r"\b(que|para|con|los|las|del|una|unas|unos|por|como|pero|este|esta|estos|"
    r"cuando|donde|desde|hasta|sobre|entre|sin|solo|cada|porque|aunque|"
    r"archivo|archivos|carpeta|nombre|linea|lineas|nota|notas|rama|ramas|"
    r"hacer|puede|debe|tiene|vive|queda|usar|usamos|crear|creamos|"
    r"instalamos|quitamos|dejamos|revisa|corre)\b",
    re.IGNORECASE,
)

SUPPRESS = re.compile(r"#\s*lang-ok\b")


def looks_spanish(line: str) -> bool:
    stripped = line.strip()
    if not stripped or SUPPRESS.search(stripped):
        return False
    return bool(ACCENTED.search(stripped)) or len(STOPWORDS.findall(stripped)) >= 2


def is_code_file(path: Path) -> bool:
    if path.name in SKIP_FILES:
        return False
    return path.suffix in CODE_SUFFIXES or path.name in CODE_NAMES


def iter_code_files(base: Path):
    for path in sorted(base.rglob("*")):
        if not path.is_file() or not is_code_file(path):
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        yield path


def scan(base: Path) -> list[tuple[Path, int, str]]:
    findings: list[tuple[Path, int, str]] = []
    for path in iter_code_files(base):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if looks_spanish(line):
                findings.append((path, number, line.strip()))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=".", help="subtree to scan")
    parser.add_argument("--list", action="store_true", help="print every line")
    args = parser.parse_args()

    base = (ROOT / args.path).resolve()
    if not base.exists():
        sys.exit(f"No such path: {base}")

    findings = scan(base)
    if not findings:
        print("Language check passed: no Spanish found in code files.")
        return 0

    files = {path for path, _, _ in findings}
    print(f"Language check failed: {len(findings)} line(s) in {len(files)} file(s).\n")
    if args.list:
        for path, number, line in findings:
            print(f"  {path.relative_to(ROOT)}:{number}: {line[:100]}")
    else:
        for path in sorted(files):
            count = sum(1 for p, _, _ in findings if p == path)
            print(f"  {count:3d}  {path.relative_to(ROOT)}")
        print("\nRun with --list to see each line.")
    print("\nCode files must be English. See 90-meta/code-conventions.md.")
    print("Suppress a false positive with a trailing `# lang-ok`.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
