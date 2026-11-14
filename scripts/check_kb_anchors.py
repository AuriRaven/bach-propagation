#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Verify that KB anchors in this repo point at notes that exist.

Source files may carry a one-line anchor naming the knowledge-base notes that
explain them:

    # KB: BP-ENG-0117, BP-METH-0008        (Python)
    // KB: BP-ENG-0117                     (TypeScript)

This checker collects every anchor and confirms each id exists in the sibling
knowledge base. A dangling anchor means a note was renamed, deleted or never
written, and the explanation a reader is promised is not there.

The knowledge base is looked up at ../bach-propagation-kb, or wherever
--kb-path points. When it is absent the check reports and exits 0, so a
contributor without the sibling repo cloned is not blocked.

Usage:
    python scripts/check_kb_anchors.py
    python scripts/check_kb_anchors.py --kb-path ../bach-propagation-kb
    python scripts/check_kb_anchors.py --list    # show every anchor found
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ANCHOR_RE = re.compile(r"(?:#|//|%|--)\s*KB:\s*([A-Z0-9 ,\-]+)")
ID_RE = re.compile(r"BP-[A-Z]+-\d{4}")
FRONTMATTER_ID_RE = re.compile(r"^\s*id:\s*(BP-[A-Z]+-\d{4})\s*$", re.MULTILINE)

SOURCE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".sh", ".yml", ".yaml", ".tex"}
SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".next",
              ".ruff_cache", ".pytest_cache", "data", "checkpoints", "results",
              "reports", "dist", "build"}


def known_ids(kb_path: Path) -> set[str]:
    ids: set[str] = set()
    for note in kb_path.rglob("*.md"):
        if any(part in {".git", ".obsidian", "node_modules"} for part in note.parts):
            continue
        try:
            head = note.read_text(encoding="utf-8")[:2000]
        except (UnicodeDecodeError, OSError):
            continue
        ids.update(FRONTMATTER_ID_RE.findall(head))
    return ids


def find_anchors() -> list[tuple[Path, int, str]]:
    found: list[tuple[Path, int, str]] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        # This file documents the anchor format, so its examples are not anchors.
        if path.name == "check_kb_anchors.py":
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            match = ANCHOR_RE.search(line)
            if match:
                for note_id in ID_RE.findall(match.group(1)):
                    found.append((rel, number, note_id))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kb-path", default="../bach-propagation-kb")
    parser.add_argument("--list", action="store_true", help="show every anchor")
    args = parser.parse_args()

    anchors = find_anchors()
    if not anchors:
        print("No KB anchors found in this repo yet.")
        return 0

    kb = (ROOT / args.kb_path).resolve()
    if not kb.is_dir():
        print(f"{len(anchors)} anchor(s) found, but the knowledge base is not at {kb}.")
        print("Not verified. Clone bach-propagation-kb beside this repo to check them.")
        return 0

    ids = known_ids(kb)
    print(f"{len(anchors)} anchor(s) checked against {len(ids)} note(s) in the KB.\n")

    if args.list:
        for rel, number, note_id in anchors:
            mark = "ok " if note_id in ids else "MISS"
            print(f"  {mark} {rel}:{number} -> {note_id}")
        print()

    dangling = [(rel, number, nid) for rel, number, nid in anchors if nid not in ids]
    if not dangling:
        print("All KB anchors resolve.")
        return 0

    print(f"{len(dangling)} dangling anchor(s):")
    for rel, number, note_id in dangling:
        print(f"  x {rel}:{number} -> {note_id} does not exist in the KB")
    print("\nEither the note was renamed or deleted, or it was never written.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
