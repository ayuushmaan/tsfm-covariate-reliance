"""Validate paper structure without compiling LaTeX.

Usage:
    python scripts/audit/validate_paper.py paper/main.tex
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:ref|eqref)\{([^}]+)\}")
CITE_RE = re.compile(r"\\(?:citep|citet|cite)\{([^}]+)\}")
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
BIB_RE = re.compile(r"@\w+\{([^,\s]+)\s*,")


def _strip_comments(text: str) -> str:
    return "\n".join(line.split("%", 1)[0] for line in text.splitlines())


def validate(main: Path, bib: Path) -> dict:
    text = main.read_text(encoding="utf-8")
    code = _strip_comments(text)
    inputs = INPUT_RE.findall(code)
    input_texts = []
    for name in inputs:
        path = main.parent / (name if name.endswith(".tex") else f"{name}.tex")
        if path.exists():
            input_texts.append(_strip_comments(path.read_text(encoding="utf-8")))
    full_code = code + "\n" + "\n".join(input_texts)
    labels = set(LABEL_RE.findall(full_code))
    refs = set(REF_RE.findall(full_code))
    bib_keys = set(BIB_RE.findall(bib.read_text(encoding="utf-8"))) if bib.exists() else set()
    cites = {key.strip() for group in CITE_RE.findall(full_code) for key in group.split(",") if key.strip()}

    missing_refs = sorted(refs - labels)
    missing_cites = sorted(cites - bib_keys)
    missing_inputs = sorted({
        name for name in inputs
        if not (main.parent / (name if name.endswith(".tex") else f"{name}.tex")).exists()
    })
    brace_depth = 0
    for line in full_code.splitlines():
        for index, char in enumerate(line):
            if char == "{" and (index == 0 or line[index - 1] != "\\"):
                brace_depth += 1
            elif char == "}" and (index == 0 or line[index - 1] != "\\"):
                brace_depth -= 1
    errors = []
    if missing_refs:
        errors.append(f"missing refs: {missing_refs}")
    if missing_cites:
        errors.append(f"missing cites: {missing_cites}")
    if missing_inputs:
        errors.append(f"missing inputs: {missing_inputs}")
    if brace_depth != 0:
        errors.append(f"unbalanced braces: depth {brace_depth}")

    return {
        "main": str(main),
        "labels": len(labels),
        "refs": len(refs),
        "bib_keys": len(bib_keys),
        "cites": len(cites),
        "inputs": inputs,
        "tabular_begin": code.count("\\begin{tabular}"),
        "tabular_star_begin": code.count("\\begin{tabular*}"),
        "errors": errors,
        "passed": not errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", nargs="?", default="paper/main.tex")
    parser.add_argument("--bib", default=None)
    args = parser.parse_args()
    main_path = Path(args.main)
    bib_path = Path(args.bib or main_path.parent / "references.bib")
    summary = validate(main_path, bib_path)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
