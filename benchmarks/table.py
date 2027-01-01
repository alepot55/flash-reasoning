#!/usr/bin/env python3
"""The tables of the README, from benchmarks/results.

    python benchmarks/table.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
NAMES = {
    "ours": "flash-reasoning", "fasttree": "FastTree", "cascade": "FlashInfer, cascade",
    "flashinfer": "FlashInfer, paged", "flashinfer_tc": "FlashInfer, paged, tensor cores",
    "v1": "version 0.1", "copies": "0.1, a copy each",
}  # fmt: skip


def table(name: str) -> str:
    """Microseconds for each tree. The fastest are bold, with those within 3 percent of it."""
    rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
    used = [n for n in NAMES if any(n in row["ms"] for row in rows)]
    lines = ["| Tree | " + " | ".join(NAMES[n] for n in used) + " |", "| --- |" + " ---: |" * len(used)]
    for row in rows:
        best = min(row["ms"].values())
        cells = []
        for n in used:
            ms = row["ms"].get(n)
            text = "" if ms is None else f"{ms * 1000:,.0f}"
            cells.append(f"**{text}**" if ms is not None and ms <= 1.03 * best else text)
        lines.append("| " + " | ".join([row["tree"].replace(" x ", " × "), *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    for path in sorted(RESULTS.glob("*.json")):
        print(f"{path.stem}\n\n{table(path.stem)}\n")
