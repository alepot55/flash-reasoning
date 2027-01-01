"""The numbers in the README are the ones that were recorded."""

from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_tables_are_the_recorded_results() -> None:
    readme = (ROOT / "README.md").read_text()
    tables = runpy.run_path(str(ROOT / "benchmarks/table.py"))
    names = sorted(path.stem for path in tables["RESULTS"].glob("*.json"))
    assert names == ["a10", "a100", "a100-64-8", "h100", "h100-64-8"]
    for name in names:
        assert tables["table"](name) in readme, name
