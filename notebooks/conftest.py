"""Skips the notebooks that need data this computer does not have: the paths in their cells tagged "data"."""
import json
import re
from pathlib import Path

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.suffix == ".ipynb":
            cells = json.loads(item.path.read_text(encoding="utf-8"))["cells"]
            paths = [Path(p) for cell in cells if "data" in cell["metadata"].get("tags", [])
                     for p in re.findall(r'Path\(r"([^"]+)"\)', "".join(cell["source"]))]
            if missing := [p for p in paths if not p.exists()]:
                item.add_marker(pytest.mark.skip(reason=f"No {missing[0]} on this computer"))
