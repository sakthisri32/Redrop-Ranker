"""
data_loader.py

Streams the candidate pool from either candidates.jsonl or candidates.jsonl.gz
without ever holding the raw text of all 100K records in memory at once
beyond what's needed to build the feature table. Designed to comfortably fit
the 16GB RAM / 5-minute compute budget even on a modest laptop.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator


def open_candidates_file(path: str | Path):
    """Return a text-mode file handle for .jsonl or .jsonl.gz transparently."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: str | Path) -> Iterator[dict]:
    """Yield one parsed candidate dict per line. Streaming -- O(1) memory
    per record, independent of total pool size."""
    with open_candidates_file(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: str | Path) -> list[dict]:
    """Materialize the full candidate list. At 100K candidates this is a
    few hundred MB of Python objects -- well inside the 16GB budget -- and
    simplifies downstream vectorized feature extraction."""
    return list(iter_candidates(path))
