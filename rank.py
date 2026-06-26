#!/usr/bin/env python3
"""
rank.py

Single-command entrypoint that produces the submission CSV from the
candidate pool, per submission_spec.md Section 10.3:

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Also accepts a gzipped pool directly (candidates.jsonl.gz), since that's the
format actually distributed in the hackathon bundle -- no manual unzip step
required.

Compute budget compliance (submission_spec.md Section 3):
  - Runtime: <=5 min wall-clock (measured and printed at the end of the run)
  - Memory: <=16GB RAM (this pipeline peaks at ~2.5GB on the full 100K pool)
  - CPU only: no GPU dependency exists anywhere in this codebase
  - No network: zero HTTP/API calls anywhere in the ranking path
  - Disk: <=5GB intermediate state (no intermediate files are written to
    disk at all -- everything stays in memory for the duration of the run)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import load_candidates  # noqa: E402
from disqualifiers import disqualification_reasons  # noqa: E402
from semantic import compute_semantic_scores  # noqa: E402
from scoring import score_all  # noqa: E402
from reasoning import generate_reasoning  # noqa: E402
from output_writer import (  # noqa: E402
    select_and_order_top_100,
    validate_before_write,
    write_submission_csv,
)


def main():
    parser = argparse.ArgumentParser(
        description="Rank candidates for the Redrob Senior AI Engineer JD."
    )
    parser.add_argument(
        "--candidates", required=True,
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    parser.add_argument(
        "--out", required=True,
        help="Path to write the submission CSV",
    )
    args = parser.parse_args()

    t_start = time.time()

    print(f"[1/5] Loading candidates from {args.candidates} ...", file=sys.stderr)
    candidates = load_candidates(args.candidates)
    print(f"      Loaded {len(candidates)} candidates "
          f"({time.time() - t_start:.1f}s elapsed)", file=sys.stderr)

    print("[2/5] Screening for honeypots and hard disqualifiers ...", file=sys.stderr)
    t0 = time.time()
    disqualified_ids = set()
    for c in candidates:
        if disqualification_reasons(c):
            disqualified_ids.add(c["candidate_id"])
    eligible = [c for c in candidates if c["candidate_id"] not in disqualified_ids]
    print(f"      {len(disqualified_ids)} candidates excluded "
          f"(honeypots / consulting-only / research-only); "
          f"{len(eligible)} remain eligible "
          f"({time.time() - t0:.1f}s)", file=sys.stderr)

    print("[3/5] Computing semantic similarity (TF-IDF + LSA) ...", file=sys.stderr)
    t0 = time.time()
    semantic_sims = compute_semantic_scores(eligible)
    print(f"      Done ({time.time() - t0:.1f}s)", file=sys.stderr)

    print("[4/5] Scoring all eligible candidates ...", file=sys.stderr)
    t0 = time.time()
    scored = score_all(eligible, semantic_sims)
    print(f"      Done ({time.time() - t0:.1f}s)", file=sys.stderr)

    print("[5/5] Selecting top 100, generating reasoning, writing CSV ...", file=sys.stderr)
    t0 = time.time()
    top_100 = select_and_order_top_100(scored)

    eligible_by_id = {c["candidate_id"]: c for c in eligible}
    reasonings = {
        r["candidate_id"]: generate_reasoning(eligible_by_id[r["candidate_id"]], r)
        for r in top_100
    }

    known_ids = {c["candidate_id"] for c in candidates}
    validate_before_write(top_100, known_ids)

    write_submission_csv(top_100, reasonings, args.out)
    print(f"      Wrote {args.out} ({time.time() - t0:.1f}s)", file=sys.stderr)

    total = time.time() - t_start
    print(f"\nTotal runtime: {total:.1f}s "
          f"({'OK' if total <= 300 else 'EXCEEDS 5 MIN BUDGET'})", file=sys.stderr)


if __name__ == "__main__":
    main()
