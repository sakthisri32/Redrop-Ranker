"""
output_writer.py

Builds the final submission CSV, enforcing every rule in submission_spec.md
Section 2-3 explicitly and in code -- not by assumption. Each rule below is
cross-referenced to where it's enforced.

  - Exactly 100 data rows                  -> enforced by slicing top-100
  - candidate_id,rank,score,reasoning       -> exact header, exact column order
  - rank 1-100, each exactly once           -> enforced by construction (we
                                                assign rank = position+1 after
                                                sorting, asserted before write)
  - candidate_id unique, exists in pool     -> enforced by construction (we
                                                only ever select from the
                                                loaded candidate pool, and
                                                assert uniqueness before write)
  - score non-increasing with rank          -> enforced by stable sort
                                                descending on final_score
  - tie-break: candidate_id ascending       -> stable sort's secondary key is
                                                candidate_id ascending,
                                                applied BEFORE the score sort
                                                so ties resolve correctly
                                                under Python's stable sort
  - UTF-8 encoding, .csv extension          -> enforced by `open(..., encoding=
                                                "utf-8")` and caller-supplied
                                                filename
"""

from __future__ import annotations

import csv
from pathlib import Path


REQUIRED_HEADER = ["candidate_id", "rank", "score", "reasoning"]


def select_and_order_top_100(scored_results: list[dict]) -> list[dict]:
    """Given score_candidate() output for the (already honeypot-filtered)
    candidate pool, select the top 100 and assign ranks 1-100.

    Sort strategy: Python's sort is stable, so we sort ascending by
    candidate_id FIRST, then sort descending by the 4-decimal-ROUNDED
    final_score (matching what's actually written to the CSV and what the
    organizers' validator will parse back). Equal-score candidates retain
    their candidate_id-ascending relative order from the first pass after
    the stable second sort -- which is exactly the tie-break rule
    submission_spec.md Section 3 requires ("Break score ties
    deterministically ... by candidate_id ascending"). Sorting on the
    rounded value (rather than the raw float) guarantees the rank order we
    assign here can never disagree with the tie-break check the validator
    performs against the rounded values on disk.
    """
    pool = sorted(scored_results, key=lambda r: r["candidate_id"])
    pool = sorted(pool, key=lambda r: round(r["final_score"], 4), reverse=True)

    top_100 = pool[:100]

    for i, r in enumerate(top_100):
        r["rank"] = i + 1

    return top_100


def validate_before_write(rows: list[dict], known_candidate_ids: set[str]) -> None:
    """Defensive self-check mirroring validate_submission.py, run BEFORE
    writing the file so a broken submission never reaches disk silently.

    IMPORTANT: this validates against the 4-decimal-ROUNDED score, because
    that's what actually gets written to the CSV and is what the
    organizers' validator will parse back with float(). Validating against
    the unrounded float could pass here while failing after rounding
    collapses two close-but-distinct scores into a tie (or, in a pathological
    case, flips their relative order at the 5th decimal) -- so we re-derive
    rank/order from the rounded value to guarantee what we check is what we
    ship.
    """
    assert len(rows) == 100, f"Expected exactly 100 rows, got {len(rows)}"

    ranks = [r["rank"] for r in rows]
    assert sorted(ranks) == list(range(1, 101)), "Ranks must be exactly 1..100, each once"

    ids = [r["candidate_id"] for r in rows]
    assert len(set(ids)) == 100, "candidate_id values must be unique"
    for cid in ids:
        assert cid in known_candidate_ids, f"candidate_id {cid} not found in candidates pool"

    rounded_scores = [round(r["final_score"], 4) for r in rows]
    for i in range(len(rounded_scores) - 1):
        assert rounded_scores[i] >= rounded_scores[i + 1], (
            f"score must be non-increasing with rank: "
            f"rank {i+1} ({rounded_scores[i]}) < rank {i+2} ({rounded_scores[i+1]})"
        )

    # tie-break check: for any equal adjacent ROUNDED scores, candidate_id
    # must ascend -- using the rounded value since that's what's on disk.
    for i in range(len(rows) - 1):
        if rounded_scores[i] == rounded_scores[i + 1]:
            assert ids[i] < ids[i + 1], (
                f"Equal scores at ranks {i+1} and {i+2} must break ties by "
                f"candidate_id ascending; got {ids[i]!r} then {ids[i+1]!r}"
            )


def write_submission_csv(rows: list[dict], reasonings: dict[str, str], out_path: str | Path) -> None:
    out_path = Path(out_path)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_HEADER)
        for r in rows:
            cid = r["candidate_id"]
            writer.writerow([
                cid,
                r["rank"],
                f"{r['final_score']:.4f}",
                reasonings.get(cid, ""),
            ])
