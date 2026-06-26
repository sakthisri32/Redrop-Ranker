"""
test_output_writer.py

Unit tests targeting the exact submission_spec.md rules: 100 rows, ranks
1-100 unique, scores non-increasing, candidate_id-ascending tie-break.
"""

import sys
import tempfile
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from output_writer import (  # noqa: E402
    select_and_order_top_100, validate_before_write, write_submission_csv,
)


def _fake_results(n, scores):
    """Build n fake scored-candidate dicts with given scores, ids
    CAND_0000001 .. CAND_000000n in insertion order (NOT sorted), to
    exercise the sort/tie-break logic properly."""
    out = []
    for i in range(n):
        out.append({
            "candidate_id": f"CAND_{i+1:07d}",
            "final_score": scores[i],
            "components": {}, "matched_must_haves": [], "behavioral_factors": {},
        })
    return out


def test_select_top_100_from_larger_pool():
    scores = [0.9 - i * 0.001 for i in range(500)]
    results = _fake_results(500, scores)
    top100 = select_and_order_top_100(results)
    assert len(top100) == 100
    assert [r["rank"] for r in top100] == list(range(1, 101))
    # highest score should be rank 1
    assert top100[0]["final_score"] == max(scores)


def test_scores_non_increasing_after_selection():
    scores = [0.5 + (i % 7) * 0.01 for i in range(300)]  # not sorted, has repeats
    results = _fake_results(300, scores)
    top100 = select_and_order_top_100(results)
    vals = [r["final_score"] for r in top100]
    for i in range(len(vals) - 1):
        assert round(vals[i], 4) >= round(vals[i + 1], 4)


def test_tie_break_by_candidate_id_ascending():
    # Build a pool where many candidates share the EXACT same score so the
    # tie-break logic is actually exercised, with ids deliberately out of
    # order in the input list.
    n = 150
    results = _fake_results(n, [0.5] * n)
    # shuffle id order in the input to make sure sort isn't accidentally
    # relying on input order
    import random
    random.seed(0)
    random.shuffle(results)

    top100 = select_and_order_top_100(results)
    ids = [r["candidate_id"] for r in top100]
    # all scores equal -> ids must be in ascending order across all 100 ranks
    assert ids == sorted(ids)


def test_validate_before_write_passes_on_good_data():
    scores = [0.9 - i * 0.001 for i in range(100)]
    results = _fake_results(100, scores)
    top100 = select_and_order_top_100(results)
    known_ids = {r["candidate_id"] for r in top100}
    validate_before_write(top100, known_ids)  # should not raise


def test_validate_before_write_catches_wrong_row_count():
    scores = [0.9 - i * 0.001 for i in range(50)]
    results = _fake_results(50, scores)
    # manually fake ranks since select_and_order_top_100 would only return 50
    for i, r in enumerate(results):
        r["rank"] = i + 1
    known_ids = {r["candidate_id"] for r in results}
    try:
        validate_before_write(results, known_ids)
        assert False, "should have raised"
    except AssertionError as e:
        assert "100 rows" in str(e)


def test_validate_before_write_catches_unknown_candidate_id():
    scores = [0.9 - i * 0.001 for i in range(100)]
    results = _fake_results(100, scores)
    top100 = select_and_order_top_100(results)
    known_ids = {r["candidate_id"] for r in top100}
    known_ids.discard(top100[5]["candidate_id"])  # remove one from the "known" pool
    try:
        validate_before_write(top100, known_ids)
        assert False, "should have raised"
    except AssertionError as e:
        assert "not found" in str(e)


def test_write_submission_csv_round_trips_correctly():
    scores = [0.95 - i * 0.005 for i in range(100)]
    results = _fake_results(100, scores)
    top100 = select_and_order_top_100(results)
    reasonings = {r["candidate_id"]: f"Reasoning for {r['candidate_id']}." for r in top100}

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "submission.csv"
        write_submission_csv(top100, reasonings, out_path)

        with open(out_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            assert header == ["candidate_id", "rank", "score", "reasoning"]
            rows = list(reader)
            assert len(rows) == 100
            ranks_seen = set()
            for row in rows:
                cid, rank, score, reasoning = row
                assert cid.startswith("CAND_")
                rank_int = int(rank)
                assert 1 <= rank_int <= 100
                assert rank_int not in ranks_seen
                ranks_seen.add(rank_int)
                float(score)  # must parse as float
                assert reasoning  # non-empty


if __name__ == "__main__":
    import inspect
    test_fns = [obj for name, obj in list(globals().items())
                if name.startswith("test_") and inspect.isfunction(obj)]
    failures = 0
    for fn in test_fns:
        try:
            fn()
            print(f"PASS: {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL: {fn.__name__}: {e}")
    print(f"\n{len(test_fns) - failures}/{len(test_fns)} passed")
    sys.exit(1 if failures else 0)
