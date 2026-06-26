# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

A ranking system for the "Senior AI Engineer — Founding Team" role at Redrob
AI, built against the Intelligent Candidate Discovery & Ranking Challenge.

## TL;DR

```bash
pip install -r requirements.txt
python rank.py --candidates ./data/candidates.jsonl.gz --out ./submission.csv
python validate_submission.py ./submission.csv
```

Runtime: **~35 seconds** on a single CPU core (5-minute budget). Peak memory:
**~2.5 GB** (16 GB budget). No GPU, no network calls, no intermediate files
written to disk.

## What this does

Produces a ranked top-100 shortlist (`candidate_id,rank,score,reasoning`)
from the 100,000-candidate pool for the released job description, per
`submission_spec.md`.

## Architecture

```
candidates.jsonl(.gz)
        |
        v
[1] data_loader.py        -- stream-parse JSONL (works on raw or gzipped)
        |
        v
[2] disqualifiers.py       -- remove honeypots & JD-stated hard disqualifiers
        |                      BEFORE scoring (not just down-rank them)
        v
[3] semantic.py            -- TF-IDF + truncated SVD (LSA) similarity between
        |                      candidate text and the JD's semantic target
        v
[4] scoring.py             -- combine skill-trust, semantic similarity,
        |                      title tier, experience fit, company type,
        |                      location fit into a base match score, then
        |                      apply the behavioral multiplier
        v
[5] reasoning.py           -- generate honest, component-grounded reasoning
        |                      text for the top 100 (never free-generated)
        v
[6] output_writer.py       -- select/rank top 100, enforce every format rule
        |                      from submission_spec.md, write the CSV
        v
   submission.csv
```

Each module is independently testable (`tests/`) and the JD's interpretation
lives in one place (`src/jd_knowledge.py`), so swapping in a different JD is
a data change, not a code change.

## Why this design (the short version)

**Why not call an LLM per candidate?** The spec's compute budget (5 min,
16GB RAM, CPU-only, no network) makes that arithmetically impossible at
100K candidates, and the spec says so explicitly. We use a small,
fully-local scoring model instead.

**Why not embeddings-only or rules-only?** Empirical analysis of the
released dataset showed:
- Skill *names* are drawn from a 133-term vocabulary distributed almost
  uniformly across the whole pool — the name alone carries little signal.
  What matters is `proficiency × duration_months × endorsements`, i.e.
  whether the claimed skill is actually *trusted* by the data (see
  `skill_scoring.py`). This is the direct countermeasure to the
  keyword-stuffer trap the JD calls out.
- `career_history[].description` fields are drawn from a small fixed pool
  of ~42 templates *not tied to the listed title* — they're noise for
  matching purposes and are deliberately excluded from the semantic
  similarity input.
- `current_title` is a low-noise, highly informative field (unlike skill
  names), so it's weighted heavily (`jd_knowledge.py` title tiers).
- A small number of candidates use plain-language, paraphrased skill names
  ("Vector Representations", "Search Infrastructure", "Ranking Systems")
  instead of trendy buzzwords, while having deep, well-evidenced experience
  at senior AI titles in top product companies — these are the "Tier 5"
  candidates the JD explicitly says are easy to miss with keyword matching.
  The combination of skill-trust scoring (not name-matching) and semantic
  similarity (which captures *meaning*, not exact terms) recovers these.

**Why TF-IDF + SVD instead of a neural embedding model?** See the detailed
rationale in `src/semantic.py`'s module docstring — in short: it avoids a
~500MB+ model dependency that has to download/load correctly inside an
unknown sandboxed Docker container at Stage 3 with no network access, it
matches the spec's own suggestion ("compact local models"), and it gets the
specific job we need semantic similarity for (catching plain-language
matches and obviously-wrong-context keyword use) without the risk.

**Why exclude honeypots before scoring rather than down-rank them?**
The spec frames honeypot leakage as a correctness failure ("your system
isn't reading profiles"), with a hard 10%-in-top-100 disqualification
threshold at Stage 3 — not a soft preference to be traded off against skill
match. We detect them via internal-consistency checks
(`disqualifiers.py`) verified empirically against the released 100K pool:
69 candidates flagged via two independent zero-overlap signatures, close to
the dataset documentation's stated "~80 honeypots".

**Why a behavioral *multiplier*, not an additive bonus?** The JD says
explicitly: "a perfect-on-paper candidate who hasn't logged in for 6 months
and has a 5% recruiter response rate is, for hiring purposes, not actually
available. Down-weight them appropriately." A multiplier is the only
construction where a behaviorally-dead profile can't have its skill match
"buy back" availability — see `behavioral_scoring.py`.

## Validated results

On the full released 100K-candidate pool:
- Runtime: ~35s end-to-end (load + disqualify + semantic + score + write)
- Peak memory: ~2.5 GB
- Honeypot rate in top 100: **0%** (verified directly against
  `disqualifiers.py`'s own detection logic)
- Reasoning uniqueness: **100/100** distinct strings, none templated with
  only a name swapped
- Title distribution in top 100: 100% genuine AI/ML/search/applied-science
  titles — zero off-target titles (e.g. no "Marketing Manager" leakage)
  despite some such candidates carrying heavily AI-keyword-stuffed skill
  lists
- Deterministic and reproducible: byte-identical output verified across two
  independent environments (different numpy/scikit-learn point versions)

## Repository layout

```
rank.py                  # single-command entrypoint
requirements.txt         # numpy + scikit-learn only, no GPU deps
validate_submission.py   # organizer-provided format validator
src/
  jd_knowledge.py         # structured, human-reviewed JD interpretation
  data_loader.py           # streaming JSONL/gzip loader
  disqualifiers.py         # honeypot + hard-disqualifier detection
  skill_scoring.py          # trust-weighted skill match
  semantic.py                # TF-IDF + SVD semantic similarity
  behavioral_scoring.py       # redrob_signals -> availability multiplier
  scoring.py                   # combines everything into final_score
  reasoning.py                  # component-grounded reasoning text
  output_writer.py               # rank/tie-break/format enforcement
tests/
  test_disqualifiers.py    # 10 unit tests on honeypot/disqualifier logic
  test_output_writer.py    # 7 unit tests on format/tie-break compliance
data/
  candidates.jsonl.gz      # the released candidate pool (gzipped)
  sample_candidates.json
  candidate_schema.json
sandbox_app.py            # Streamlit app for the required sandbox link
```

## Running the tests

```bash
python tests/test_disqualifiers.py
python tests/test_output_writer.py
```

All 17 tests pass as of this submission.

## Compute environment used for development/validation

See `submission_metadata.yaml` for the full declaration. Validated to run
identically in a from-scratch virtual environment with the exact pinned
`requirements.txt` versions, separate from the development environment.

## AI tools used

See `submission_metadata.yaml`. Declared honestly per the spec.
