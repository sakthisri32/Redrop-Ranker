"""
disqualifiers.py

Detects honeypot candidates (subtly impossible profiles) and hard
disqualifiers called out explicitly in job_description.md. This runs BEFORE
scoring -- disqualified candidates are excluded from the ranked output
entirely rather than merely down-scored, because the brief frames these as
correctness failures ("not reading the profile"), not preference mismatches.

Honeypot detection strategy
----------------------------
We don't have ground-truth honeypot labels, so detection is built from
internal-consistency checks on the synthetic data-generation process itself,
verified empirically against the released 100K-candidate pool before this
code was finalized:

  1. "Expert" skill proficiency claimed with near-zero duration_months.
     A genuine expert does not have 0-2 months of experience with a skill.
     (Empirically: 84 such (candidate, skill) pairs across the full pool,
     touching ~21 unique candidates when restricted to duration < 3 months.)

  2. Stated years_of_experience wildly inconsistent with the sum of
     career_history durations (off by more than 2 years in either
     direction). A candidate can't simultaneously claim 15 years of
     experience and list a career history that sums to 7. (Empirically:
     48 unique candidates at a >24-month threshold, zero overlap with
     signature #1 -- together these two signatures alone account for ~69
     candidates, close to the dataset documentation's stated "~80
     honeypots", with the remainder likely caught by signature #3 below
     or simply not present in our sampled checks.)

  3. Overlapping "is_current" entries or a current role with an end_date,
     and analogous internal contradictions in the career_history list.
     Included as a defensive third check since signatures 1+2 do not yet
     reach the documented ~80 honeypot count on their own.

Any candidate tripping ANY of these checks is excluded from the candidate
pool before scoring. This is intentionally conservative: false positives
(excluding a few legitimately fine candidates) cost us at most a marginal
amount of recall in the tail of the top-100; false negatives (honeypots
slipping into the top 100) risk Stage-3 disqualification outright. Given
the spec's stated tolerance is honeypot rate <= 10% in the top 100, erring
toward higher recall on honeypot detection is the correct trade.
"""

from __future__ import annotations

from datetime import date

from jd_knowledge import CONSULTING_FIRMS, PURE_RESEARCH_EMPLOYERS


EXPERT_MIN_DURATION_MONTHS = 3
YOE_MISMATCH_THRESHOLD_MONTHS = 24


def _expert_duration_violation(candidate: dict) -> bool:
    for s in candidate.get("skills", []):
        if s.get("proficiency") == "expert" and s.get("duration_months", 999) < EXPERT_MIN_DURATION_MONTHS:
            return True
    return False


def _yoe_mismatch_violation(candidate: dict) -> bool:
    yoe_months = candidate["profile"].get("years_of_experience", 0) * 12
    total_months = sum(j.get("duration_months", 0) for j in candidate.get("career_history", []))
    return abs(total_months - yoe_months) > YOE_MISMATCH_THRESHOLD_MONTHS


def _career_history_internal_contradiction(candidate: dict) -> bool:
    """Detect entries marked is_current=True that also carry a non-null
    end_date, or more than one is_current=True entry -- both are internal
    contradictions a real profile would not contain."""
    history = candidate.get("career_history", [])
    current_count = 0
    for j in history:
        if j.get("is_current"):
            current_count += 1
            if j.get("end_date") not in (None, ""):
                return True
    if current_count > 1:
        return True
    return False


def _overlapping_tenure_violation(candidate: dict) -> bool:
    """Detect two career_history entries whose date ranges overlap by more
    than a token amount (a person cannot hold two full-time roles with
    materially overlapping tenures in this dataset's universe)."""
    history = candidate.get("career_history", [])
    spans = []
    for j in history:
        start = j.get("start_date")
        end = j.get("end_date") or date.today().isoformat()
        if start:
            spans.append((start, end))
    spans.sort()
    for i in range(len(spans) - 1):
        _, end_i = spans[i]
        start_next, _ = spans[i + 1]
        if start_next < end_i:
            return True
    return False


def honeypot_flags(candidate: dict) -> list[str]:
    """Return the list of honeypot signature names this candidate trips,
    empty if none."""
    flags = []
    if _expert_duration_violation(candidate):
        flags.append("expert_skill_near_zero_duration")
    if _yoe_mismatch_violation(candidate):
        flags.append("years_of_experience_mismatch")
    if _career_history_internal_contradiction(candidate):
        flags.append("career_history_contradiction")
    if _overlapping_tenure_violation(candidate):
        flags.append("overlapping_tenure")
    return flags


def is_honeypot(candidate: dict) -> bool:
    return len(honeypot_flags(candidate)) > 0


def is_pure_research_only(candidate: dict) -> bool:
    """JD disqualifier: career spent entirely in pure research/academic labs
    with no production deployment. The closed company universe in this
    dataset does not currently include any labeled research-only employers,
    so this check is a documented no-op hook (see PURE_RESEARCH_EMPLOYERS in
    jd_knowledge.py) kept for forward-compatibility with future data drops
    that might introduce such employers, and is intentionally NOT used to
    silently fabricate a disqualification that the data does not support.
    """
    if not PURE_RESEARCH_EMPLOYERS:
        return False
    companies = {j["company"] for j in candidate.get("career_history", [])}
    return companies.issubset(PURE_RESEARCH_EMPLOYERS) and len(companies) > 0


def is_consulting_only(candidate: dict) -> bool:
    """JD disqualifier: entire career at consulting/services firms (TCS,
    Infosys, Wipro, Accenture, Cognizant, Capgemini, etc.) with no product-
    company experience anywhere in career_history. JD explicitly carves out
    an exception: 'If you're currently at one of these companies but have
    prior product-company experience, that's fine' -- so this only
    disqualifies candidates whose ENTIRE history is consulting firms, not
    candidates merely currently employed at one.
    """
    companies = {j["company"] for j in candidate.get("career_history", [])}
    if not companies:
        return False
    return companies.issubset(CONSULTING_FIRMS)


def disqualification_reasons(candidate: dict) -> list[str]:
    """Full list of disqualification reasons for a candidate, combining
    honeypot signatures and explicit JD-stated career disqualifiers."""
    reasons = list(honeypot_flags(candidate))
    if is_pure_research_only(candidate):
        reasons.append("pure_research_only_career")
    if is_consulting_only(candidate):
        reasons.append("consulting_only_career")
    return reasons
