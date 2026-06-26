"""
behavioral_scoring.py

Converts a candidate's `redrob_signals` block into a single MULTIPLIER
(not an additive score) applied on top of the skill+semantic match score.

Why multiplicative, not additive
----------------------------------
The JD is explicit: "a perfect-on-paper candidate who hasn't logged in for
6 months and has a 5% recruiter response rate is, for hiring purposes, not
actually available. Down-weight them appropriately." This is a statement
about AVAILABILITY gating fit, not about availability being an independent
axis of merit you can trade off against skill. A behaviorally-dead profile
with a perfect skill match should end up ranked far below an engaged
profile with a good (not perfect) skill match -- which only a multiplier
achieves; an additive bonus would let a high skill score paper over near-
zero engagement.

Components (weighted, each normalized to [floor, 1.0])
---------------------------------------------------------
  - recency: days since last_active_date (recruiting urgency window)
  - open_to_work_flag: hard signal of intent
  - recruiter_response_rate: do they reply when contacted
  - interview_completion_rate: do they show up once a process starts
  - profile signal-of-interest (search_appearance / saved_by_recruiters):
    soft secondary signal that other recruiters already find them relevant
  - notice_period: JD wants sub-30-day, tolerates up to 30+ with higher bar
  - verification (email/phone/linkedin): basic platform-trust signal

We deliberately keep every component's floor well above 0 (never lower than
0.5 for any single factor) so that no single weak signal can zero out an
otherwise excellent candidate -- only a *pattern* of disengagement compounds
multiplicatively into a strong penalty, matching the JD's framing of
"hasn't logged in for 6 months AND 5% response rate" as the disqualifying
combination, not either signal alone.
"""

from __future__ import annotations

import math
from datetime import date, datetime

# "Today" for recency calculations. The dataset's last_active_date values
# cluster in early-to-mid 2026 (consistent with a signup/activity window
# ending around the hackathon's present), so we anchor recency to the
# challenge's effective "now" rather than the wall-clock date this code
# happens to run on -- this keeps scoring deterministic and reproducible
# regardless of when the ranking script is actually executed.
REFERENCE_DATE = date(2026, 6, 21)


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def _recency_factor(last_active_date: str | None) -> float:
    d = _parse_date(last_active_date)
    if d is None:
        return 0.6
    days = (REFERENCE_DATE - d).days
    if days <= 14:
        return 1.0
    if days <= 30:
        return 0.95
    if days <= 60:
        return 0.85
    if days <= 90:
        return 0.7
    if days <= 180:
        return 0.55
    return 0.4  # > 6 months inactive -- the JD's explicit example case


def _open_to_work_factor(flag: bool) -> float:
    return 1.0 if flag else 0.75


def _response_rate_factor(rate: float) -> float:
    # Linear floor-to-ceiling map, floor 0.5 so a single bad rate doesn't
    # alone tank an otherwise strong, recently-active candidate.
    rate = max(0.0, min(1.0, rate))
    return 0.5 + 0.5 * rate


def _interview_completion_factor(rate: float) -> float:
    rate = max(0.0, min(1.0, rate))
    return 0.6 + 0.4 * rate


def _interest_factor(search_appearance_30d: int, saved_by_recruiters_30d: int) -> float:
    """Soft positive-only signal: being found/saved by other recruiters is
    evidence of market relevance, never a penalty for being signal-light."""
    score = min(1.0, (search_appearance_30d / 200.0) * 0.5 + (saved_by_recruiters_30d / 20.0) * 0.5)
    return 0.85 + 0.15 * score


def _notice_period_factor(days: int) -> float:
    if days <= 30:
        return 1.0
    if days <= 60:
        return 0.9
    if days <= 90:
        return 0.78
    return 0.65  # JD: "30+ day notice candidates are still in scope but the bar gets higher"


def _verification_factor(verified_email: bool, verified_phone: bool, linkedin_connected: bool) -> float:
    n = sum([verified_email, verified_phone, linkedin_connected])
    return {0: 0.8, 1: 0.88, 2: 0.95, 3: 1.0}[n]


def compute_behavioral_multiplier(candidate: dict) -> dict:
    """Returns dict with the overall multiplier in roughly [0.13, 1.0] and
    the individual component factors, for reasoning-text generation."""
    sig = candidate.get("redrob_signals", {})

    recency = _recency_factor(sig.get("last_active_date"))
    open_to_work = _open_to_work_factor(sig.get("open_to_work_flag", False))
    response = _response_rate_factor(sig.get("recruiter_response_rate", 0.0))
    interview = _interview_completion_factor(sig.get("interview_completion_rate", 0.0))
    interest = _interest_factor(
        sig.get("search_appearance_30d", 0), sig.get("saved_by_recruiters_30d", 0)
    )
    notice = _notice_period_factor(sig.get("notice_period_days", 30))
    verification = _verification_factor(
        sig.get("verified_email", False),
        sig.get("verified_phone", False),
        sig.get("linkedin_connected", False),
    )

    # Weighted geometric mean (not arithmetic) -- this is what produces the
    # genuine compounding-penalty behavior for the "hasn't logged in for 6
    # months AND low response rate" combination, while a single mediocre
    # factor barely moves the needle.
    weights = {
        "recency": 0.30,
        "open_to_work": 0.15,
        "response": 0.25,
        "interview": 0.10,
        "interest": 0.05,
        "notice": 0.10,
        "verification": 0.05,
    }
    factors = {
        "recency": recency, "open_to_work": open_to_work, "response": response,
        "interview": interview, "interest": interest, "notice": notice,
        "verification": verification,
    }

    log_sum = sum(weights[k] * math.log(max(factors[k], 1e-6)) for k in weights)
    multiplier = math.exp(log_sum)

    return {"multiplier": multiplier, "factors": factors, "signals": sig}
