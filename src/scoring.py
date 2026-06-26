"""
scoring.py

Combines all individual signal modules into a single composite score per
candidate, plus the structured component breakdown needed to generate
honest, specific, non-templated-feeling reasoning text.

Composite formula
------------------
    base_match = (
          0.34 * must_have_skill_score
        + 0.20 * semantic_similarity
        + 0.20 * title_tier_score        (normalized 0-1)
        + 0.10 * experience_fit_score
        + 0.08 * nice_to_have_skill_score
        + 0.05 * company_type_score
        + 0.03 * location_fit_score
    )

    final_score = base_match * behavioral_multiplier

Why this weighting
--------------------
The JD's single strongest, most explicit instruction is to reason about
"the gap between what the JD says and what the JD means" rather than
keyword-count skills. Skill trust score (0.34) and semantic similarity
(0.20) together carry just over half the base weight because they're the
two components built specifically to survive both directions of gaming
(keyword-stuffing with no depth, and plain-language candidates with real
depth but no trendy vocabulary). Title tier (0.20) is weighted heavily
because, empirically, title is the dataset's lowest-noise signal -- unlike
skill names, current_title is not randomly assigned, and the JD explicitly
describes title-based disqualification ("a candidate who has all the AI
keywords ... but whose title is 'Marketing Manager' is not a fit").
Experience fit, nice-to-haves, company type, and location are real but
secondary signals per the JD's own framing ("we'll seriously consider
candidates outside the band if other signals are strong").

The behavioral multiplier is applied LAST, multiplicatively, against the
full base_match -- exactly mirroring the JD's instruction to treat
behavioral signals as availability gating, not an additive bonus.
"""

from __future__ import annotations

import numpy as np

from jd_knowledge import (
    TITLE_TIER_SCORE, CONSULTING_FIRMS, HIGH_RELEVANCE_EMPLOYERS,
    PREFERRED_CITIES, NCR_CITIES, WELCOME_CITIES,
    EXPERIENCE_BAND_MIN, EXPERIENCE_BAND_MAX,
    EXPERIENCE_SOFT_MIN, EXPERIENCE_SOFT_MAX,
)
from skill_scoring import compute_skill_match
from behavioral_scoring import compute_behavioral_multiplier

WEIGHTS = {
    "must_have_skill": 0.34,
    "semantic": 0.20,
    "title_tier": 0.20,
    "experience_fit": 0.10,
    "nice_to_have_skill": 0.08,
    "company_type": 0.05,
    "location_fit": 0.03,
}


def _title_tier_score(title: str) -> float:
    tier = TITLE_TIER_SCORE.get(title, 1)  # unseen titles default to low-but-not-zero tier 1
    return tier / 5.0


def _experience_fit_score(years: float) -> float:
    if EXPERIENCE_BAND_MIN <= years <= EXPERIENCE_BAND_MAX:
        return 1.0
    if years < EXPERIENCE_BAND_MIN:
        if years <= EXPERIENCE_SOFT_MIN:
            # smooth falloff below the soft floor, never quite zero
            return max(0.15, 0.4 * (years / EXPERIENCE_SOFT_MIN))
        span = EXPERIENCE_BAND_MIN - EXPERIENCE_SOFT_MIN
        return 0.4 + 0.6 * ((years - EXPERIENCE_SOFT_MIN) / span)
    # years > EXPERIENCE_BAND_MAX
    if years >= EXPERIENCE_SOFT_MAX:
        return max(0.25, 0.5 - 0.02 * (years - EXPERIENCE_SOFT_MAX))
    span = EXPERIENCE_SOFT_MAX - EXPERIENCE_BAND_MAX
    return 1.0 - 0.5 * ((years - EXPERIENCE_BAND_MAX) / span)


def _company_type_score(candidate: dict) -> float:
    current_company = candidate["profile"].get("current_company", "")
    companies = {j["company"] for j in candidate.get("career_history", [])}
    has_product_experience = bool(companies - CONSULTING_FIRMS)
    score = 0.5 if has_product_experience else 0.2
    if current_company in HIGH_RELEVANCE_EMPLOYERS:
        score = min(1.0, score + 0.5)
    return score


def _location_fit_score(candidate: dict) -> float:
    p = candidate["profile"]
    location = p.get("location", "")
    country = p.get("country", "")
    willing_to_relocate = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)

    city = location.split(",")[0].strip() if location else ""

    if country != "India":
        return 0.5 if willing_to_relocate else 0.15

    if city in PREFERRED_CITIES or city in NCR_CITIES:
        return 1.0
    if city in WELCOME_CITIES:
        return 0.85
    # Other India cities -- JD is hybrid/flexible-cadence and welcomes
    # India broadly; relocation willingness gives a modest further bump
    # since the role explicitly favors Pune/Noida presence.
    return 0.7 if willing_to_relocate else 0.55


def score_candidate(candidate: dict, semantic_sim: float) -> dict:
    """Compute the full structured score breakdown for one candidate."""
    p = candidate["profile"]

    skill_result = compute_skill_match(candidate)
    title_score = _title_tier_score(p.get("current_title", ""))
    experience_score = _experience_fit_score(p.get("years_of_experience", 0))
    company_score = _company_type_score(candidate)
    location_score = _location_fit_score(candidate)
    behavioral = compute_behavioral_multiplier(candidate)

    base_match = (
        WEIGHTS["must_have_skill"] * skill_result["must_have_score"]
        + WEIGHTS["semantic"] * semantic_sim
        + WEIGHTS["title_tier"] * title_score
        + WEIGHTS["experience_fit"] * experience_score
        + WEIGHTS["nice_to_have_skill"] * skill_result["nice_to_have_score"]
        + WEIGHTS["company_type"] * company_score
        + WEIGHTS["location_fit"] * location_score
    )

    final_score = base_match * behavioral["multiplier"]

    return {
        "candidate_id": candidate["candidate_id"],
        "final_score": final_score,
        "base_match": base_match,
        "components": {
            "must_have_skill": skill_result["must_have_score"],
            "nice_to_have_skill": skill_result["nice_to_have_score"],
            "off_target_ratio": skill_result["off_target_ratio"],
            "semantic": semantic_sim,
            "title_tier": title_score,
            "experience_fit": experience_score,
            "company_type": company_score,
            "location_fit": location_score,
            "behavioral_multiplier": behavioral["multiplier"],
        },
        "matched_must_haves": skill_result["matched_must_haves"],
        "behavioral_factors": behavioral["factors"],
    }


def score_all(candidates: list[dict], semantic_sims: np.ndarray) -> list[dict]:
    return [score_candidate(c, semantic_sims[i]) for i, c in enumerate(candidates)]
