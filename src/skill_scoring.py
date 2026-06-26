"""
skill_scoring.py

Converts a candidate's raw `skills` list into a single, trust-weighted match
score against the JD's must-have / nice-to-have skill sets.

Why not just count keyword overlap
-----------------------------------
Empirical analysis of the dataset showed that skill *names* are drawn from a
133-term vocabulary distributed almost uniformly across the whole pool
(every skill occurs ~12K, ~5K, or ~1.3K times depending on its tier of
generality) -- meaning the presence of a skill NAME carries very little
information on its own. The signal lives in three other per-skill fields:

  - proficiency (beginner/intermediate/advanced/expert)
  - duration_months (how long they've actually used it)
  - endorsements (third-party social proof)

A candidate who lists "RAG, Pinecone, LangChain, Embeddings" all at
"beginner" with 2-8 months duration and 0 endorsements is the keyword-
stuffer trap the JD explicitly warns about. A candidate who lists the same
four skills at "advanced/expert" with 40+ months duration and double-digit
endorsements is the real thing. This module's trust multiplier is the
direct countermeasure.
"""

from __future__ import annotations

from jd_knowledge import MUST_HAVE_SKILLS, NICE_TO_HAVE_SKILLS, OFF_TARGET_SKILL_HINT

PROFICIENCY_WEIGHT = {
    "beginner": 0.25,
    "intermediate": 0.5,
    "advanced": 0.8,
    "expert": 1.0,
}

# Duration is trust evidence, not skill itself -- a skill claimed for 60+
# months is essentially fully trusted; below ~6 months it's barely trusted
# regardless of claimed proficiency, which is precisely what catches
# keyword stuffing (high proficiency label + near-zero duration).
DURATION_TRUST_FULL_MONTHS = 36.0
DURATION_TRUST_FLOOR = 0.15  # never fully zero out -- give some benefit of doubt


def _duration_trust(duration_months: float) -> float:
    if duration_months <= 0:
        return DURATION_TRUST_FLOOR
    trust = min(1.0, duration_months / DURATION_TRUST_FULL_MONTHS)
    return max(DURATION_TRUST_FLOOR, trust)


def _endorsement_trust(endorsements: int) -> float:
    """Soft log-ish boost for endorsements, capped so it can never dominate.
    0 endorsements -> 0.85 trust (not penalized hard, many genuine experts
    have low endorsement counts); 20+ endorsements -> full 1.0."""
    if endorsements <= 0:
        return 0.85
    return min(1.0, 0.85 + 0.15 * (endorsements / 20.0))


def skill_trust_score(skill: dict) -> float:
    """Composite trust-weighted value in [0, 1] for a single skill entry."""
    prof = PROFICIENCY_WEIGHT.get(skill.get("proficiency", "beginner"), 0.25)
    dur = _duration_trust(skill.get("duration_months", 0))
    end = _endorsement_trust(skill.get("endorsements", 0))
    # Multiplicative: a skill is only as trustworthy as its weakest evidence.
    # An "expert" with 0 months duration should score low even though the
    # proficiency label alone looks great -- this is exactly the honeypot/
    # keyword-stuffer pattern.
    return prof * dur * end


def compute_skill_match(candidate: dict) -> dict:
    """Returns a dict with:
        must_have_score   in [0,1] -- coverage-weighted trust on must-haves
        nice_to_have_score in [0,1]
        off_target_ratio  in [0,1] -- fraction of skill trust mass on
                                       off-target (CV/speech/etc) skills
        matched_must_haves: list[(name, weight, trust)] for reasoning text
        top_skill: the single highest-trust must-have skill, or None
    """
    skills = candidate.get("skills", [])
    if not skills:
        return {
            "must_have_score": 0.0, "nice_to_have_score": 0.0,
            "off_target_ratio": 0.0, "matched_must_haves": [], "top_skill": None,
        }

    must_have_mass = 0.0
    must_have_total_weight = sum(MUST_HAVE_SKILLS.values())
    nice_mass = 0.0
    nice_total_weight = sum(NICE_TO_HAVE_SKILLS.values())
    off_target_mass = 0.0
    total_mass = 0.0
    matched = []

    for s in skills:
        name = s.get("name", "")
        trust = skill_trust_score(s)
        total_mass += trust

        if name in MUST_HAVE_SKILLS:
            w = MUST_HAVE_SKILLS[name]
            contribution = w * trust
            must_have_mass += contribution
            matched.append((name, w, trust))
        elif name in NICE_TO_HAVE_SKILLS:
            w = NICE_TO_HAVE_SKILLS[name]
            nice_mass += w * trust
        elif name in OFF_TARGET_SKILL_HINT:
            off_target_mass += trust

    must_have_score = min(1.0, must_have_mass / (must_have_total_weight * 0.35))
    nice_to_have_score = min(1.0, nice_mass / (nice_total_weight * 0.35))
    off_target_ratio = off_target_mass / total_mass if total_mass > 0 else 0.0

    matched.sort(key=lambda x: x[1] * x[2], reverse=True)
    top_skill = matched[0] if matched else None

    return {
        "must_have_score": must_have_score,
        "nice_to_have_score": nice_to_have_score,
        "off_target_ratio": off_target_ratio,
        "matched_must_haves": matched,
        "top_skill": top_skill,
    }
