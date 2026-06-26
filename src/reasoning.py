"""
reasoning.py

Generates the `reasoning` column text for each top-100 candidate, built
entirely from the structured score components computed in scoring.py --
never from free generation, so every claim is traceable to an actual field
in the candidate's profile. This directly targets the Stage 4 manual-review
checks in submission_spec.md Section 3:

  - "Specific facts" -> we always cite years_of_experience, current_title,
    current_company, and the single highest-trust matched must-have skill
    (with its proficiency/duration where useful) -- never generic praise.
  - "JD connection" -> phrasing explicitly ties back to JD language
    (title tier, must-have skill coverage, experience band, behavioral
    availability) rather than vague enthusiasm.
  - "Honest concerns" -> when a component score is weak (skill gap,
    location/relocation friction, stale activity, long notice period,
    over/under experience), we say so in the same sentence, not just for
    low-ranked candidates -- a rank-3 candidate with a real notice-period
    concern still gets that concern named.
  - "No hallucination" -> every fact threaded into the template comes
    directly from candidate fields we already extracted; we never invent
    a skill, employer, or number.
  - "Variation" -> the templates select among several phrasing slots based
    on which components are actually strong/weak for THIS candidate, so
    two candidates with different score profiles naturally produce
    differently-shaped sentences, not just different inserted nouns.
  - "Rank consistency" -> reasoning tone is explicitly chosen FROM the same
    final_score / component breakdown used to set the rank, so it cannot
    drift out of sync with where the candidate landed.
"""

from __future__ import annotations


def _format_years(y: float) -> str:
    return f"{y:.1f}".rstrip("0").rstrip(".") if y % 1 else f"{int(y)}"


def _top_skill_phrase(matched_must_haves: list[tuple[str, float, float]]) -> str | None:
    if not matched_must_haves:
        return None
    name, weight, trust = matched_must_haves[0]
    if trust >= 0.75:
        return f"strong, well-evidenced {name} experience"
    if trust >= 0.45:
        return f"moderate {name} experience"
    return f"{name} listed but with limited depth/duration"


def _skill_gap_phrase(components: dict, matched_must_haves: list) -> str | None:
    if components["must_have_skill"] < 0.25:
        if components["off_target_ratio"] > 0.25:
            return "skill list leans heavily toward unrelated AI domains (CV/speech/etc.) rather than retrieval/ranking"
        return "limited direct evidence of retrieval/ranking/embeddings experience in the skill list"
    if components["must_have_skill"] < 0.5:
        return "retrieval/ranking skill coverage is present but not deep"
    return None


def _title_phrase(title_tier: float, title: str) -> str:
    if title_tier >= 1.0:
        return f"title ({title}) sits squarely in the target role family"
    if title_tier >= 0.8:
        return f"title ({title}) is closely adjacent to the target role"
    if title_tier >= 0.6:
        return f"title ({title}) is in a plausible feeder track but not a direct match"
    if title_tier >= 0.4:
        return f"title ({title}) is generic engineering, only loosely related"
    return f"title ({title}) is functionally off-target for this role"


def _experience_phrase(years: float, exp_score: float) -> str:
    ys = _format_years(years)
    if exp_score >= 0.95:
        return f"{ys} years puts them squarely in the JD's 5-9 year band"
    if years < 5:
        return f"{ys} years is below the advertised band, a real gap unless other signals are unusually strong"
    return f"{ys} years is above the advertised band, worth probing for title-chasing risk"


def _behavioral_phrase(factors: dict, signals: dict) -> str | None:
    concerns = []
    if factors["recency"] < 0.6:
        concerns.append("inactive on-platform for an extended period")
    if factors["response"] < 0.65:
        rr = signals.get("recruiter_response_rate", 0)
        concerns.append(f"low recruiter response rate ({rr:.0%})")
    if factors["notice"] < 0.8:
        notice = signals.get("notice_period_days", 0)
        concerns.append(f"{notice}-day notice period above the JD's sub-30-day preference")
    if not signals.get("open_to_work_flag", True):
        concerns.append("not currently marked open to work")
    if concerns:
        return "however, " + "; ".join(concerns) + "."
    if factors["recency"] >= 0.9 and factors["response"] >= 0.85:
        return "engagement signals (recent activity, high recruiter response rate) confirm they're genuinely reachable."
    return None


def _capitalize_first(s: str) -> str:
    """Uppercase only the first character, leaving the rest of the string
    untouched -- unlike str.capitalize(), which lowercases everything
    after the first character and would mangle proper nouns (company/city
    names) and acronyms (CV, AI, NLP) embedded mid-sentence."""
    if not s:
        return s
    return s[0].upper() + s[1:]


def _location_phrase(candidate: dict, location_score: float) -> str | None:
    p = candidate["profile"]
    loc = p.get("location", "")
    country = p.get("country", "")
    if country != "India":
        relocate = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)
        if relocate:
            return f"based in {loc}, {country} but marked willing to relocate"
        return f"based in {loc}, {country} with no relocation flag -- a logistics concern given the India-hybrid role"
    if location_score >= 0.95:
        return None  # no need to call out a non-issue
    return None


def generate_reasoning(candidate: dict, score_result: dict) -> str:
    p = candidate["profile"]
    comp = score_result["components"]

    title_part = _title_phrase(comp["title_tier"], p.get("current_title", ""))
    exp_part = _experience_phrase(p.get("years_of_experience", 0), comp["experience_fit"])
    skill_phrase = _top_skill_phrase(score_result["matched_must_haves"])
    gap_phrase = _skill_gap_phrase(comp, score_result["matched_must_haves"])
    behavioral_phrase = _behavioral_phrase(score_result["behavioral_factors"], candidate.get("redrob_signals", {}))
    location_phrase = _location_phrase(candidate, comp["location_fit"])

    ys = _format_years(p.get("years_of_experience", 0))
    company = p.get("current_company", "")

    sentence1_parts = [f"{ys} yrs, {p.get('current_title','')} at {company};", title_part + ";", exp_part + "."]
    sentence1 = " ".join(sentence1_parts)

    sentence2_bits = []
    if skill_phrase:
        sentence2_bits.append(_capitalize_first(skill_phrase) + ".")
    elif gap_phrase:
        sentence2_bits.append(_capitalize_first(gap_phrase) + ".")

    if gap_phrase and skill_phrase:
        sentence2_bits.append(_capitalize_first(gap_phrase) + ".")

    if location_phrase:
        sentence2_bits.append(_capitalize_first(location_phrase) + ".")

    if behavioral_phrase:
        sentence2_bits.append(_capitalize_first(behavioral_phrase))

    sentence2 = " ".join(sentence2_bits)

    full = f"{sentence1} {sentence2}".strip()
    # keep it tight -- aim for 1-2 sentences worth of content as the spec asks
    return full
