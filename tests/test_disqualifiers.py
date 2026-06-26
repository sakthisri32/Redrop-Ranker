"""
test_disqualifiers.py

Unit tests for honeypot and disqualifier detection. Run with:
    python -m pytest tests/test_disqualifiers.py -v
or directly:
    python tests/test_disqualifiers.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from disqualifiers import (  # noqa: E402
    honeypot_flags, is_honeypot, is_consulting_only, disqualification_reasons,
)


def _base_candidate(**overrides):
    c = {
        "candidate_id": "CAND_0000000",
        "profile": {
            "anonymized_name": "Test Candidate",
            "headline": "AI Engineer",
            "summary": "Test summary",
            "location": "Bangalore, Karnataka",
            "country": "India",
            "years_of_experience": 6.0,
            "current_title": "AI Engineer",
            "current_company": "Razorpay",
            "current_company_size": "1001-5000",
            "current_industry": "Fintech",
        },
        "career_history": [
            {
                "company": "Razorpay", "title": "AI Engineer",
                "start_date": "2021-01-01", "end_date": None,
                "duration_months": 60, "is_current": True,
                "industry": "Fintech", "company_size": "1001-5000",
                "description": "Worked on stuff.",
            }
        ],
        "education": [],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 10, "duration_months": 60}
        ],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 80, "signup_date": "2024-01-01",
            "last_active_date": "2026-06-01", "open_to_work_flag": True,
            "profile_views_received_30d": 10, "applications_submitted_30d": 1,
            "recruiter_response_rate": 0.7, "avg_response_time_hours": 24,
            "skill_assessment_scores": {}, "connection_count": 100,
            "endorsements_received": 10, "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 30, "max": 40},
            "preferred_work_mode": "hybrid", "willing_to_relocate": True,
            "github_activity_score": 50, "search_appearance_30d": 100,
            "saved_by_recruiters_30d": 5, "interview_completion_rate": 0.8,
            "offer_acceptance_rate": 0.5, "verified_email": True,
            "verified_phone": True, "linkedin_connected": True,
        },
    }
    for key, value in overrides.items():
        c[key] = value
    return c


def test_clean_candidate_has_no_flags():
    c = _base_candidate()
    assert disqualification_reasons(c) == []
    assert not is_honeypot(c)


def test_expert_skill_near_zero_duration_flagged():
    c = _base_candidate()
    c["skills"] = [{"name": "MLflow", "proficiency": "expert", "endorsements": 2, "duration_months": 0}]
    assert "expert_skill_near_zero_duration" in honeypot_flags(c)
    assert is_honeypot(c)


def test_expert_skill_sufficient_duration_not_flagged():
    c = _base_candidate()
    c["skills"] = [{"name": "MLflow", "proficiency": "expert", "endorsements": 2, "duration_months": 24}]
    assert "expert_skill_near_zero_duration" not in honeypot_flags(c)


def test_years_of_experience_mismatch_flagged():
    c = _base_candidate()
    c["profile"]["years_of_experience"] = 15.0  # claims 15 yrs
    # but career_history sums to only 60 months = 5 yrs (from _base_candidate)
    assert "years_of_experience_mismatch" in honeypot_flags(c)


def test_years_of_experience_consistent_not_flagged():
    c = _base_candidate()
    c["profile"]["years_of_experience"] = 5.0  # matches the 60-month history
    assert "years_of_experience_mismatch" not in honeypot_flags(c)


def test_two_current_roles_flagged():
    c = _base_candidate()
    c["career_history"] = [
        {"company": "A", "title": "X", "start_date": "2020-01-01", "end_date": None,
         "duration_months": 60, "is_current": True, "industry": "Tech",
         "company_size": "1-10", "description": "d"},
        {"company": "B", "title": "Y", "start_date": "2021-01-01", "end_date": None,
         "duration_months": 60, "is_current": True, "industry": "Tech",
         "company_size": "1-10", "description": "d"},
    ]
    assert "career_history_contradiction" in honeypot_flags(c)


def test_current_role_with_end_date_flagged():
    c = _base_candidate()
    c["career_history"] = [
        {"company": "A", "title": "X", "start_date": "2020-01-01", "end_date": "2022-01-01",
         "duration_months": 24, "is_current": True, "industry": "Tech",
         "company_size": "1-10", "description": "d"},
    ]
    assert "career_history_contradiction" in honeypot_flags(c)


def test_overlapping_tenure_flagged():
    c = _base_candidate()
    c["career_history"] = [
        {"company": "A", "title": "X", "start_date": "2018-01-01", "end_date": "2021-01-01",
         "duration_months": 36, "is_current": False, "industry": "Tech",
         "company_size": "1-10", "description": "d"},
        {"company": "B", "title": "Y", "start_date": "2020-01-01", "end_date": "2023-01-01",
         "duration_months": 36, "is_current": False, "industry": "Tech",
         "company_size": "1-10", "description": "d"},
    ]
    assert "overlapping_tenure" in honeypot_flags(c)


def test_consulting_only_career_flagged():
    c = _base_candidate()
    c["career_history"] = [
        {"company": "TCS", "title": "Developer", "start_date": "2018-01-01", "end_date": "2021-01-01",
         "duration_months": 36, "is_current": False, "industry": "IT Services",
         "company_size": "10001+", "description": "d"},
        {"company": "Infosys", "title": "Developer", "start_date": "2021-01-01", "end_date": None,
         "duration_months": 36, "is_current": True, "industry": "IT Services",
         "company_size": "10001+", "description": "d"},
    ]
    assert is_consulting_only(c)
    assert "consulting_only_career" in disqualification_reasons(c)


def test_consulting_with_product_company_not_flagged():
    """JD explicit exception: currently at a consulting firm but with prior
    product-company experience is fine."""
    c = _base_candidate()
    c["career_history"] = [
        {"company": "Razorpay", "title": "Engineer", "start_date": "2018-01-01", "end_date": "2021-01-01",
         "duration_months": 36, "is_current": False, "industry": "Fintech",
         "company_size": "1001-5000", "description": "d"},
        {"company": "TCS", "title": "Developer", "start_date": "2021-01-01", "end_date": None,
         "duration_months": 36, "is_current": True, "industry": "IT Services",
         "company_size": "10001+", "description": "d"},
    ]
    assert not is_consulting_only(c)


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
