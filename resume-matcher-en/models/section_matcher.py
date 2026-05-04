"""Rule-based education and experience matching."""

import re
from typing import Dict, Tuple


# Degree levels ranked by seniority
DEGREE_LEVELS = {
    "phd": 4, "ph.d": 4, "doctorate": 4, "doctoral": 4,
    "master": 3, "ms": 3, "m.s": 3, "ma": 3, "m.a": 3, "msc": 3, "m.sc": 3, "mba": 3,
    "bachelor": 2, "bs": 2, "b.s": 2, "ba": 2, "b.a": 2, "bsc": 2, "b.sc": 2, "beng": 2,
    "associate": 1, "diploma": 1,
}

# Field keywords grouped by domain
FIELD_GROUPS = {
    "cs_core": [
        "computer science", "computer engineering", "software engineering",
        "computing", "informatics", "information technology",
    ],
    "ml_ai": [
        "machine learning", "artificial intelligence", "deep learning",
        "data science", "data analytics", "data engineering",
        "natural language processing", "nlp", "computer vision",
    ],
    "math_stats": [
        "mathematics", "statistics", "applied mathematics",
        "applied math", "computational math",
    ],
    "engineering": [
        "electrical engineering", "electronic engineering",
        "engineering", "systems engineering",
    ],
    "related": [
        "related field", "similar field", "relevant field",
        "equivalent", "stem",
    ],
}

# Which field groups are considered related to each other
FIELD_RELATIONS = {
    "cs_core": ["cs_core", "ml_ai", "engineering", "related"],
    "ml_ai": ["ml_ai", "cs_core", "math_stats", "related"],
    "math_stats": ["math_stats", "ml_ai", "cs_core", "related"],
    "engineering": ["engineering", "cs_core", "related"],
    "related": ["cs_core", "ml_ai", "math_stats", "engineering", "related"],
}


def compute_education_match(resume_text: str, jd_text: str) -> Dict:
    """
    Compute education match based on degree level and field relevance.

    Returns:
        Dict with score, degree_match, field_match, and details.
    """
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    # --- Extract degree levels ---
    resume_degree = _extract_highest_degree(resume_lower)
    jd_degree = _extract_required_degree(jd_lower)

    # --- Degree level match ---
    if jd_degree == 0:
        # JD doesn't mention degree requirement
        degree_score = 1.0
        degree_detail = "No degree requirement specified"
    elif resume_degree >= jd_degree:
        degree_score = 1.0
        degree_detail = "Meets or exceeds required degree level"
    elif resume_degree == jd_degree - 1:
        degree_score = 0.6
        degree_detail = "One level below required degree"
    else:
        degree_score = 0.3
        degree_detail = "Below required degree level"

    # --- Field relevance ---
    resume_fields = _extract_fields(resume_lower)
    jd_fields = _extract_fields(jd_lower)

    if not jd_fields:
        # JD doesn't specify field
        field_score = 1.0
        field_detail = "No specific field requirement"
    elif not resume_fields:
        field_score = 0.5
        field_detail = "Could not detect field of study in resume"
    else:
        field_score = _compute_field_overlap(resume_fields, jd_fields)
        if field_score >= 0.8:
            field_detail = "Strong field match"
        elif field_score >= 0.5:
            field_detail = "Related field"
        else:
            field_detail = "Field may not be directly related"

    # --- Combined score ---
    overall = 0.4 * degree_score + 0.6 * field_score

    return {
        "score": round(overall, 4),
        "degree_score": round(degree_score, 4),
        "field_score": round(field_score, 4),
        "resume_degree_level": resume_degree,
        "jd_degree_level": jd_degree,
        "resume_fields": resume_fields,
        "jd_fields": jd_fields,
        "degree_detail": degree_detail,
        "field_detail": field_detail,
    }


def compute_experience_match(resume_text: str, jd_text: str) -> Dict:
    """
    Compute experience match based on years of experience and role keyword overlap.

    Returns:
        Dict with score and details.
    """
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    # --- Years of experience ---
    resume_years = _extract_years_experience(resume_lower)
    jd_years = _extract_required_years(jd_lower)

    if jd_years == 0:
        years_score = 1.0
        years_detail = "No years requirement specified"
    elif resume_years >= jd_years:
        years_score = 1.0
        years_detail = f"Meets requirement ({resume_years}+ vs {jd_years}+ required)"
    elif resume_years >= jd_years * 0.7:
        years_score = 0.7
        years_detail = f"Close to requirement ({resume_years} vs {jd_years} required)"
    else:
        years_score = 0.4
        years_detail = f"Below requirement ({resume_years} vs {jd_years} required)"

    # --- Role/responsibility keyword overlap ---
    role_keywords = [
        "design", "develop", "build", "implement", "deploy", "architect",
        "lead", "manage", "mentor", "collaborate", "optimize", "scale",
        "pipeline", "production", "testing", "monitoring", "evaluate",
    ]
    resume_role_hits = sum(1 for kw in role_keywords if kw in resume_lower)
    jd_role_hits = sum(1 for kw in role_keywords if kw in jd_lower)

    if jd_role_hits > 0:
        role_overlap = min(resume_role_hits / max(jd_role_hits, 1), 1.0)
    else:
        role_overlap = 0.8

    overall = 0.5 * years_score + 0.5 * role_overlap

    return {
        "score": round(overall, 4),
        "years_score": round(years_score, 4),
        "role_overlap": round(role_overlap, 4),
        "resume_years": resume_years,
        "jd_years": jd_years,
        "years_detail": years_detail,
    }


# ── Internal helpers ──

def _extract_highest_degree(text: str) -> int:
    """Extract the highest degree level mentioned in text."""
    highest = 0
    for keyword, level in DEGREE_LEVELS.items():
        if re.search(r'\b' + re.escape(keyword) + r'\b', text):
            highest = max(highest, level)
    return highest


def _extract_required_degree(text: str) -> int:
    """Extract the minimum required degree from JD text."""
    # Look for patterns like "Master's degree", "PhD required", "BS/MS"
    highest = 0
    for keyword, level in DEGREE_LEVELS.items():
        if re.search(r'\b' + re.escape(keyword) + r'\b', text):
            highest = max(highest, level)
    return highest


def _extract_fields(text: str) -> list:
    """Extract which field groups are mentioned in text."""
    found = []
    for group_name, keywords in FIELD_GROUPS.items():
        for kw in keywords:
            if kw in text:
                if group_name not in found:
                    found.append(group_name)
                break
    return found


def _compute_field_overlap(resume_fields: list, jd_fields: list) -> float:
    """Compute field relevance score considering related fields."""
    if not jd_fields or not resume_fields:
        return 0.5

    max_score = 0.0
    for jf in jd_fields:
        related = FIELD_RELATIONS.get(jf, [jf])
        for rf in resume_fields:
            if rf == jf:
                max_score = max(max_score, 1.0)
            elif rf in related:
                max_score = max(max_score, 0.8)
            else:
                max_score = max(max_score, 0.3)

    return max_score


def _extract_years_experience(text: str) -> int:
    """Extract years of experience from resume text."""
    # Look for "X+ years" or "X years" patterns
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'(\d+)\+?\s*years?\s+in\s+',
    ]
    max_years = 0
    for pattern in patterns:
        matches = re.findall(pattern, text)
        for m in matches:
            max_years = max(max_years, int(m))

    # Also try to count from job date ranges
    year_pattern = r'(20\d{2})\s*[-–]\s*(20\d{2}|present)'
    matches = re.findall(year_pattern, text, re.IGNORECASE)
    total = 0
    for start, end in matches:
        end_year = 2026 if "present" in end.lower() else int(end)
        total += end_year - int(start)
    max_years = max(max_years, total)

    return max_years


def _extract_required_years(text: str) -> int:
    """Extract required years from JD text."""
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'(\d+)\+?\s*years',
    ]
    max_years = 0
    for pattern in patterns:
        matches = re.findall(pattern, text)
        for m in matches:
            max_years = max(max_years, int(m))
    return max_years
