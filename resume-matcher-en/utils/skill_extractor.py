"""Skill extraction from text using keyword matching and NLP."""

import json
import os
import re
from typing import Dict, List, Set, Tuple
from collections import Counter


class SkillExtractor:
    """Extract and categorize skills from resume and job description text."""

    def __init__(self, skill_db_path: str = None):
        if skill_db_path is None:
            skill_db_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "data",
                "skill_keywords.json",
            )
        with open(skill_db_path, "r") as f:
            self.skill_db: Dict[str, List[str]] = json.load(f)

        # Build a flat lookup: skill_name -> category
        self._skill_to_category: Dict[str, str] = {}
        for category, skills in self.skill_db.items():
            for skill in skills:
                self._skill_to_category[skill.lower()] = category

        # Pre-compile patterns for multi-word skills (longest first)
        all_skills = sorted(self._skill_to_category.keys(), key=len, reverse=True)
        self._patterns = [
            (skill, re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE))
            for skill in all_skills
        ]

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """
        Extract skills from text, grouped by category.

        Returns:
            Dict mapping category name to list of found skills.
        """
        text_lower = text.lower()
        found: Dict[str, Set[str]] = {cat: set() for cat in self.skill_db}

        for skill, pattern in self._patterns:
            if pattern.search(text_lower):
                category = self._skill_to_category[skill]
                found[category].add(skill)

        # Convert sets to sorted lists, filter empty categories
        return {
            cat: sorted(skills)
            for cat, skills in found.items()
            if skills
        }

    def extract_flat_skills(self, text: str) -> List[str]:
        """Extract a flat list of all skills found in text."""
        categorized = self.extract_skills(text)
        flat = []
        for skills in categorized.values():
            flat.extend(skills)
        return sorted(set(flat))

    def compute_skill_match(
        self, resume_text: str, jd_text: str
    ) -> Dict:
        """
        Compute detailed skill matching between resume and JD.

        Returns:
            Dict with matched, missing, extra skills and scores.
        """
        resume_skills = set(self.extract_flat_skills(resume_text))
        jd_skills = set(self.extract_flat_skills(jd_text))

        matched = resume_skills & jd_skills
        missing = jd_skills - resume_skills  # In JD but not in resume
        extra = resume_skills - jd_skills  # In resume but not in JD

        # Category-level matching
        resume_by_cat = self.extract_skills(resume_text)
        jd_by_cat = self.extract_skills(jd_text)

        category_scores = {}
        for category in self.skill_db:
            r_skills = set(resume_by_cat.get(category, []))
            j_skills = set(jd_by_cat.get(category, []))
            if j_skills:
                overlap = len(r_skills & j_skills)
                category_scores[category] = {
                    "score": overlap / len(j_skills),
                    "matched": sorted(r_skills & j_skills),
                    "missing": sorted(j_skills - r_skills),
                    "jd_count": len(j_skills),
                    "resume_count": len(r_skills),
                }

        # Overall skill match score
        if jd_skills:
            overall_score = len(matched) / len(jd_skills)
        else:
            overall_score = 0.0

        return {
            "overall_score": overall_score,
            "matched_skills": sorted(matched),
            "missing_skills": sorted(missing),
            "extra_skills": sorted(extra),
            "resume_skill_count": len(resume_skills),
            "jd_skill_count": len(jd_skills),
            "category_scores": category_scores,
        }

    def get_skill_importance(self, jd_text: str) -> List[Tuple[str, int]]:
        """
        Estimate skill importance based on frequency/position in JD.
        Skills mentioned earlier or more frequently are considered more important.
        """
        text_lower = jd_text.lower()
        skill_positions: Dict[str, List[int]] = {}

        for skill, pattern in self._patterns:
            for match in pattern.finditer(text_lower):
                if skill not in skill_positions:
                    skill_positions[skill] = []
                skill_positions[skill].append(match.start())

        # Score: frequency * position_weight (earlier = higher)
        text_len = max(len(text_lower), 1)
        scored = []
        for skill, positions in skill_positions.items():
            freq = len(positions)
            avg_pos = sum(positions) / len(positions)
            position_weight = 1.0 - (avg_pos / text_len) * 0.5
            score = freq * position_weight
            scored.append((skill, round(score, 2)))

        return sorted(scored, key=lambda x: x[1], reverse=True)
