"""Ensemble scoring that combines multiple matching signals."""

import numpy as np
from typing import Dict, Optional

from config import WEIGHTS, SCORE_THRESHOLDS


def normalize_score(raw: float, floor: float = 0.15, ceiling: float = 0.75) -> float:
    """
    Map a raw cosine similarity score to a more intuitive 0-1 range.

    Raw SBERT cosine similarity between two different documents typically falls
    in the 0.15-0.75 range (not 0-1). Two identical texts score ~1.0, completely
    unrelated texts score ~0.1-0.2, and highly related texts score 0.5-0.75.

    This function rescales so that:
      - raw <= floor  ->  0.0
      - raw >= ceiling ->  1.0
      - values in between are linearly interpolated

    Same logic applies to TF-IDF cosine similarity which also clusters in a
    narrow band.
    """
    if raw <= floor:
        return 0.0
    if raw >= ceiling:
        return 1.0
    return (raw - floor) / (ceiling - floor)


class EnsembleScorer:
    """
    Combines TF-IDF, SBERT, skill matching, and FAISS chunk-level scores
    into a unified multi-dimensional assessment.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or WEIGHTS

    def compute_final_score(
        self,
        tfidf_score: float = 0.0,
        sbert_score: float = 0.0,
        skill_score: float = 0.0,
        faiss_chunk_score: float = 0.0,
        section_scores: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Compute the final ensemble score from multiple signals.
        """
        section_scores = section_scores or {}

        # --- Normalize raw similarity scores to intuitive 0-1 range ---
        # SBERT raw cosine sim: typical range 0.15 (unrelated) to 0.75 (very similar)
        norm_sbert = normalize_score(sbert_score, floor=0.15, ceiling=0.70)
        # TF-IDF raw cosine sim: typical range 0.05 to 0.50
        norm_tfidf = normalize_score(tfidf_score, floor=0.05, ceiling=0.45)
        # FAISS chunk scores are also raw cosine similarities
        norm_faiss = normalize_score(faiss_chunk_score, floor=0.15, ceiling=0.65)

        # --- Blend semantic score based on which models ran ---
        if tfidf_score > 0 and sbert_score > 0:
            overall_semantic = 0.35 * norm_tfidf + 0.65 * norm_sbert
        elif sbert_score > 0:
            overall_semantic = norm_sbert
        elif tfidf_score > 0:
            overall_semantic = norm_tfidf
        else:
            overall_semantic = 0.0

        # Skill score is already a ratio (0-1), no normalization needed
        skills_dim = skill_score

        # Education and experience come from rule-based matcher (already 0-1)
        experience_dim = section_scores.get("experience", overall_semantic)
        education_dim = section_scores.get("education", overall_semantic)

        # --- Weighted final score ---
        final_score = (
            self.weights["overall"] * overall_semantic
            + self.weights["skills"] * skills_dim
            + self.weights["experience"] * experience_dim
            + self.weights["education"] * education_dim
        )

        # FAISS chunk bonus/penalty
        if faiss_chunk_score > 0:
            chunk_bonus = (norm_faiss - 0.5) * 0.1
            final_score = np.clip(final_score + chunk_bonus, 0, 1)

        final_score = float(np.clip(final_score, 0, 1))

        grade = self._get_grade(final_score)

        dimensions = {
            "overall_semantic": {
                "score": round(overall_semantic, 4),
                "weight": self.weights["overall"],
                "label": "Semantic Match",
                "description": "Overall semantic similarity between resume and job description",
            },
            "skills": {
                "score": round(skills_dim, 4),
                "weight": self.weights["skills"],
                "label": "Skill Match",
                "description": "Technical skill keyword overlap",
            },
            "experience": {
                "score": round(experience_dim, 4),
                "weight": self.weights["experience"],
                "label": "Experience Fit",
                "description": "Relevance of work experience to the job requirements",
            },
            "education": {
                "score": round(education_dim, 4),
                "weight": self.weights["education"],
                "label": "Education Fit",
                "description": "Alignment of educational background with job requirements",
            },
        }

        dim_scores = {k: v["score"] for k, v in dimensions.items()}
        sorted_dims = sorted(dim_scores.items(), key=lambda x: x[1], reverse=True)

        strengths = [
            dimensions[k]["label"]
            for k, v in sorted_dims[:2]
            if v >= 0.4
        ]
        weaknesses = [
            dimensions[k]["label"]
            for k, v in sorted_dims[-2:]
            if v < 0.5
        ]

        return {
            "final_score": round(final_score, 4),
            "final_percentage": round(final_score * 100, 1),
            "grade": grade,
            "dimensions": dimensions,
            "sub_scores": {
                "tfidf": round(tfidf_score, 4),
                "tfidf_normalized": round(norm_tfidf, 4),
                "sbert": round(sbert_score, 4),
                "sbert_normalized": round(norm_sbert, 4),
                "skill_match": round(skill_score, 4),
                "faiss_chunk": round(faiss_chunk_score, 4),
                "faiss_normalized": round(norm_faiss, 4),
            },
            "strengths": strengths,
            "weaknesses": weaknesses,
            "recommendation": self._get_recommendation(final_score, dim_scores),
        }

    @staticmethod
    def _get_grade(score: float) -> Dict[str, str]:
        if score >= SCORE_THRESHOLDS["excellent"]:
            return {"letter": "A", "label": "Excellent Match", "color": "#10b981"}
        elif score >= SCORE_THRESHOLDS["good"]:
            return {"letter": "B", "label": "Good Match", "color": "#3b82f6"}
        elif score >= SCORE_THRESHOLDS["fair"]:
            return {"letter": "C", "label": "Fair Match", "color": "#f59e0b"}
        else:
            return {"letter": "D", "label": "Weak Match", "color": "#ef4444"}

    @staticmethod
    def _get_recommendation(final_score: float, dim_scores: Dict[str, float]) -> str:
        if final_score >= 0.8:
            return "🎯 Excellent fit! Your resume is highly aligned with this job. Strongly recommended to apply."
        elif final_score >= 0.6:
            weak_areas = [k for k, v in dim_scores.items() if v < 0.5]
            if weak_areas:
                return "👍 Good overall match. Consider strengthening a few areas in your resume to boost competitiveness."
            return "👍 Good match. Your resume largely meets the job requirements."
        elif final_score >= 0.4:
            return "⚠️ Moderate match. Consider tailoring your resume to better highlight relevant skills and experience."
        else:
            return "❌ Low match. This role may not align well with your current profile. Consider targeting more relevant positions or significantly revising your resume."
