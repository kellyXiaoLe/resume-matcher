"""TF-IDF based text matching (baseline model)."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Tuple


class TFIDFMatcher:
    """
    Baseline matching using TF-IDF vectorization + cosine similarity.
    Supports unigrams and bigrams, with configurable parameters.
    """

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_df: float = 1.0,
        sublinear_tf: bool = True,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            stop_words="english",
        )
        self._is_fitted = False

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between two texts using TF-IDF.

        Args:
            text_a: First text (e.g., resume)
            text_b: Second text (e.g., job description)

        Returns:
            Cosine similarity score in [0, 1]
        """
        tfidf_matrix = self.vectorizer.fit_transform([text_a, text_b])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(np.clip(sim, 0, 1))

    def compute_section_similarities(
        self, resume_sections: Dict[str, str], jd_text: str
    ) -> Dict[str, float]:
        """
        Compute similarity for each resume section against the JD.

        Returns:
            Dict mapping section name to similarity score.
        """
        results = {}
        for section_name, section_text in resume_sections.items():
            if section_text and len(section_text.strip()) > 100:
                score = self.compute_similarity(section_text, jd_text)
                results[section_name] = score
        return results

    def get_top_features(self, text_a: str, text_b: str, top_n: int = 20) -> Dict:
        """
        Get the most important TF-IDF features for both texts.

        Returns:
            Dict with feature names and their TF-IDF weights for each text.
        """
        tfidf_matrix = self.vectorizer.fit_transform([text_a, text_b])
        feature_names = self.vectorizer.get_feature_names_out()

        result = {"text_a": [], "text_b": [], "shared": []}

        vec_a = tfidf_matrix[0].toarray().flatten()
        vec_b = tfidf_matrix[1].toarray().flatten()

        # Top features for text A
        top_a_idx = vec_a.argsort()[-top_n:][::-1]
        for idx in top_a_idx:
            if vec_a[idx] > 0:
                result["text_a"].append(
                    {"feature": feature_names[idx], "weight": float(vec_a[idx])}
                )

        # Top features for text B
        top_b_idx = vec_b.argsort()[-top_n:][::-1]
        for idx in top_b_idx:
            if vec_b[idx] > 0:
                result["text_b"].append(
                    {"feature": feature_names[idx], "weight": float(vec_b[idx])}
                )

        # Shared important features
        combined = vec_a * vec_b  # Element-wise product highlights shared features
        top_shared_idx = combined.argsort()[-top_n:][::-1]
        for idx in top_shared_idx:
            if combined[idx] > 0:
                result["shared"].append(
                    {
                        "feature": feature_names[idx],
                        "weight_a": float(vec_a[idx]),
                        "weight_b": float(vec_b[idx]),
                        "combined": float(combined[idx]),
                    }
                )

        return result

    def batch_similarity(self, query: str, documents: List[str]) -> List[float]:
        """
        Compute similarity of a query against multiple documents.
        Useful for ranking multiple job descriptions.
        """
        all_texts = [query] + documents
        tfidf_matrix = self.vectorizer.fit_transform(all_texts)
        sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
        return [float(s) for s in sims]
