"""Sentence-BERT based semantic matching model."""

import numpy as np
from typing import Dict, List, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config import SBERT_MODEL_NAME


class SBERTMatcher:
    """
    Semantic matching using Sentence-BERT embeddings.
    Uses all-MiniLM-L6-v2 for fast, high-quality sentence embeddings.
    """

    def __init__(self, model_name: str = SBERT_MODEL_NAME):
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model to avoid slow startup."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """
        Encode texts into dense embedding vectors.

        Args:
            texts: List of text strings
            show_progress: Whether to show encoding progress bar

        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            batch_size=32,
        )
        return np.array(embeddings, dtype=np.float32)

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute semantic similarity between two texts.

        Returns:
            Cosine similarity score in [0, 1]
        """
        embeddings = self.encode([text_a, text_b])
        sim = cosine_similarity(embeddings[0:1], embeddings[1:2])[0][0]
        return float(np.clip(sim, 0, 1))

    def compute_sentence_level_similarity(
        self, text_a: str, text_b: str
    ) -> Dict:
        """
        Compute fine-grained sentence-level similarity matrix.
        Useful for understanding which parts of the resume match which parts of the JD.

        Returns:
            Dict with similarity matrix, best matches, and sentence lists.
        """
        # Split into sentences
        sents_a = self._split_sentences(text_a)
        sents_b = self._split_sentences(text_b)

        if not sents_a or not sents_b:
            return {
                "similarity_matrix": [],
                "best_matches_a_to_b": [],
                "best_matches_b_to_a": [],
                "sentences_a": sents_a,
                "sentences_b": sents_b,
            }

        # Encode all sentences
        emb_a = self.encode(sents_a)
        emb_b = self.encode(sents_b)

        # Compute full similarity matrix
        sim_matrix = cosine_similarity(emb_a, emb_b)

        # Best match for each sentence in A -> B
        best_a_to_b = []
        for i, sent in enumerate(sents_a):
            best_idx = int(np.argmax(sim_matrix[i]))
            best_a_to_b.append({
                "sentence": sent,
                "best_match": sents_b[best_idx],
                "score": float(sim_matrix[i][best_idx]),
            })

        # Best match for each sentence in B -> A
        best_b_to_a = []
        for j, sent in enumerate(sents_b):
            best_idx = int(np.argmax(sim_matrix[:, j]))
            best_b_to_a.append({
                "sentence": sent,
                "best_match": sents_a[best_idx],
                "score": float(sim_matrix[best_idx][j]),
            })

        return {
            "similarity_matrix": sim_matrix.tolist(),
            "best_matches_a_to_b": sorted(best_a_to_b, key=lambda x: x["score"], reverse=True),
            "best_matches_b_to_a": sorted(best_b_to_a, key=lambda x: x["score"], reverse=True),
            "sentences_a": sents_a,
            "sentences_b": sents_b,
            "avg_max_sim": float(np.mean(np.max(sim_matrix, axis=1))),
        }

    def compute_section_similarities(
        self, resume_sections: Dict[str, str], jd_text: str
    ) -> Dict[str, float]:
        """Compute similarity for each resume section against JD."""
        results = {}
        for section_name, section_text in resume_sections.items():
            if section_text and len(section_text.strip()) > 20:
                score = self.compute_similarity(section_text, jd_text)
                results[section_name] = score
        return results

    def batch_similarity(self, query: str, documents: List[str]) -> List[float]:
        """Compute similarity of query against multiple documents."""
        all_texts = [query] + documents
        embeddings = self.encode(all_texts)
        sims = cosine_similarity(embeddings[0:1], embeddings[1:])[0]
        return [float(s) for s in sims]

    def get_embedding_dim(self) -> int:
        """Get the dimension of the embedding vectors."""
        return self.model.get_sentence_embedding_dimension()

    @staticmethod
    def _split_sentences(text: str, min_length: int = 10) -> List[str]:
        """Split text into meaningful sentences."""
        import re
        # Split on period, newline, or semicolon
        raw = re.split(r"[.\n;]", text)
        sentences = []
        for s in raw:
            s = s.strip()
            if len(s) >= min_length:
                sentences.append(s)
        return sentences[:50]  # Cap to avoid excessive computation
