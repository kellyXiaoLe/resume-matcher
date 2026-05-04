"""FAISS-based vector index for efficient similarity search."""

import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class FAISSIndex:
    """
    FAISS vector index for fast approximate nearest-neighbor search.
    Supports both flat (exact) and IVF (approximate) index types.
    """

    def __init__(self, dimension: int, index_type: str = "flat"):
        """
        Initialize FAISS index.

        Args:
            dimension: Embedding vector dimension
            index_type: 'flat' for exact search, 'ivf' for approximate
        """
        if not FAISS_AVAILABLE:
            raise ImportError("faiss-cpu is required. Install with: pip install faiss-cpu")

        self.dimension = dimension
        self.index_type = index_type
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []  # Store metadata for each vector
        self._is_trained = False

    def build_index(
        self,
        vectors: np.ndarray,
        metadata: Optional[List[Dict]] = None,
        nlist: int = 5,
    ):
        """
        Build the FAISS index from a set of vectors.

        Args:
            vectors: numpy array of shape (n, dimension)
            metadata: Optional list of dicts with metadata for each vector
            nlist: Number of clusters for IVF index
        """
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n_vectors = vectors.shape[0]

        if self.index_type == "ivf" and n_vectors >= nlist:
            # IVF index with L2 quantizer
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, min(nlist, n_vectors), faiss.METRIC_INNER_PRODUCT
            )
            # Normalize for cosine similarity
            faiss.normalize_L2(vectors)
            self.index.train(vectors)
            self.index.add(vectors)
            self.index.nprobe = min(3, nlist)
        else:
            # Flat index (exact search)
            self.index = faiss.IndexFlatIP(self.dimension)
            faiss.normalize_L2(vectors)
            self.index.add(vectors)

        self.metadata = metadata or [{"id": i} for i in range(n_vectors)]
        self._is_trained = True

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> List[Tuple[int, float, Dict]]:
        """
        Search for the nearest neighbors of a query vector.

        Args:
            query_vector: Query embedding of shape (1, dimension) or (dimension,)
            top_k: Number of results to return

        Returns:
            List of (index, score, metadata) tuples sorted by score descending.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index first.")

        query_vector = np.ascontiguousarray(
            query_vector.reshape(1, -1), dtype=np.float32
        )
        faiss.normalize_L2(query_vector)

        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for missing results
                meta = self.metadata[idx] if idx < len(self.metadata) else {}
                results.append((int(idx), float(score), meta))

        return results

    def search_with_threshold(
        self, query_vector: np.ndarray, threshold: float = 0.3, top_k: int = 20
    ) -> List[Tuple[int, float, Dict]]:
        """Search and filter results by minimum similarity threshold."""
        results = self.search(query_vector, top_k)
        return [(idx, score, meta) for idx, score, meta in results if score >= threshold]

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        return self.index.ntotal if self.index else 0


class ChunkedFAISSMatcher:
    """
    Advanced matcher that chunks documents and builds a FAISS index
    for fine-grained matching between resume chunks and JD chunks.
    """

    def __init__(self, sbert_matcher):
        """
        Args:
            sbert_matcher: An initialized SBERTMatcher instance
        """
        self.sbert = sbert_matcher
        self.index: Optional[FAISSIndex] = None

    def chunk_text(self, text: str, chunk_size: int = 100, overlap: int = 20) -> List[str]:
        """
        Split text into overlapping chunks of approximately chunk_size words.
        """
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])
            if len(chunk.strip()) > 20:
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks if chunks else [text]

    def build_jd_index(self, jd_text: str, chunk_size: int = 80) -> int:
        """
        Build a FAISS index from JD chunks.

        Returns:
            Number of chunks indexed
        """
        chunks = self.chunk_text(jd_text, chunk_size=chunk_size, overlap=15)
        embeddings = self.sbert.encode(chunks)

        dim = embeddings.shape[1]
        self.index = FAISSIndex(dimension=dim, index_type="flat")

        metadata = [{"chunk_id": i, "text": c} for i, c in enumerate(chunks)]
        self.index.build_index(embeddings, metadata=metadata)

        return len(chunks)

    def match_resume_chunks(
        self, resume_text: str, top_k: int = 3, chunk_size: int = 80
    ) -> Dict:
        """
        Match resume chunks against the JD index.

        Returns:
            Detailed matching results with chunk-level scores.
        """
        if self.index is None:
            raise RuntimeError("JD index not built. Call build_jd_index first.")

        resume_chunks = self.chunk_text(resume_text, chunk_size=chunk_size, overlap=15)
        resume_embeddings = self.sbert.encode(resume_chunks)

        chunk_matches = []
        all_scores = []

        for i, (chunk, emb) in enumerate(zip(resume_chunks, resume_embeddings)):
            results = self.index.search(emb, top_k=top_k)
            best_score = results[0][1] if results else 0.0
            all_scores.append(best_score)

            chunk_matches.append({
                "resume_chunk": chunk[:200],
                "chunk_index": i,
                "best_score": best_score,
                "top_matches": [
                    {
                        "jd_chunk": meta.get("text", "")[:200],
                        "score": score,
                    }
                    for _, score, meta in results
                ],
            })

        # Aggregate scores
        scores_array = np.array(all_scores)
        return {
            "overall_score": float(np.mean(scores_array)),
            "max_score": float(np.max(scores_array)) if len(scores_array) > 0 else 0,
            "min_score": float(np.min(scores_array)) if len(scores_array) > 0 else 0,
            "score_std": float(np.std(scores_array)) if len(scores_array) > 0 else 0,
            "num_resume_chunks": len(resume_chunks),
            "num_jd_chunks": self.index.size,
            "chunk_matches": sorted(
                chunk_matches, key=lambda x: x["best_score"], reverse=True
            ),
            "score_distribution": scores_array.tolist(),
        }
