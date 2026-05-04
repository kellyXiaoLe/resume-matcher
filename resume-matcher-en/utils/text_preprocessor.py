"""Text preprocessing pipeline: tokenization, stop-word removal, lemmatization."""

import re
import string
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data is available
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


class TextPreprocessor:
    """Full-featured text preprocessing pipeline."""

    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        # Add domain-specific stop words
        self.stop_words.update([
            "experience", "responsible", "responsibilities", "including",
            "using", "used", "work", "worked", "working", "etc",
            "also", "well", "one", "two", "new", "get", "make",
            "year", "years", "month", "months",
        ])
        self.lemmatizer = WordNetLemmatizer()

    def preprocess(self, text: str, mode: str = "full") -> str:
        """
        Main preprocessing pipeline.

        Args:
            text: Raw input text
            mode: 'full' for complete pipeline, 'light' for minimal cleaning

        Returns:
            Preprocessed text string
        """
        if not text:
            return ""

        if mode == "light":
            return self._light_clean(text)

        # Full pipeline
        text = self._normalize(text)
        tokens = self._tokenize(text)
        tokens = self._remove_stopwords(tokens)
        tokens = self._lemmatize(tokens)
        tokens = self._remove_short_tokens(tokens)

        return " ".join(tokens)

    def get_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        text = self._normalize(text)
        return sent_tokenize(text)

    def get_tokens(self, text: str) -> List[str]:
        """Get cleaned tokens from text."""
        text = self._normalize(text)
        tokens = self._tokenize(text)
        tokens = self._remove_stopwords(tokens)
        tokens = self._lemmatize(tokens)
        return tokens

    def get_ngrams(self, text: str, n: int = 2) -> List[str]:
        """Extract n-grams from text."""
        tokens = self.get_tokens(text)
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = " ".join(tokens[i : i + n])
            ngrams.append(ngram)
        return ngrams

    # ---- Internal methods ----

    def _normalize(self, text: str) -> str:
        """Lowercase, remove URLs, emails, special chars."""
        text = text.lower()
        # Remove URLs
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # Remove emails
        text = re.sub(r"\S+@\S+\.\S+", " ", text)
        # Remove phone numbers
        text = re.sub(r"[\+]?[(]?[0-9]{1,4}[)]?[-\s./0-9]{7,15}", " ", text)
        # Keep alphanumeric, spaces, and hyphens (for compound words)
        text = re.sub(r"[^a-z0-9\s\-/+#.]", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        return word_tokenize(text)

    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove English stop words."""
        return [t for t in tokens if t not in self.stop_words]

    def _lemmatize(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens (verb + noun forms)."""
        lemmatized = []
        for token in tokens:
            # Try verb lemmatization first, then noun
            lemma_v = self.lemmatizer.lemmatize(token, pos="v")
            lemma_n = self.lemmatizer.lemmatize(token, pos="n")
            # Prefer the shorter form (usually more reduced)
            lemma = lemma_v if len(lemma_v) <= len(lemma_n) else lemma_n
            lemmatized.append(lemma)
        return lemmatized

    def _remove_short_tokens(self, tokens: List[str], min_length: int = 2) -> List[str]:
        """Remove tokens shorter than min_length (except known abbreviations)."""
        keep_short = {"ai", "ml", "dl", "db", "ui", "ux", "qa", "ci", "cd", "js", "go", "r", "c"}
        return [t for t in tokens if len(t) >= min_length or t in keep_short]

    def _light_clean(self, text: str) -> str:
        """Minimal cleaning: lowercase, remove extra whitespace."""
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text
