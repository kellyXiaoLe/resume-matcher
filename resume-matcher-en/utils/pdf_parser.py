"""PDF parsing utility for extracting text from resume PDFs."""

import io
import re
from typing import Dict, List, Optional

import pdfplumber
from PyPDF2 import PdfReader

from config import RESUME_SECTIONS


class PDFParser:
    """Extract and structure text content from PDF resumes."""

    @staticmethod
    def extract_text_pdfplumber(pdf_file) -> str:
        """Primary extraction method using pdfplumber (better for complex layouts)."""
        text_parts = []
        try:
            with pdfplumber.open(pdf_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)

                    # Also extract table data
                    tables = page.extract_tables()
                    for table in tables:
                        for row in table:
                            if row:
                                row_text = " | ".join(
                                    [cell.strip() if cell else "" for cell in row]
                                )
                                text_parts.append(row_text)
        except Exception:
            pass
        return "\n".join(text_parts)

    @staticmethod
    def extract_text_pypdf2(pdf_file) -> str:
        """Fallback extraction method using PyPDF2."""
        text_parts = []
        try:
            reader = PdfReader(pdf_file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        except Exception:
            pass
        return "\n".join(text_parts)

    @classmethod
    def extract_text(cls, pdf_file) -> str:
        """
        Extract text from PDF using multiple methods for robustness.
        Tries pdfplumber first, falls back to PyPDF2.
        """
        # Reset file position
        if hasattr(pdf_file, "seek"):
            pdf_file.seek(0)

        text = cls.extract_text_pdfplumber(pdf_file)

        if not text or len(text.strip()) < 50:
            if hasattr(pdf_file, "seek"):
                pdf_file.seek(0)
            text = cls.extract_text_pypdf2(pdf_file)

        if not text:
            raise ValueError("Failed to extract text from PDF. Please ensure the PDF contains readable text content.")

        return cls._clean_text(text)

    @staticmethod
    def _clean_text(text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        # Remove special characters that are artifacts of extraction
        text = re.sub(r"[^\x00-\x7F\u4e00-\u9fff]+", " ", text)
        return text.strip()

    @classmethod
    def extract_sections(cls, text: str) -> Dict[str, str]:
        """
        Attempt to segment resume text into sections.
        Returns a dict mapping section names to their content.
        """
        sections = {"full_text": text}
        lines = text.split("\n")
        current_section = "other"
        section_content: Dict[str, List[str]] = {}
        for sec_name in RESUME_SECTIONS:
            section_content[sec_name] = []
        section_content["other"] = []

        # Sort keywords longest-first so "professional experience" matches
        # before "experience" alone (prevents "professional summary" -> experience)
        sorted_sections = []
        for section_name, keywords in RESUME_SECTIONS.items():
            for kw in sorted(keywords, key=len, reverse=True):
                sorted_sections.append((kw, section_name))
        sorted_sections.sort(key=lambda x: len(x[0]), reverse=True)

        for line in lines:
            line_lower = line.strip().lower()
            detected = False

            # Only try to detect headers on short lines (likely section titles)
            if 0 < len(line.strip()) < 80:
                for kw, section_name in sorted_sections:
                    if kw in line_lower:
                        current_section = section_name
                        detected = True
                        break

            if not detected and line.strip():
                section_content[current_section].append(line.strip())

        for section_name, content_lines in section_content.items():
            if content_lines:
                sections[section_name] = "\n".join(content_lines)

        return sections

    @classmethod
    def get_resume_metadata(cls, text: str) -> Dict:
        """Extract basic metadata from resume text."""
        metadata = {
            "char_count": len(text),
            "word_count": len(text.split()),
            "line_count": len(text.split("\n")),
            "has_email": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)),
            "has_phone": bool(
                re.search(r"[\+]?[(]?[0-9]{1,4}[)]?[-\s./0-9]{7,15}", text)
            ),
            "has_url": bool(
                re.search(r"https?://[^\s]+|www\.[^\s]+|linkedin\.com/\S+|github\.com/\S+", text)
            ),
        }

        # Try to extract email
        email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
        if email_match:
            metadata["email"] = email_match.group()

        return metadata
