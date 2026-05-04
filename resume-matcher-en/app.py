"""
Smart Resume–Job Matching System
Main Streamlit application entry point.
"""

import streamlit as st
import time
import numpy as np
from typing import Dict, Optional

# -- Page config (must be first Streamlit call) --
st.set_page_config(
    page_title="Smart Resume Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Custom CSS --
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    .stApp {
        font-family: 'DM Sans', sans-serif;
    }

    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        font-size: 1.05rem;
        opacity: 0.65;
    }

    [data-testid="stMetric"] {
        background: rgba(99,102,241,0.08);
        border: 1px solid rgba(99,102,241,0.18);
        border-radius: 12px;
        padding: 12px 16px;
    }

    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6366f1, #a78bfa);
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 16px; }
    .streamlit-expanderHeader { font-weight: 600; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    code {
        background: rgba(99,102,241,0.15) !important;
        color: #a78bfa !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82em !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -- Imports (after page config) --
from utils.pdf_parser import PDFParser
from utils.text_preprocessor import TextPreprocessor
from utils.skill_extractor import SkillExtractor
from models.tfidf_matcher import TFIDFMatcher
from models.sbert_matcher import SBERTMatcher
from models.faiss_index import FAISSIndex, ChunkedFAISSMatcher
from models.ensemble_scorer import EnsembleScorer
from models.section_matcher import compute_education_match, compute_experience_match
from components.sidebar import render_sidebar
from components.upload_section import render_upload_section
from components.results_display import render_results
from components.visualizations import render_visualizations


# ======================================================================
# Cached model initialization
# ======================================================================

@st.cache_resource(show_spinner=False)
def load_sbert_model():
    """Load Sentence-BERT model (cached across reruns)."""
    return SBERTMatcher()


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    return TextPreprocessor()


@st.cache_resource(show_spinner=False)
def load_skill_extractor():
    return SkillExtractor()


# ======================================================================
# Core matching pipeline
# ======================================================================

def run_matching_pipeline(
    resume_text: str,
    jd_text: str,
    settings: Dict,
) -> Dict:
    """Execute the full matching pipeline."""
    results = {}
    model_choice = settings["model_choice"]

    preprocessor = load_preprocessor()
    skill_extractor = load_skill_extractor()

    progress = st.progress(0, text="🔄 Initializing...")

    # Step 1: Preprocessing
    progress.progress(5, text="📝 Preprocessing text...")
    resume_clean = preprocessor.preprocess(resume_text, mode="full")
    jd_clean = preprocessor.preprocess(jd_text, mode="full")
    resume_light = preprocessor.preprocess(resume_text, mode="light")
    jd_light = preprocessor.preprocess(jd_text, mode="light")

    # Step 2: Section extraction
    progress.progress(10, text="📂 Extracting resume sections...")
    pdf_parser = PDFParser()
    resume_sections = pdf_parser.extract_sections(resume_text)

    # Also extract relevant JD sections for targeted matching
    jd_sections = _extract_jd_sections(jd_text)

    # Step 3: Skill matching
    progress.progress(20, text="🎯 Analyzing skill match...")
    skill_match = skill_extractor.compute_skill_match(resume_text, jd_text)
    results["skill_match"] = skill_match

    # Step 4: TF-IDF
    tfidf_score = 0.0
    tfidf_features = {}
    tfidf_section_scores = {}

    if model_choice in ("tfidf", "hybrid"):
        progress.progress(30, text="📊 Computing TF-IDF similarity...")
        tfidf = TFIDFMatcher()
        tfidf_score = tfidf.compute_similarity(resume_clean, jd_clean)
        tfidf_features = tfidf.get_top_features(resume_clean, jd_clean, top_n=25)
        tfidf_section_scores = tfidf.compute_section_similarities(
            {k: preprocessor.preprocess(v) for k, v in resume_sections.items() if k != "full_text"},
            jd_clean,
        )

    results["tfidf_features"] = tfidf_features

    # Step 5: SBERT
    sbert_score = 0.0
    sbert_section_scores = {}

    if model_choice in ("sbert", "hybrid"):
        progress.progress(45, text="🧠 Loading Sentence-BERT model...")
        sbert = load_sbert_model()

        progress.progress(55, text="🧠 Computing semantic similarity...")
        sbert_score = sbert.compute_similarity(resume_light, jd_light)

    # Step 5b: Rule-based education and experience matching
    progress.progress(60, text="🎓 Evaluating education & experience fit...")
    edu_result = compute_education_match(resume_text, jd_text)
    exp_result = compute_experience_match(resume_text, jd_text)
    results["education_match"] = edu_result
    results["experience_match"] = exp_result

    # Step 6: FAISS chunk-level matching
    faiss_chunk_score = 0.0
    faiss_results = {}

    if settings.get("chunk_analysis") and model_choice in ("sbert", "hybrid"):
        progress.progress(65, text="🔍 Running FAISS vector search...")
        sbert = load_sbert_model()
        chunked_matcher = ChunkedFAISSMatcher(sbert)

        chunk_size = settings.get("chunk_size", 80)
        top_k = settings.get("top_k", 3)

        chunked_matcher.build_jd_index(jd_light, chunk_size=chunk_size)
        faiss_results = chunked_matcher.match_resume_chunks(
            resume_light, top_k=top_k, chunk_size=chunk_size
        )
        faiss_chunk_score = faiss_results.get("overall_score", 0.0)

    results["faiss_results"] = faiss_results

    # Step 7: Sentence-level analysis
    sentence_analysis = {}
    if settings.get("sentence_analysis") and model_choice in ("sbert", "hybrid"):
        progress.progress(78, text="📝 Sentence-level matching...")
        sbert = load_sbert_model()
        sentence_analysis = sbert.compute_sentence_level_similarity(
            resume_light, jd_light
        )

    results["sentence_analysis"] = sentence_analysis

    # Step 8: Ensemble scoring
    progress.progress(90, text="🏆 Computing final score...")

    merged_sections = {
        "education": edu_result["score"],
        "experience": exp_result["score"],
    }

    scorer = EnsembleScorer()
    ensemble = scorer.compute_final_score(
        tfidf_score=tfidf_score,
        sbert_score=sbert_score,
        skill_score=skill_match["overall_score"],
        faiss_chunk_score=faiss_chunk_score,
        section_scores=merged_sections,
    )
    results["ensemble"] = ensemble

    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.5)
    progress.empty()

    return results


def _extract_jd_sections(jd_text: str) -> Dict[str, str]:
    """
    Extract sections from a job description.
    Returns dict with keys like 'responsibilities', 'requirements', 'nice_to_have'.
    """
    import re
    sections = {"full": jd_text}
    lines = jd_text.split("\n")
    current = "intro"
    content: Dict[str, list] = {
        "intro": [], "responsibilities": [], "requirements": [], "nice_to_have": [],
    }

    resp_kw = ["responsibilities", "duties", "what you'll do", "role", "about the role"]
    req_kw = ["requirements", "qualifications", "what we're looking for", "must have",
              "required", "education", "degree", "experience required"]
    nice_kw = ["nice to have", "preferred", "bonus", "plus", "ideal"]

    for line in lines:
        ll = line.strip().lower()
        if len(ll) < 80:
            # Check longest patterns first
            if any(k in ll for k in nice_kw):
                current = "nice_to_have"
                continue
            elif any(k in ll for k in req_kw):
                current = "requirements"
                continue
            elif any(k in ll for k in resp_kw):
                current = "responsibilities"
                continue
        if line.strip():
            content[current].append(line.strip())

    for k, v in content.items():
        if v:
            sections[k] = "\n".join(v)

    return sections


# ======================================================================
# Main app layout
# ======================================================================

def main():
    st.markdown(
        """
        <div class="main-header">
            <h1>🎯 Smart Resume Matcher</h1>
            <p>Intelligent Resume–Job Matching powered by NLP &amp; Semantic Similarity</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = render_sidebar()
    jd_text, uploaded_file = render_upload_section()

    st.markdown("---")

    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        run_button = st.button(
            "🚀 Start Match Analysis",
            use_container_width=True,
            type="primary",
        )

    if run_button:
        if not jd_text or len(jd_text.strip()) < 30:
            st.error("❌ Please enter a valid job description (at least 30 characters).")
            return

        if uploaded_file is None:
            st.error("❌ Please upload a PDF resume file.")
            return

        with st.spinner("📄 Parsing resume PDF..."):
            try:
                resume_text = PDFParser.extract_text(uploaded_file)
            except Exception as e:
                st.error(f"❌ PDF parsing failed: {e}")
                return

        if len(resume_text.strip()) < 50:
            st.error("❌ Extracted text is too short. Please make sure the PDF contains readable text.")
            return

        with st.expander("👁️ Preview Extracted Resume Text"):
            st.text(resume_text[:2000] + ("..." if len(resume_text) > 2000 else ""))
            meta = PDFParser.get_resume_metadata(resume_text)
            st.caption(
                f"Words: {meta['word_count']} | "
                f"Lines: {meta['line_count']} | "
                f"Email: {'✅' if meta['has_email'] else '❌'} | "
                f"Phone: {'✅' if meta['has_phone'] else '❌'}"
            )

        st.markdown("---")

        try:
            results = run_matching_pipeline(resume_text, jd_text, settings)
        except Exception as e:
            st.error(f"❌ Error during analysis: {e}")
            import traceback
            with st.expander("View error details"):
                st.code(traceback.format_exc())
            return

        render_results(results)
        st.markdown("---")
        render_visualizations(results)

        st.markdown("---")
        st.markdown("### 📋 Resume Metadata")
        meta = PDFParser.get_resume_metadata(resume_text)
        sections = PDFParser.extract_sections(resume_text)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Words", meta["word_count"])
            st.metric("Total Lines", meta["line_count"])
        with col2:
            detected_sections = [k for k in sections if k not in ("full_text", "other") and sections[k]]
            st.metric("Detected Sections", len(detected_sections))
            if detected_sections:
                st.caption("Sections: " + ", ".join(detected_sections))

    else:
        st.markdown(
            """
            <div style="
                text-align: center;
                padding: 60px 20px;
                opacity: 0.5;
            ">
                <div style="font-size: 4em; margin-bottom: 16px;">📄 ↔️ 💼</div>
                <p style="font-size: 1.2em;">
                    Enter a job description and upload your resume, then click "Start Match Analysis" to get a detailed report.
                </p>
                <p style="font-size: 0.9em; margin-top: 12px;">
                    TF-IDF Baseline | Sentence-BERT Semantic Matching | FAISS Vector Search | Multi-Dimension Ensemble Scoring
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
