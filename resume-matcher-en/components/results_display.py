"""Results display component for showing match analysis."""

import streamlit as st
from typing import Dict, List


def render_results(results: Dict):
    """Render the full match analysis results."""

    final = results["ensemble"]
    skill_data = results["skill_match"]

    _render_score_header(final)
    st.markdown("---")
    _render_dimensions(final)
    st.markdown("---")
    _render_skill_analysis(skill_data)
    st.markdown("---")
    _render_sub_scores(final)

    if "faiss_results" in results and results["faiss_results"]:
        st.markdown("---")
        _render_faiss_results(results["faiss_results"])

    if "sentence_analysis" in results and results["sentence_analysis"]:
        st.markdown("---")
        _render_sentence_analysis(results["sentence_analysis"])

    st.markdown("---")
    st.markdown("### 💡 Recommendation")
    st.info(final["recommendation"])


def _render_score_header(final: Dict):
    """Render the main score display."""
    grade = final["grade"]
    score_pct = final["final_percentage"]

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        st.markdown(
            f"""
            <div style="
                text-align: center;
                padding: 20px;
                border-radius: 16px;
                background: linear-gradient(135deg, {grade['color']}22, {grade['color']}11);
                border: 2px solid {grade['color']}44;
            ">
                <div style="font-size: 3.5em; font-weight: bold; color: {grade['color']};">
                    {grade['letter']}
                </div>
                <div style="font-size: 1.1em; color: {grade['color']}; margin-top: 4px;">
                    {grade['label']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div style="text-align: center; padding: 20px;">
                <div style="font-size: 4em; font-weight: bold;">
                    {score_pct}%
                </div>
                <div style="font-size: 1.2em; opacity: 0.7;">
                    Overall Match Score
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        strengths = final.get("strengths", [])
        weaknesses = final.get("weaknesses", [])
        st.markdown("**💪 Strengths**")
        for s in strengths[:3]:
            st.markdown(f"&nbsp;&nbsp;✅ {s}")
        if weaknesses:
            st.markdown("**📈 To Improve**")
            for w in weaknesses[:3]:
                st.markdown(f"&nbsp;&nbsp;⚠️ {w}")


def _render_dimensions(final: Dict):
    """Render the dimension breakdown."""
    st.markdown("### 📊 Multi-Dimension Scores")

    dims = final["dimensions"]
    cols = st.columns(len(dims))

    for col, (key, dim) in zip(cols, dims.items()):
        with col:
            score_pct = round(dim["score"] * 100, 1)
            color = _score_color(dim["score"])
            st.markdown(
                f"""
                <div style="
                    text-align: center;
                    padding: 16px 8px;
                    border-radius: 12px;
                    background: {color}11;
                    border: 1px solid {color}33;
                ">
                    <div style="font-size: 2em; font-weight: bold; color: {color};">
                        {score_pct}%
                    </div>
                    <div style="font-size: 0.9em; font-weight: 600; margin-top: 4px;">
                        {dim['label']}
                    </div>
                    <div style="font-size: 0.75em; opacity: 0.6; margin-top: 4px;">
                        Weight: {int(dim['weight']*100)}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_skill_analysis(skill_data: Dict):
    """Render detailed skill matching results."""
    st.markdown("### 🎯 Skill Match Analysis")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("JD Required Skills", skill_data["jd_skill_count"])
    with col2:
        st.metric("Resume Matched Skills", len(skill_data["matched_skills"]))
    with col3:
        st.metric("Skill Match Rate", f"{skill_data['overall_score']*100:.1f}%")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**✅ Matched Skills**")
        if skill_data["matched_skills"]:
            tags = " ".join([f'`{s}`' for s in skill_data["matched_skills"]])
            st.markdown(tags)
        else:
            st.caption("No matched skills found")

    with col_right:
        st.markdown("**❌ Missing Skills (required by JD but not in resume)**")
        if skill_data["missing_skills"]:
            tags = " ".join([f'`{s}`' for s in skill_data["missing_skills"]])
            st.markdown(tags)
        else:
            st.caption("No missing skills 🎉")

    if skill_data.get("category_scores"):
        with st.expander("📂 Skill Match by Category"):
            for cat, info in skill_data["category_scores"].items():
                cat_label = cat.replace("_", " ").title()
                score_pct = round(info["score"] * 100, 1)
                st.markdown(f"**{cat_label}** — {score_pct}% match")
                if info["matched"]:
                    st.markdown(f"&nbsp;&nbsp;✅ Matched: {', '.join(info['matched'])}")
                if info["missing"]:
                    st.markdown(f"&nbsp;&nbsp;❌ Missing: {', '.join(info['missing'])}")
                st.markdown("")


def _render_sub_scores(final: Dict):
    """Render individual model scores for comparison."""
    st.markdown("### 🔬 Model Comparison")
    sub = final["sub_scores"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("TF-IDF Similarity", f"{sub['tfidf']*100:.1f}%")
    with col2:
        st.metric("SBERT Semantic Sim.", f"{sub['sbert']*100:.1f}%")
    with col3:
        st.metric("Skill Keyword Match", f"{sub['skill_match']*100:.1f}%")
    with col4:
        st.metric("FAISS Chunk Match", f"{sub['faiss_chunk']*100:.1f}%")


def _render_faiss_results(faiss_results: Dict):
    """Render FAISS chunk-level analysis."""
    st.markdown("### 🔍 FAISS Vector Retrieval Analysis")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Resume Chunks", faiss_results["num_resume_chunks"])
    with col2:
        st.metric("JD Chunks", faiss_results["num_jd_chunks"])
    with col3:
        st.metric("Avg. Match Score", f"{faiss_results['overall_score']:.3f}")

    with st.expander("📋 Chunk Match Details (sorted by score)"):
        for i, match in enumerate(faiss_results["chunk_matches"][:8]):
            score = match["best_score"]
            color = _score_color(score)
            st.markdown(
                f"**Chunk #{match['chunk_index']+1}** — "
                f"Score: <span style='color:{color};font-weight:bold;'>"
                f"{score:.3f}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"> Resume excerpt: _{match['resume_chunk'][:150]}..._")
            if match["top_matches"]:
                best = match["top_matches"][0]
                st.markdown(f"> Best JD match: _{best['jd_chunk'][:150]}..._")
            st.markdown("")


def _render_sentence_analysis(sent_data: Dict):
    """Render sentence-level matching analysis."""
    st.markdown("### 📝 Sentence-Level Matching")

    st.metric(
        "Avg. Best Sentence Match",
        f"{sent_data.get('avg_max_sim', 0):.3f}",
    )

    with st.expander("🔗 Resume Sentences → Best JD Matches (Top 10)"):
        matches = sent_data.get("best_matches_a_to_b", [])[:10]
        for m in matches:
            score = m["score"]
            color = _score_color(score)
            st.markdown(
                f"<span style='color:{color};'>● {score:.3f}</span> — "
                f"**Resume**: _{m['sentence'][:120]}_  \n"
                f"**JD Match**: _{m['best_match'][:120]}_",
                unsafe_allow_html=True,
            )
            st.markdown("")


def _score_color(score: float) -> str:
    """Map a score to a display color."""
    if score >= 0.8:
        return "#10b981"
    elif score >= 0.6:
        return "#3b82f6"
    elif score >= 0.4:
        return "#f59e0b"
    else:
        return "#ef4444"
