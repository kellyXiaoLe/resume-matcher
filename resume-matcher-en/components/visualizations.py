"""Visualization components using Plotly and WordCloud."""

import io
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional

from wordcloud import WordCloud
import matplotlib.pyplot as plt


def render_visualizations(results: Dict):
    """Render all visualization charts."""

    st.markdown("### 📈 Visual Analysis")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Match Dashboard",
        "📊 Radar Chart",
        "☁️ Keyword Clouds",
        "📉 Score Distribution",
    ])

    with tab1:
        _render_gauge_chart(results["ensemble"])

    with tab2:
        _render_radar_chart(results["ensemble"])

    with tab3:
        _render_word_clouds(results.get("tfidf_features", {}))

    with tab4:
        _render_score_distributions(results)


def _render_gauge_chart(ensemble: Dict):
    """Render a gauge chart for the final score."""
    score = ensemble["final_percentage"]
    grade = ensemble["grade"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            number={"suffix": "%", "font": {"size": 48}},
            title={"text": "Overall Match Score", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 2},
                "bar": {"color": grade["color"], "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(239,68,68,0.15)"},
                    {"range": [40, 60], "color": "rgba(245,158,11,0.15)"},
                    {"range": [60, 80], "color": "rgba(59,130,246,0.15)"},
                    {"range": [80, 100], "color": "rgba(16,185,129,0.15)"},
                ],
                "threshold": {
                    "line": {"color": grade["color"], "width": 4},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )

    fig.update_layout(
        height=350,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
    )

    st.plotly_chart(fig, use_container_width=True)

    # Sub-score comparison bar chart
    sub = ensemble["sub_scores"]
    labels = ["TF-IDF", "SBERT", "Skill Match", "FAISS Chunk"]
    values = [sub["tfidf"] * 100, sub["sbert"] * 100, sub["skill_match"] * 100, sub["faiss_chunk"] * 100]
    colors = ["#6366f1", "#8b5cf6", "#a78bfa", "#c4b5fd"]

    fig_bar = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:.1f}%" for v in values],
                textposition="outside",
            )
        ]
    )
    fig_bar.update_layout(
        title="Model Score Comparison",
        yaxis=dict(range=[0, 100], title="Match Score (%)"),
        height=350,
        margin=dict(l=40, r=20, t=60, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
    )
    st.plotly_chart(fig_bar, use_container_width=True)


def _render_radar_chart(ensemble: Dict):
    """Render a radar chart for dimension scores."""
    dims = ensemble["dimensions"]

    categories = [d["label"] for d in dims.values()]
    values = [d["score"] * 100 for d in dims.values()]
    categories.append(categories[0])
    values.append(values[0])

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.2)",
            line=dict(color="#6366f1", width=2),
            marker=dict(size=8, color="#6366f1"),
            name="Match Score",
        )
    )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10, color="#999"),
            ),
            angularaxis=dict(
                tickfont=dict(size=13, color="#ccc"),
            ),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
        height=450,
        margin=dict(l=60, r=60, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_word_clouds(tfidf_features: Dict):
    """Render word clouds for resume and JD key terms."""

    if not tfidf_features:
        st.info("Select a model that includes TF-IDF to view keyword clouds.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Resume Keywords**")
        _generate_wordcloud(
            tfidf_features.get("text_a", []),
            colormap="cool",
        )

    with col2:
        st.markdown("**JD Keywords**")
        _generate_wordcloud(
            tfidf_features.get("text_b", []),
            colormap="autumn",
        )

    shared = tfidf_features.get("shared", [])
    if shared:
        st.markdown("**Shared Keywords (Overlap)**")
        _generate_wordcloud(
            [{"feature": f["feature"], "weight": f["combined"]} for f in shared],
            colormap="summer",
        )


def _generate_wordcloud(features: List[Dict], colormap: str = "viridis"):
    """Generate and display a word cloud from feature weights."""
    if not features:
        st.caption("No data available")
        return

    word_freq = {f["feature"]: f["weight"] for f in features if f.get("weight", 0) > 0}

    if not word_freq:
        st.caption("No data available")
        return

    wc = WordCloud(
        width=600,
        height=300,
        background_color=None,
        mode="RGBA",
        colormap=colormap,
        max_words=50,
        prefer_horizontal=0.7,
        min_font_size=10,
    ).generate_from_frequencies(word_freq)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    st.pyplot(fig)
    plt.close(fig)


def _render_score_distributions(results: Dict):
    """Render score distribution charts."""

    faiss_data = results.get("faiss_results")
    if faiss_data and faiss_data.get("score_distribution"):
        scores = faiss_data["score_distribution"]

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=scores,
                nbinsx=20,
                marker_color="#6366f1",
                opacity=0.8,
                name="Chunk Match Score",
            )
        )
        fig.add_vline(
            x=np.mean(scores),
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text=f"Mean: {np.mean(scores):.3f}",
        )
        fig.update_layout(
            title="FAISS Chunk Match Score Distribution",
            xaxis_title="Cosine Similarity",
            yaxis_title="Frequency",
            height=350,
            margin=dict(l=40, r=20, t=60, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e0e0e0"},
        )
        st.plotly_chart(fig, use_container_width=True)

    skill_data = results.get("skill_match", {})
    cat_scores = skill_data.get("category_scores", {})

    if cat_scores:
        cats = []
        scores = []
        for cat, info in cat_scores.items():
            cats.append(cat.replace("_", " ").title())
            scores.append(info["score"] * 100)

        fig = go.Figure(
            data=[
                go.Bar(
                    x=scores,
                    y=cats,
                    orientation="h",
                    marker=dict(
                        color=scores,
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Match %"),
                    ),
                    text=[f"{s:.0f}%" for s in scores],
                    textposition="outside",
                )
            ]
        )
        fig.update_layout(
            title="Skill Match by Category",
            xaxis=dict(range=[0, 110], title="Match Rate (%)"),
            height=max(300, len(cats) * 40 + 100),
            margin=dict(l=140, r=40, t=60, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e0e0e0"},
        )
        st.plotly_chart(fig, use_container_width=True)
