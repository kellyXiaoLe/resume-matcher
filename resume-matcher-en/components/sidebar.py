"""Sidebar component for model selection and settings."""

import streamlit as st


def render_sidebar() -> dict:
    """Render the sidebar and return user settings."""

    with st.sidebar:
        st.markdown("## ⚙️ Match Settings")
        st.markdown("---")

        model_choice = st.radio(
            "🤖 Matching Model",
            options=["hybrid", "sbert", "tfidf"],
            format_func=lambda x: {
                "hybrid": "🔀 Hybrid Mode (Recommended)",
                "sbert": "🧠 Sentence-BERT",
                "tfidf": "📊 TF-IDF (Baseline)",
            }[x],
            index=0,
            help="Hybrid mode combines multiple models for the best results.",
        )

        st.markdown("---")

        with st.expander("🔧 Advanced Settings"):
            chunk_analysis = st.checkbox(
                "Enable FAISS chunk-level retrieval",
                value=True,
                help="Splits text into chunks and uses FAISS for fine-grained vector similarity search.",
            )

            chunk_size = st.slider(
                "Chunk size (words)",
                min_value=30,
                max_value=200,
                value=80,
                step=10,
                help="Target number of words per text chunk.",
            )

            sentence_analysis = st.checkbox(
                "Enable sentence-level matching",
                value=True,
                help="Analyzes the similarity between each sentence pair across resume and JD.",
            )

            top_k = st.slider(
                "Top-K matches per chunk",
                min_value=1,
                max_value=10,
                value=3,
                help="Number of best matches returned per text chunk.",
            )

        st.markdown("---")

        st.markdown("## 📖 How to Use")
        st.markdown(
            """
            1. Enter the **Job Description** on the right
            2. Upload a **PDF resume** file
            3. Choose a matching model
            4. Click **Start Match Analysis**
            5. Review the detailed results
            """
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; opacity: 0.6; font-size: 0.8em;">
                Smart Resume Matcher v1.0<br>
                NLP & Semantic Similarity
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "model_choice": model_choice,
        "chunk_analysis": chunk_analysis,
        "chunk_size": chunk_size,
        "sentence_analysis": sentence_analysis,
        "top_k": top_k,
    }
