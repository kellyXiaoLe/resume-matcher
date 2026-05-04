"""Upload section component for job description and resume input."""

import streamlit as st
from typing import Optional, Tuple


SAMPLE_JD = """Senior Machine Learning Engineer

About the Role:
We are looking for an experienced Machine Learning Engineer to join our AI team. 
You will design, develop, and deploy machine learning models that power our core products.

Responsibilities:
- Design and implement machine learning pipelines for production systems
- Develop NLP models for text classification, entity extraction, and semantic search
- Build and optimize recommendation systems
- Collaborate with data engineers to build scalable data pipelines
- Conduct A/B testing and model performance evaluation
- Mentor junior engineers and contribute to technical documentation

Requirements:
- Master's degree or PhD in Computer Science, Machine Learning, or related field
- 5+ years of experience in machine learning engineering
- Strong proficiency in Python, PyTorch or TensorFlow
- Experience with NLP techniques: transformers, BERT, embeddings, text similarity
- Familiarity with vector databases (FAISS, Pinecone, Weaviate)
- Experience with cloud platforms (AWS, GCP, or Azure)
- Knowledge of MLOps practices: CI/CD, model monitoring, A/B testing
- Experience with SQL and NoSQL databases
- Strong communication and problem-solving skills

Nice to Have:
- Experience with LLMs and prompt engineering
- Contributions to open-source ML projects
- Publications in ML/NLP conferences
- Experience with Spark or distributed computing
"""


def render_upload_section() -> Tuple[Optional[str], Optional[object]]:
    """Render the input section with JD text area and PDF uploader."""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 📋 Job Description")

        use_sample = st.checkbox("Use sample JD", value=False)

        jd_text = st.text_area(
            "Paste the job description here",
            value=SAMPLE_JD.strip() if use_sample else "",
            height=350,
            placeholder="Paste the job description here...\n\nInclude: job title, responsibilities, required skills, education requirements, etc.",
        )

        if jd_text:
            word_count = len(jd_text.split())
            st.caption(f"📝 {word_count} words entered")

    with col2:
        st.markdown("### 📄 Upload Resume")

        uploaded_file = st.file_uploader(
            "Upload a PDF resume",
            type=["pdf"],
            help="PDF format only. Recommended file size under 10 MB.",
        )

        if uploaded_file is not None:
            st.success(f"✅ Uploaded: {uploaded_file.name}")
            file_size = uploaded_file.size / 1024
            st.caption(f"📦 File size: {file_size:.1f} KB")
        else:
            st.info("👆 Please upload a PDF resume file")

            st.markdown(
                """
                <div style="
                    border: 2px dashed #666;
                    border-radius: 12px;
                    padding: 40px 20px;
                    text-align: center;
                    margin: 20px 0;
                    opacity: 0.5;
                ">
                    <div style="font-size: 3em; margin-bottom: 10px;">📄</div>
                    <p>Drag & drop a PDF file here<br>or click the button above to browse</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return jd_text, uploaded_file
