# 🎯 Smart Resume-Job Matcher: AI-Powered Recruitment Analytics

An enterprise-grade **Resume Screening & Semantic Matching** application built with **Streamlit** and **State-of-the-Art NLP**. This system moves beyond simple keyword counting to understand the deep semantic relationship between job requirements and candidate profiles.

---

## 🚀 Business Logic & Value Proposition

In modern recruitment, HR teams face two major challenges:
1. **Keyword Stuffing**: Candidates "gaming" traditional ATS by repeating keywords.
2. **Semantic Gap**: Qualified candidates being filtered out because they use synonyms or different terminology for the same skills.

**This solution addresses these by implementing a multi-layered matching strategy:**
- **Objective Skill Extraction**: A curated database of 200+ industry skills across 10 categories (Frontend, Backend, Cloud, Data Science, etc.).
- **Semantic Understanding**: Using **Sentence-BERT (SBERT)** to capture the "intent" and "context" of experience, not just the words.
- **Granular Analysis**: **FAISS-powered** chunk-level matching to identify specific paragraphs in a resume that best satisfy specific job requirements.

---

## 🛠 Framework & Tech Stack

The project is architected as a modular pipeline for high performance and maintainability:

| Layer | Component | Technology |
| :--- | :--- | :--- |
| **Interface** | Responsive UI | **Streamlit** (Custom CSS/Glassmorphism) |
| **Logic** | Text Processing | **spaCy**, **NLTK** (Lemmatization & Tokenization) |
| **Heuristics** | Rule-Based Engine | Regex-based Skill Extraction & Metadata Scoring |
| **Vector Engine** | Semantic Search | **Sentence-Transformers** (MiniLM-L6-v2) |
| **Retrieval** | Dense Indexing | **FAISS** (Facebook AI Similarity Search) |
| **Analytics** | Visualization | **Plotly**, **WordCloud**, **Matplotlib** |

---

## 🏗 System Architecture

```mermaid
graph TD
    A[PDF Resume] --> B[PDF Parser: pdfplumber/PyPDF2]
    C[Job Description] --> D[Text Preprocessor]
    B --> D
    D --> E{Analysis Engines}
    E --> F[TF-IDF Feature Extraction]
    E --> G[SBERT Semantic Embeddings]
    E --> H[FAISS Chunk-level Retrieval]
    E --> I[Regex Skill Extraction]
    F & G & H & I --> J[Weighted Ensemble Scorer]
    J --> K[Interactive Dashboard]
```

---

## 💎 Core Features

### 1. Multi-Engine Similarity Analysis
- **TF-IDF Baseline**: Captures exact keyword overlap for traditional ATS compliance.
- **SBERT Semantic Matching**: Uses dense vectors to find conceptual similarity (e.g., matching "Distributed Systems" with "Microservices Architecture").
- **Hybrid Scoring**: A weighted ensemble that balances precision and recall.

### 2. Intelligent Skill Gap Analysis
- Automatic categorization of matched and missing skills.
- Categorized skills: *Programming, Frameworks, Cloud/DevOps, Database, Data Science, Soft Skills, etc.*

### 3. FAISS-Powered Deep Dive
- Splits the documents into semantic chunks.
- Uses **FAISS** to retrieve the most relevant evidence from the resume for each part of the job description.

### 4. Interactive Visualizations
- **Match Gauge**: Quick visualization of the overall "Fit Grade" (A-D).
- **Radar Charts**: Multi-dimensional breakdown (Skills vs. Experience vs. Education).
- **Skill Word Clouds**: Visual representation of the most prominent keywords in both documents.

---

## ⚙️ Setup & Installation

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Shanaia0805/resume-matcher.git
cd resume-matcher/resume-matcher-en

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dependency Initialization
```bash
# Download spaCy model
python -m spacy download en_core_web_sm

# Initialize NLTK resources
python -c "import nltk; nltk.download(['punkt', 'stopwords', 'wordnet', 'punkt_tab'])"
```

### 3. Launch the Application
```bash
streamlit run app.py
```

---

## 📊 Scoring Methodology

The system uses a **Weighted Ensemble Scorer** for professional-grade accuracy:

| Dimension | Weight | Description |
| :--- | :--- | :--- |
| **Semantic Similarity** | 40% | Balanced SBERT and TF-IDF cosine similarity. |
| **Skill Match** | 30% | Precision/Recall against the curated skill database. |
| **Experience Fit** | 15% | Heuristic matching of years and role seniority. |
| **Education Fit** | 15% | Degree level alignment (BS/MS/PhD) and field relevance. |

---

## 📁 Directory Structure

```text
resume-matcher-en/
├── app.py                # Main Entry Point (Streamlit)
├── config.py             # System Hyperparameters & Weights
├── components/           # UI Modular Components (Sidebar, Charts)
├── models/               # Core Algorithms (SBERT, TF-IDF, FAISS, Ensemble)
├── utils/                # PDF Parsing & NLP Preprocessing
└── data/                 # Skill Keywords Knowledge Base
