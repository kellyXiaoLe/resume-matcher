"""Global configuration for the Resume-Job Matching System."""

# Sentence-BERT model name
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"

# FAISS index parameters
FAISS_NLIST = 5  # Number of clusters for IVF index
FAISS_NPROBE = 3  # Number of clusters to search

# Matching weights for ensemble scoring
WEIGHTS = {
    "overall": 0.40,
    "skills": 0.30,
    "experience": 0.15,
    "education": 0.15,
}

# Score thresholds
SCORE_THRESHOLDS = {
    "excellent": 0.80,
    "good": 0.60,
    "fair": 0.40,
    "poor": 0.0,
}

# Text preprocessing
MAX_TEXT_LENGTH = 10000
MIN_TEXT_LENGTH = 50

# Skill categories
SKILL_CATEGORIES = [
    "programming_languages",
    "frameworks",
    "databases",
    "cloud_platforms",
    "tools",
    "soft_skills",
    "data_science",
    "devops",
    "design",
    "management",
]

# Section keywords for resume parsing
RESUME_SECTIONS = {
    "education": [
        "education", "academic background", "academic",
    ],
    "experience": [
        "professional experience", "work experience", "employment history",
        "experience", "career history",
    ],
    "skills": [
        "technical skills", "skills", "competencies", "proficiency",
        "technologies", "tools", "certifications", "certification",
    ],
    "projects": [
        "projects", "portfolio", "personal projects", "academic projects",
    ],
    "summary": [
        "summary", "objective", "profile", "about me",
    ],
    "publications": [
        "publications", "papers", "open source", "awards",
    ],
}
