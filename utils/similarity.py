from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROLE_KEYWORDS = {
    "ML Engineer":         ["machine learning", "deep learning", "pytorch", "tensorflow", "model", "neural", "scikit", "nlp", "ai"],
    "Data Analyst":        ["sql", "tableau", "excel", "power bi", "analysis", "dashboard", "visualization", "statistics"],
    "Backend Developer":   ["api", "django", "flask", "node", "postgresql", "mysql", "rest", "microservices", "server"],
    "Frontend Developer":  ["react", "vue", "angular", "html", "css", "javascript", "typescript", "ui", "ux"],
    "DevOps Engineer":     ["docker", "kubernetes", "ci/cd", "aws", "azure", "terraform", "jenkins", "pipeline"],
    "Full Stack Developer":["react", "node", "api", "database", "frontend", "backend", "javascript", "python"],
    "Security Engineer":   ["penetration", "owasp", "vulnerability", "firewall", "siem", "encryption", "threat"],
    "iOS Developer":       ["swift", "swiftui", "xcode", "ios", "objective-c", "cocoa", "uikit"],
}

def calculate_similarity(resume_text, job_text):
    if not resume_text or not job_text:
        return 0
    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform([resume_text, job_text])
        score = cosine_similarity(matrix[0], matrix[1])[0][0]
        return round(min(score * 180, 100), 1)
    except:
        return 0

def classify_resume(text):
    text = text.lower()
    scores = {role: sum(1 for kw in kws if kw in text) for role, kws in ROLE_KEYWORDS.items()}
    return max(scores, key=scores.get)  