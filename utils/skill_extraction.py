SKILL_POOL = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "swift", "kotlin",
    "react", "angular", "vue", "next.js", "node.js", "django", "flask", "fastapi", "spring",
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "dynamodb",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins",
    "machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy",
    "git", "linux", "bash", "rest api", "graphql", "grpc", "kafka", "spark",
    "html", "css", "tailwind", "figma", "xcode", "swiftui",
    "agile", "scrum", "jira", "ci/cd", "devops", "microservices",
]

def extract_skills(resume_text, job_text):
    resume_lower = resume_text.lower()
    job_lower = job_text.lower()

    job_skills = [s for s in SKILL_POOL if s in job_lower]
    if not job_skills:
        job_skills = [s for s in SKILL_POOL if s in resume_lower]

    matched = [s for s in job_skills if s in resume_lower]
    missing = [s for s in job_skills if s not in resume_lower]

    return matched, missing