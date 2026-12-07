"""Skill names: one canonical spelling per skill.

Resumes say "ML", job posts say "Machine Learning". Without this, the
skill-overlap score would count them as different skills. Every skill the
LLM extracts goes through `normalize_skill` before it is compared.

The same table also powers `extract_skills_rules`, a no-LLM fallback that
finds known skills in text with regexes.
"""
from __future__ import annotations

import re
from functools import lru_cache

# canonical name -> aliases (lower-case). The canonical name is also an alias.
SKILL_ALIASES: dict[str, list[str]] = {
    # languages
    "python": ["python", "python3", "py"],
    "java": ["java", "core java"],
    "javascript": ["javascript", "js", "ecmascript", "es6"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c sharp"],
    "go": ["golang", "go lang"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "rust": ["rust"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql", "pl/sql"],
    "r": ["r programming", "r language"],
    "bash": ["bash", "shell scripting", "shell"],
    # web / backend
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vue.js", "vuejs"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "tailwind", "tailwind css", "sass"],
    "node.js": ["node.js", "nodejs", "node"],
    "express": ["express", "express.js", "expressjs"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi", "fast api"],
    "spring boot": ["spring boot", "springboot", "spring"],
    "rest api": ["rest api", "rest apis", "restful", "rest", "api design"],
    "graphql": ["graphql"],
    "microservices": ["microservices", "microservice"],
    "redis": ["redis"],
    "kafka": ["kafka", "apache kafka"],
    "mongodb": ["mongodb", "mongo"],
    # cloud / devops
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker", "containers", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ci/cd": ["ci/cd", "cicd", "ci cd", "github actions", "jenkins", "gitlab ci", "continuous integration"],
    "linux": ["linux", "unix"],
    "git": ["git", "github", "gitlab"],
    # data / ml
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl", "neural networks"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "cv", "opencv"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "statistics": ["statistics", "statistical analysis", "hypothesis testing", "a/b testing"],
    "data visualization": ["data visualization", "data visualisation", "plotly", "matplotlib", "seaborn"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "ms excel", "advanced excel"],
    "spark": ["spark", "pyspark", "apache spark"],
    "airflow": ["airflow", "apache airflow"],
    "etl": ["etl", "elt", "data pipelines", "data pipeline"],
    # llm / search
    "llm": ["llm", "llms", "large language models", "large language model", "gpt", "generative ai", "genai"],
    "prompt engineering": ["prompt engineering", "prompting"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "langchain": ["langchain"],
    "vector database": ["vector database", "vector db", "faiss", "pinecone", "chroma", "weaviate", "qdrant", "pgvector"],
    "embeddings": ["embeddings", "embedding", "sentence transformers", "sentence-transformers"],
    "semantic search": ["semantic search"],
    "recommender systems": ["recommender systems", "recommendation systems", "recommender", "recommendations"],
    "information retrieval": ["information retrieval", "search ranking", "ranking", "bm25", "elasticsearch"],
    "llm evaluation": ["llm evaluation", "llm evals", "evals"],
    # mobile
    "android": ["android", "android sdk"],
    "ios": ["ios"],
    "flutter": ["flutter", "dart"],
    "react native": ["react native"],
    # testing / qa
    "selenium": ["selenium"],
    "test automation": ["test automation", "automation testing", "automated testing"],
    "unit testing": ["unit testing", "pytest", "junit", "jest"],
    "manual testing": ["manual testing"],
    # security
    "network security": ["network security", "firewalls", "ids/ips"],
    "penetration testing": ["penetration testing", "pentesting", "vapt", "ethical hacking"],
    "siem": ["siem", "splunk"],
    # design / product
    "figma": ["figma"],
    "ui/ux design": ["ui/ux", "ux design", "ui design", "user experience", "wireframing", "prototyping"],
    "user research": ["user research", "usability testing"],
    "product management": ["product management", "product roadmap", "roadmapping"],
    "agile": ["agile", "scrum", "jira"],
    # other
    "system design": ["system design", "distributed systems", "scalability"],
    "data structures": ["data structures", "algorithms", "dsa"],
    "blockchain": ["blockchain", "solidity", "web3", "polygon", "ethereum"],
    "communication": ["communication skills", "communication"],
    # Common in real job boards (Naukri / LinkedIn skill tags). Vague tags such as
    # "development", "coding" or "software" are left out on purpose.
    "c": ["c", "c programming", "c language"],
    "php": ["php", "php development"],
    "laravel": ["laravel"],
    "wordpress": ["wordpress"],
    "drupal": ["drupal"],
    "jquery": ["jquery"],
    "ajax": ["ajax"],
    "bootstrap": ["bootstrap"],
    "json": ["json"],
    "xml": ["xml"],
    ".net": [".net", "dotnet", "dot net", ".net core", "asp.net", "asp.net mvc", "entity framework", "wcf", "wpf"],
    "j2ee": ["j2ee", "java ee", "jsp", "servlets", "struts"],
    "hibernate": ["hibernate"],
    "maven": ["maven"],
    "tomcat": ["tomcat", "apache tomcat"],
    "mvc": ["mvc"],
    "web services": ["web services", "soap", "soa"],
    "oracle": ["oracle", "oracle database", "oracle db"],
    "sql server": ["sql server", "ms sql", "mssql", "ms sql server", "ssis", "ssrs"],
    "nosql": ["nosql"],
    "hadoop": ["hadoop", "hdfs", "mapreduce"],
    "hive": ["hive", "apache hive"],
    "scala": ["scala"],
    "snowflake": ["snowflake"],
    "bigquery": ["bigquery", "big query"],
    "informatica": ["informatica"],
    "data warehousing": ["data warehousing", "data warehouse", "dwh"],
    "data modeling": ["data modeling", "data modelling"],
    "data analysis": ["data analysis", "data analytics"],
    "data science": ["data science"],
    "data mining": ["data mining"],
    "sap": ["sap", "sap hana", "sap s hana", "sap s/4hana", "s/4hana", "sap abap", "abap", "sap abap development"],
    "salesforce": ["salesforce", "sfdc", "apex"],
    "erp": ["erp"],
    "crm": ["crm"],
    "perl": ["perl"],
    "vmware": ["vmware"],
    "svn": ["svn", "subversion"],
    "photoshop": ["photoshop", "adobe photoshop"],
    "seo": ["seo", "search engine optimization"],
    "networking": ["networking", "tcp/ip", "computer networks"],
    "performance testing": ["performance testing", "load testing", "jmeter"],
    "business analysis": ["business analysis", "requirements gathering"],
    "project management": ["project management", "pmp"],
    "troubleshooting": ["troubleshooting", "debugging"],
    "cloud computing": ["cloud computing", "cloud"],
    "sdlc": ["sdlc", "software development life cycle"],
    "oop": ["oop", "oops", "object oriented programming", "object oriented design"],
}

# Aliases too short / ambiguous to search for in free text (still fine when the
# LLM hands them to us as a skill name).
_UNSAFE_IN_TEXT = {"c", "cloud", "apex", "mvc", "soa", "erp", "crm", "oops", "hive", "py", "ts", "r", "go", "dl", "cv", "rest", "node", "spring", "shell", "ml", "ios", "swift", "rust", "excel", "communication", "ranking", "recommendations", "gpt", "lambda", "s3", "ec2", "containers", "evals", "embedding", "unix", "torch", "dart"}


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for canon, aliases in SKILL_ALIASES.items():
        idx[canon] = canon
        for a in aliases:
            idx[a] = canon
    return idx


def normalize_skill(skill: str) -> str:
    """Map any spelling of a skill to its canonical name (unknown skills are kept, lower-cased)."""
    s = re.sub(r"\s+", " ", skill.strip().lower())
    s = s.strip(" .,;:")
    return _alias_index().get(s, s)


def normalize_skills(skills: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for s in skills:
        n = normalize_skill(s)
        if n:
            seen.setdefault(n, None)
    return list(seen)


@lru_cache(maxsize=1)
def _text_patterns() -> list[tuple[re.Pattern, str]]:
    pats = []
    for canon, aliases in SKILL_ALIASES.items():
        for a in set(aliases + [canon]):
            if a in _UNSAFE_IN_TEXT:
                continue
            # word-ish boundaries that also work for c++, c#, node.js, ci/cd
            pats.append((re.compile(rf"(?<![\w+#]){re.escape(a)}(?![\w+#])", re.I), canon))
    # longest aliases first so "react native" wins over "react"
    pats.sort(key=lambda p: -len(p[0].pattern))
    return pats


def extract_skills_rules(text: str) -> list[str]:
    """Find known skills in free text (no LLM)."""
    found: dict[str, None] = {}
    remaining = text
    for pat, canon in _text_patterns():
        if pat.search(remaining):
            found.setdefault(canon, None)
            remaining = pat.sub(" ", remaining)  # stop "react native" also counting as "react"
    # ambiguous words that are only a skill when written with this exact casing
    for token, canon in _CASE_SENSITIVE_TOKENS:
        if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", remaining):
            found.setdefault(canon, None)
    return list(found)


_CASE_SENSITIVE_TOKENS = [
    ("ML", "machine learning"),
    ("iOS", "ios"),
    ("Excel", "excel"),
    ("Swift", "swift"),
    ("Rust", "rust"),
    ("REST", "rest api"),
    ("LLMs", "llm"),
    ("GPT", "llm"),
]
