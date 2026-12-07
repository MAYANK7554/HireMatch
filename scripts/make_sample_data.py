"""Generate a SYNTHETIC sample dataset + labelled test set.

Why: so the whole project runs out of the box, and so we have test cases
whose correct answers are known (we generated them). Swap in a real dataset
(e.g. a Kaggle job-postings CSV) with `hirematch build --csv ...`.

Outputs:
  data/sample_jobs.json    150 fake job posts
  data/eval_set.json       40 fake resumes + 20 search queries, each with graded relevant job ids
  data/sample_resumes/*.txt  a few of the fake resumes, for trying the app

Relevance grades (used by nDCG):
  2 = right role family AND right level AND location works
  1 = right family but level or location slightly off, OR a closely related family with level+location right
  0 = everything else
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
rng = random.Random(42)

LEVELS = ["intern", "entry", "mid", "senior"]
YEARS = {"intern": None, "entry": "0-1", "mid": "2-4", "senior": "5+"}

CITIES = {
    "bengaluru": ["Bengaluru, Karnataka", "Bangalore", "Bangalore, India"],
    "gurugram": ["Gurugram, Haryana", "Gurgaon", "Gurgaon, India"],
    "noida": ["Noida, Uttar Pradesh", "Noida"],
    "delhi": ["New Delhi", "Delhi"],
    "pune": ["Pune, Maharashtra", "Pune"],
    "hyderabad": ["Hyderabad, Telangana", "Hyderabad"],
    "mumbai": ["Mumbai, Maharashtra", "Mumbai"],
    "chennai": ["Chennai, Tamil Nadu", "Chennai"],
}
METRO = {"gurugram": "delhi ncr", "noida": "delhi ncr", "delhi": "delhi ncr"}

COMPANIES = [
    "Brightloop", "Kitepath Labs", "Norvale", "Quillstack", "Tarnwave", "Orbitly", "Pinecrest Tech",
    "Saffron Systems", "Lumora", "Cobaltine", "Fernhill Digital", "Juniper Arc", "Mosaic Grid",
    "Redkite Analytics", "Sundial Health", "Tidewell", "Vantor", "Zestbyte", "Hollowpine", "Ambergate",
]

FAMILIES = {
    "backend": {
        "titles": {
            "intern": ["Backend Developer Intern", "Software Engineering Intern - Backend"],
            "entry": ["Backend Engineer", "Junior Backend Developer", "Software Engineer - Backend"],
            "mid": ["Backend Engineer II", "Software Engineer, Platform APIs"],
            "senior": ["Senior Backend Engineer", "Senior Software Engineer - Backend"],
        },
        "core": ["Python", "Java", "Node.js", "SQL", "REST APIs", "Django", "FastAPI", "Spring Boot", "Microservices", "Redis", "MongoDB"],
        "extra": ["Docker", "AWS", "Kafka", "Kubernetes", "System Design"],
        "duties": ["design and build REST APIs that handle millions of requests a day",
                   "own backend services end to end, from design to production",
                   "improve the performance and reliability of our core services",
                   "work with product and frontend teams to ship features quickly"],
        "self": ["I build server-side services and APIs", "I like working on the systems behind an app: APIs, databases and queues",
                 "I write the server code that powers web products"],
    },
    "frontend": {
        "titles": {
            "intern": ["Frontend Developer Intern", "UI Engineering Intern"],
            "entry": ["Frontend Engineer", "Junior React Developer", "UI Developer"],
            "mid": ["Frontend Engineer II", "Web Engineer - Frontend"],
            "senior": ["Senior Frontend Engineer", "Senior UI Engineer"],
        },
        "core": ["React", "JavaScript", "TypeScript", "HTML", "CSS", "Next.js", "Vue", "Angular"],
        "extra": ["Figma", "Jest", "GraphQL", "REST APIs"],
        "duties": ["build fast, accessible user interfaces for our web app",
                   "turn Figma designs into pixel-perfect, responsive pages",
                   "own the frontend architecture and component library",
                   "work closely with designers and backend engineers"],
        "self": ["I craft responsive interfaces for the web", "I care about how websites look and feel to users",
                 "I turn designs into clean, interactive web pages"],
    },
    "fullstack": {
        "titles": {
            "intern": ["Full Stack Developer Intern", "MERN Stack Intern"],
            "entry": ["Full Stack Engineer", "Junior Full Stack Developer", "MERN Developer"],
            "mid": ["Full Stack Engineer II", "Product Engineer (Full Stack)"],
            "senior": ["Senior Full Stack Engineer", "Senior Product Engineer"],
        },
        "core": ["React", "Node.js", "Express", "MongoDB", "JavaScript", "TypeScript", "SQL", "REST APIs"],
        "extra": ["Docker", "AWS", "Next.js", "Redis"],
        "duties": ["ship features across the frontend and backend",
                   "build web apps end to end with React and Node",
                   "own product features from database schema to UI",
                   "move fast in a small product team"],
        "self": ["I build complete web apps, from database to UI", "I enjoy owning features across the whole web stack",
                 "I work on both the client and server side of web products"],
    },
    "data_analyst": {
        "titles": {
            "intern": ["Data Analyst Intern", "Business Analytics Intern"],
            "entry": ["Data Analyst", "Junior Data Analyst", "Business Analyst"],
            "mid": ["Data Analyst II", "Product Analyst"],
            "senior": ["Senior Data Analyst", "Senior Product Analyst"],
        },
        "core": ["SQL", "Excel", "Python", "Power BI", "Tableau", "Statistics", "Data Visualization", "Pandas"],
        "extra": ["A/B testing", "Spark", "Communication skills"],
        "duties": ["build dashboards that leadership uses every week",
                   "dig into data to answer business questions",
                   "define and track key product metrics",
                   "present findings clearly to non-technical teams"],
        "self": ["I turn raw business data into dashboards and insights", "I like answering business questions with numbers",
                 "I analyse data and explain what it means for the business"],
    },
    "data_scientist": {
        "titles": {
            "intern": ["Data Science Intern", "Machine Learning Intern"],
            "entry": ["Data Scientist", "Associate Data Scientist", "Junior Data Scientist"],
            "mid": ["Data Scientist II", "Applied Data Scientist"],
            "senior": ["Senior Data Scientist", "Lead Data Scientist"],
        },
        "core": ["Python", "Machine Learning", "Statistics", "scikit-learn", "Pandas", "SQL", "Deep Learning"],
        "extra": ["NLP", "PyTorch", "Spark", "TensorFlow"],
        "duties": ["build predictive models for churn, pricing and demand",
                   "run experiments and turn results into product decisions",
                   "take models from notebook to production with engineers",
                   "explore large datasets to find patterns"],
        "self": ["I build predictive models from data", "I use statistics and modelling to predict outcomes",
                 "I train models and test hypotheses on real data"],
    },
    "ml_engineer": {
        "titles": {
            "intern": ["ML Engineering Intern", "AI/ML Intern"],
            "entry": ["Machine Learning Engineer", "Junior ML Engineer"],
            "mid": ["Machine Learning Engineer II", "MLOps Engineer"],
            "senior": ["Senior Machine Learning Engineer", "Senior MLOps Engineer"],
        },
        "core": ["Python", "PyTorch", "TensorFlow", "Machine Learning", "Deep Learning", "Docker"],
        "extra": ["Kubernetes", "AWS", "Spark", "Computer Vision"],
        "duties": ["train, deploy and monitor deep learning models",
                   "build pipelines that take models to production",
                   "optimise model latency and serving cost",
                   "work with data scientists to productionise research"],
        "self": ["I train and deploy neural network models", "I take deep learning models from training to production",
                 "I work on model training pipelines and serving"],
    },
    "llm_engineer": {
        "titles": {
            "intern": ["AI Engineering Intern (LLMs)", "GenAI Intern"],
            "entry": ["AI Engineer", "LLM Engineer", "Applied AI Engineer"],
            "mid": ["AI Engineer II", "LLM Engineer - Search & Agents"],
            "senior": ["Senior AI Engineer", "Senior LLM Engineer"],
        },
        "core": ["Python", "LLMs", "Prompt Engineering", "RAG", "LangChain", "Vector Databases", "Embeddings", "Semantic Search", "LLM evals"],
        "extra": ["Recommender Systems", "Information Retrieval", "FastAPI", "Docker"],
        "duties": ["build LLM-powered agents that use tools and remember context",
                   "design retrieval pipelines over large document collections",
                   "evaluate and improve the quality of model outputs",
                   "ship AI features to production and keep them reliable"],
        "self": ["I build apps on top of large language models", "I work on chatbots, retrieval and AI agents",
                 "I build generative AI features with retrieval and prompting"],
    },
    "data_engineer": {
        "titles": {
            "intern": ["Data Engineering Intern"],
            "entry": ["Data Engineer", "Junior Data Engineer", "ETL Developer"],
            "mid": ["Data Engineer II", "Big Data Engineer"],
            "senior": ["Senior Data Engineer", "Lead Data Engineer"],
        },
        "core": ["Python", "SQL", "Spark", "Airflow", "ETL", "Kafka"],
        "extra": ["AWS", "GCP", "Docker"],
        "duties": ["build and maintain reliable data pipelines",
                   "model data in our warehouse for analytics teams",
                   "process billions of events with Spark and Kafka",
                   "improve data quality and monitoring"],
        "self": ["I build the pipelines that move and clean data", "I work on data infrastructure and warehousing",
                 "I process large volumes of data in batch and streaming jobs"],
    },
    "devops": {
        "titles": {
            "intern": ["DevOps Intern", "Cloud Engineering Intern"],
            "entry": ["DevOps Engineer", "Junior Cloud Engineer", "Site Reliability Engineer"],
            "mid": ["DevOps Engineer II", "Platform Engineer"],
            "senior": ["Senior DevOps Engineer", "Senior Site Reliability Engineer"],
        },
        "core": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD", "Linux", "Bash"],
        "extra": ["Python", "GCP", "Azure", "Golang"],
        "duties": ["manage cloud infrastructure as code",
                   "build CI/CD pipelines for dozens of services",
                   "keep production up with monitoring and on-call",
                   "cut cloud costs without hurting reliability"],
        "self": ["I automate infrastructure and deployments", "I keep servers and deployments running smoothly",
                 "I work on cloud setup, containers and release pipelines"],
    },
    "mobile": {
        "titles": {
            "intern": ["Android Developer Intern", "Mobile App Intern"],
            "entry": ["Android Developer", "Mobile Engineer", "Flutter Developer"],
            "mid": ["Mobile Engineer II", "Android Engineer"],
            "senior": ["Senior Android Engineer", "Senior Mobile Engineer"],
        },
        "core": ["Android", "Kotlin", "Java", "Flutter", "React Native"],
        "extra": ["REST APIs", "Git", "Unit testing"],
        "duties": ["build and ship features in our mobile app",
                   "improve app performance and crash rates",
                   "work with designers on smooth mobile experiences",
                   "publish releases to the Play Store"],
        "self": ["I build apps for phones", "I make Android and cross-platform mobile apps",
                 "I develop and publish mobile applications"],
    },
    "qa": {
        "titles": {
            "intern": ["QA Intern", "Software Testing Intern"],
            "entry": ["QA Engineer", "Software Test Engineer", "Automation Tester"],
            "mid": ["SDET II", "QA Automation Engineer"],
            "senior": ["Senior QA Engineer", "Senior SDET"],
        },
        "core": ["Selenium", "Test Automation", "Manual Testing", "Java", "Python", "Unit testing"],
        "extra": ["CI/CD", "SQL", "Agile"],
        "duties": ["write automated test suites for web and API",
                   "find and report bugs before release",
                   "set up testing in our CI pipeline",
                   "own release quality for a product area"],
        "self": ["I find bugs and automate tests", "I make sure software works before it ships",
                 "I write automated checks for web apps"],
    },
    "security": {
        "titles": {
            "intern": ["Cyber Security Intern"],
            "entry": ["Security Analyst", "Junior Security Engineer", "SOC Analyst"],
            "mid": ["Security Engineer II", "Application Security Engineer"],
            "senior": ["Senior Security Engineer"],
        },
        "core": ["Network Security", "Penetration Testing", "SIEM", "Linux", "Python"],
        "extra": ["AWS", "Bash"],
        "duties": ["monitor and respond to security alerts",
                   "run penetration tests on our apps",
                   "harden our cloud and network setup",
                   "train engineers on secure coding"],
        "self": ["I protect systems from attacks", "I test apps for vulnerabilities and fix them",
                 "I monitor networks for threats"],
    },
    "designer": {
        "titles": {
            "intern": ["Product Design Intern", "UI/UX Design Intern"],
            "entry": ["Product Designer", "UI/UX Designer", "Junior UX Designer"],
            "mid": ["Product Designer II", "UX Designer"],
            "senior": ["Senior Product Designer"],
        },
        "core": ["Figma", "UI/UX", "User Research", "Prototyping"],
        "extra": ["HTML", "CSS", "Agile"],
        "duties": ["design flows and screens for our app",
                   "run user research and usability tests",
                   "maintain our design system",
                   "work with PMs and engineers from idea to launch"],
        "self": ["I design screens and user journeys", "I make products easy and pleasant to use",
                 "I sketch, prototype and test app designs with users"],
    },
    "product_manager": {
        "titles": {
            "intern": ["Product Management Intern", "APM Intern"],
            "entry": ["Associate Product Manager", "Product Analyst - APM track"],
            "mid": ["Product Manager", "Product Manager - Growth"],
            "senior": ["Senior Product Manager"],
        },
        "core": ["Product Management", "Agile", "SQL", "Communication skills", "User Research"],
        "extra": ["Figma", "A/B testing"],
        "duties": ["own the roadmap for a product area",
                   "talk to users and turn problems into specs",
                   "work with engineering and design to ship",
                   "track metrics and decide what to build next"],
        "self": ["I decide what to build and why", "I turn user problems into product plans",
                 "I work between users, design and engineering to ship products"],
    },
}

ADJACENT = {
    "backend": {"fullstack", "data_engineer", "devops"},
    "frontend": {"fullstack", "designer"},
    "fullstack": {"backend", "frontend"},
    "data_analyst": {"data_scientist", "product_manager"},
    "data_scientist": {"data_analyst", "ml_engineer", "llm_engineer"},
    "ml_engineer": {"data_scientist", "llm_engineer"},
    "llm_engineer": {"ml_engineer", "data_scientist", "backend"},
    "data_engineer": {"backend", "data_scientist"},
    "devops": {"backend", "security"},
    "mobile": {"frontend"},
    "qa": {"backend"},
    "security": {"devops"},
    "designer": {"frontend", "product_manager"},
    "product_manager": {"designer", "data_analyst"},
}

# Spellings a resume might use instead of the job post's spelling
RESUME_SPELLINGS = {
    "Machine Learning": ["ML", "machine learning"], "JavaScript": ["JS", "Javascript"], "Kubernetes": ["k8s", "Kubernetes"],
    "Node.js": ["NodeJS", "Node.js"], "React": ["ReactJS", "React.js"], "REST APIs": ["RESTful services", "REST APIs"],
    "LLMs": ["large language models", "LLMs", "GenAI"], "Vector Databases": ["FAISS", "Pinecone", "vector DBs"],
    "PostgreSQL": ["Postgres"], "scikit-learn": ["sklearn"], "Data Visualization": ["Matplotlib", "Plotly"],
    "Golang": ["Go lang", "Golang"], "UI/UX": ["UX design", "UI/UX"], "CI/CD": ["GitHub Actions", "Jenkins"],
    "Test Automation": ["automation testing"], "Penetration Testing": ["VAPT", "pentesting"],
}


def job_level_years(level: str) -> str:
    y = YEARS[level]
    return "" if y is None else f"{y} years of experience"


def make_jobs(n: int = 150) -> list[dict]:
    jobs = []
    fams = list(FAMILIES)
    for i in range(n):
        fam = fams[i % len(fams)]
        f = FAMILIES[fam]
        level = rng.choices(LEVELS, weights=[2, 3, 3, 2])[0]
        remote = rng.random() < 0.25
        city = rng.choice(list(CITIES))
        loc = "Remote (India)" if remote else rng.choice(CITIES[city])
        title = rng.choice(f["titles"][level])
        company = rng.choice(COMPANIES)
        req = rng.sample(f["core"], k=min(len(f["core"]), rng.randint(3, 5)))
        nice = rng.sample(f["extra"], k=min(len(f["extra"]), rng.randint(1, 2)))
        duties = rng.sample(f["duties"], k=3)
        exp_line = {
            "intern": "This is a 6-month internship for students in their final years. Freshers welcome.",
            "entry": f"We're looking for freshers or people with {YEARS['entry']} years of experience.",
            "mid": f"You have {YEARS['mid']} years of experience building production systems.",
            "senior": f"You have {YEARS['senior']} years of experience and have led projects end to end.",
        }[level]
        where = "This role is fully remote within India." if remote else f"This role is based in our {loc.split(',')[0]} office."
        desc = (
            f"{company} is hiring a {title}. "
            f"You will {duties[0]}, {duties[1]}, and {duties[2]}.\n\n"
            f"What we're looking for:\n" + "\n".join(f"- {s}" for s in req) + "\n"
            f"{exp_line}\n\n"
            f"Nice to have:\n" + "\n".join(f"- {s}" for s in nice) + "\n\n"
            f"{where}"
        )
        jobs.append({
            "job_id": f"J{i:04d}",
            "title": title,
            "company": company,
            "location": loc,
            "remote": remote,
            "level_hint": "",
            "description": desc,
            # ground-truth attributes, used only to label the test set
            "_family": fam, "_level": level, "_city": None if remote else city,
        })
    return jobs


def respell(skill: str) -> str:
    if skill in RESUME_SPELLINGS and rng.random() < 0.7:
        return rng.choice(RESUME_SPELLINGS[skill])
    return skill


def loc_ok(job: dict, cand: dict) -> bool:
    if job["remote"]:
        return cand["open_to_remote"]
    return METRO.get(job["_city"], job["_city"]) == METRO.get(cand["city"], cand["city"])


def grade(job: dict, cand: dict) -> int:
    same = job["_family"] == cand["family"]
    adj = job["_family"] in ADJACENT[cand["family"]]
    lvl_ok = job["_level"] == cand["level"]
    lvl_near = abs(LEVELS.index(job["_level"]) - LEVELS.index(cand["level"])) <= 1
    l_ok = loc_ok(job, cand)
    if same and lvl_ok and l_ok:
        return 2
    if same and ((lvl_ok and not l_ok) or (lvl_near and l_ok)):
        return 1
    if adj and lvl_ok and l_ok:
        return 1
    return 0


def make_resume(cand: dict) -> str:
    f = FAMILIES[cand["family"]]
    skills = rng.sample(f["core"], k=min(len(f["core"]), rng.randint(3, 5)))
    skills += rng.sample(f["extra"], k=1)
    skills = [respell(s) for s in skills]
    name = rng.choice(["Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Isha", "Vihaan", "Meera", "Arjun", "Sara"])
    surname = rng.choice(["Sharma", "Iyer", "Gupta", "Reddy", "Khan", "Das", "Patel", "Nair", "Singh", "Joshi"])
    city_name = rng.choice(CITIES[cand["city"]]).split(",")[0]
    self_line = rng.choice(f["self"])
    remote_line = "Open to remote or on-site roles." if cand["open_to_remote"] else f"Only looking for on-site roles in {city_name}."
    lvl = cand["level"]
    if lvl == "intern":
        head = f"Final-year B.Tech student, looking for an internship. {self_line}."
        exp = "Projects:\n- " + f"Built a college project using {skills[0]} and {skills[1]}.\n- Hackathon finalist."
    elif lvl == "entry":
        head = f"Recent graduate (fresher). {self_line}."
        exp = f"Internship (6 months): worked with {skills[0]} and {skills[1]}.\nProjects:\n- Personal project using {skills[2]}."
    elif lvl == "mid":
        yrs = rng.choice([2, 3, 4])
        head = f"{yrs} years of experience. {self_line}."
        exp = f"Experience:\n- {rng.choice(COMPANIES)} ({yrs} years): shipped production work using {skills[0]}, {skills[1]} and {skills[2]}."
    else:
        yrs = rng.choice([5, 6, 7])
        head = f"{yrs} years of experience, led teams and projects. {self_line}."
        exp = f"Experience:\n- {rng.choice(COMPANIES)} (lead, {yrs} years): led a team; owned systems built with {skills[0]} and {skills[1]}."
    return (
        f"{name} {surname}\n{city_name}, India\n\n{head}\n{remote_line}\n\n"
        f"Skills: {', '.join(skills)}\n\n{exp}\n"
    )


QUERY_TEMPLATES = {
    "intern": ["{fam} internship in {city}", "{fam} intern roles, {city} or remote", "internship for a student in {fam}, {city}"],
    "entry": ["fresher {fam} jobs in {city}", "entry level {fam} role {city}", "{fam} job for a recent graduate, {city}"],
    "mid": ["{fam} role with 3 years experience in {city}", "mid level {fam} jobs {city}"],
    "senior": ["senior {fam} positions in {city}", "{fam} lead role, 6 years experience, {city}"],
}
FAMILY_QUERY_WORDS = {
    "backend": ["backend", "server side developer", "API developer"], "frontend": ["frontend", "React UI developer"],
    "fullstack": ["full stack", "MERN developer"], "data_analyst": ["data analyst", "business analytics"],
    "data_scientist": ["data science", "predictive modelling"], "ml_engineer": ["ML engineer", "deep learning engineer"],
    "llm_engineer": ["LLM / GenAI engineer", "AI agents and RAG"], "data_engineer": ["data engineering", "ETL pipelines"],
    "devops": ["DevOps", "cloud infrastructure"], "mobile": ["Android developer", "mobile app developer"],
    "qa": ["QA automation", "software testing"], "security": ["cyber security", "security analyst"],
    "designer": ["UI/UX designer", "product design"], "product_manager": ["product manager", "APM"],
}


def sample_target(jobs: list[dict]) -> dict:
    j = rng.choice(jobs)
    city = j["_city"] or rng.choice(list(CITIES))
    # if the job we built this person from is remote, they must accept remote (so a perfect match exists)
    open_remote = True if j["remote"] else rng.random() < 0.75
    return {"family": j["_family"], "level": j["_level"], "city": city, "open_to_remote": open_remote}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    jobs = make_jobs()
    cases = []
    for i in range(40):
        cand = sample_target(jobs)
        text = make_resume(cand)
        rel = {j["job_id"]: g for j in jobs if (g := grade(j, cand)) > 0}
        cases.append({"id": f"R{i:02d}", "kind": "resume", "text": text, "target": cand, "relevant": rel})
    for i in range(20):
        cand = sample_target(jobs)
        city_name = rng.choice(CITIES[cand["city"]]).split(",")[0]
        tpl = rng.choice(QUERY_TEMPLATES[cand["level"]])
        q = tpl.format(fam=rng.choice(FAMILY_QUERY_WORDS[cand["family"]]), city=city_name)
        if cand["open_to_remote"] and "remote" not in q:
            q += ", remote is fine"
        rel = {j["job_id"]: g for j in jobs if (g := grade(j, cand)) > 0}
        cases.append({"id": f"Q{i:02d}", "kind": "query", "text": q, "target": cand, "relevant": rel})

    public_jobs = [{k: v for k, v in j.items() if not k.startswith("_")} for j in jobs]
    (DATA / "sample_jobs.json").write_text(json.dumps(public_jobs, indent=1, ensure_ascii=False))
    (DATA / "eval_set.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))
    rdir = DATA / "sample_resumes"
    rdir.mkdir(exist_ok=True)
    for c in cases[:5]:
        (rdir / f"{c['id']}_{c['target']['family']}_{c['target']['level']}.txt").write_text(c["text"])
    n2 = sum(1 for c in cases for g in c["relevant"].values() if g == 2)
    print(f"wrote {len(jobs)} jobs, {len(cases)} test cases ({n2} grade-2 labels) to {DATA}")


if __name__ == "__main__":
    main()
