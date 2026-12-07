from hirematch.extract import LLMExtractor, RuleExtractor
from hirematch.geo import metro
from hirematch.llm import LLMClient, extract_json
from hirematch.schemas import Job, JobProfile, Level, coerce_level
from hirematch.skills import extract_skills_rules, normalize_skill, normalize_skills

from .conftest import FakeChatClient, text_msg


def test_skill_aliases_normalise():
    assert normalize_skill("ML") == "machine learning"
    assert normalize_skill("k8s") == "kubernetes"
    assert normalize_skill("ReactJS") == "react"
    assert normalize_skills(["JS", "javascript", "Node"]) == ["javascript", "node.js"]
    assert normalize_skill("Some New Tool") == "some new tool"  # unknown skills are kept


def test_rule_skill_extraction_handles_symbols_and_overlaps():
    skills = extract_skills_rules("Built apps in React Native and C++, deployed with CI/CD on k8s. Strong ML background.")
    assert "react native" in skills and "react" not in skills
    assert {"c++", "ci/cd", "kubernetes", "machine learning"} <= set(skills)
    # "go" and "excel" are only skills in the right context
    assert "go" not in extract_skills_rules("I like to go running and excel at teamwork")


def test_level_and_location_helpers():
    assert coerce_level("Mid-Senior level") == Level.mid
    assert coerce_level("Entry level") == Level.entry
    assert coerce_level("Internship") == Level.intern
    assert coerce_level("user") == Level.unknown
    assert metro("Gurgaon, Haryana") == metro("Noida") == "delhi ncr"
    assert metro("Bangalore") == "bengaluru"


def test_rule_job_extraction_splits_nice_to_have():
    job = Job(job_id="1", title="Junior Backend Developer", location="Remote (India)",
              description="Need Python, Django and SQL. 0-1 years.\nNice to have:\n- Docker\n- AWS")
    p = RuleExtractor().job(job)
    assert {"python", "django", "sql"} <= set(p.required_skills)
    assert set(p.nice_to_have_skills) == {"docker", "aws"}
    assert p.level == Level.entry and p.remote is True and p.location == ""


def test_rule_candidate_extraction():
    p = RuleExtractor().candidate("data analyst internship in Pune")
    assert p.level == Level.intern and p.preferred_locations == ["pune"] and p.target_roles == ["data analyst"]
    q = RuleExtractor().candidate("Rohan\nMumbai\n3 years of experience. Skills: SQL, Excel\nOnly looking for on-site roles in Mumbai.")
    assert q.level == Level.mid and q.open_to_remote is False


def test_extract_json_tolerates_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": 2} hope that helps') == {"a": 2}


def test_structured_output_retries_after_invalid_json(fake_settings):
    fake = FakeChatClient([
        text_msg("not json at all"),
        text_msg('{"role": "backend engineer", "required_skills": ["Python", "k8s"], "level": "Junior"}'),
    ])
    llm = LLMClient(fake_settings, client=fake)
    prof = llm.structured("sys", "user", JobProfile)
    assert prof.role == "backend engineer" and prof.level == Level.entry
    assert len(fake.calls) == 2
    # the second request shows the model its mistake
    assert "not valid" in fake.calls[1]["messages"][-1]["content"]


def test_llm_extractor_normalises_and_caches(fake_settings):
    fake = FakeChatClient([text_msg('{"role": "Backend Engineer", "required_skills": ["Python", "k8s"], '
                                    '"nice_to_have_skills": ["python", "AWS"], "level": "entry", "location": "Gurgaon"}')])
    ext = LLMExtractor(LLMClient(fake_settings, client=fake), cache_dir=fake_settings.cache_dir)
    job = Job(job_id="9", title="Backend Engineer", description="Python, Kubernetes. Bonus: AWS")
    p1 = ext.job(job)
    p2 = ext.job(job)  # served from cache: no second API call
    assert p1 == p2 and len(fake.calls) == 1
    assert p1.role == "backend engineer"
    assert p1.required_skills == ["python", "kubernetes"]
    assert p1.nice_to_have_skills == ["aws"]  # duplicate of a required skill removed
    assert p1.location == "gurugram"


def test_llm_extractor_falls_back_to_rules_on_failure(fake_settings):
    fake = FakeChatClient([text_msg("garbage")] * 3)
    ext = LLMExtractor(LLMClient(fake_settings, client=fake), cache_dir=fake_settings.cache_dir)
    p = ext.job(Job(job_id="1", title="Data Analyst", description="SQL and Excel required"))
    assert "sql" in p.required_skills  # rules took over
