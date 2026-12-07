from hirematch.evaluate import load_cases, mrr_at, ndcg_at, recall_at, tune_weights, candidate_profiles
from hirematch.pipeline import Matcher
from hirematch.retrieve import tokenize
from hirematch.schemas import CandidateProfile, JobProfile, Level
from hirematch.scoring import experience_score, location_score, role_score, skill_score


def test_tokenizer_adds_canonical_skills():
    toks = tokenize("Experience with k8s and ReactJS")
    assert "skill:kubernetes" in toks and "skill:react" in toks


def test_skill_score_balances_coverage_and_precision():
    job = JobProfile(role="frontend engineer", required_skills=["react", "javascript", "css", "html"])
    narrow = CandidateProfile(skills=["react"])
    s, matched, missing = skill_score(narrow, job)
    assert matched == ["react"] and set(missing) == {"javascript", "css", "html"}
    assert 0.6 < s < 0.7  # 0.5 * 1/4 coverage + 0.5 * 1/1 precision
    assert skill_score(CandidateProfile(), job)[0] == 0.5  # no skills known: neutral


def test_location_and_level_scores():
    cand = CandidateProfile(preferred_locations=["noida"], open_to_remote=False, level=Level.entry)
    assert location_score(cand, JobProfile(role="x", location="gurugram", remote=False)) == 1.0  # same metro
    assert location_score(cand, JobProfile(role="x", location="pune", remote=False)) == 0.0
    assert location_score(cand, JobProfile(role="x", remote=True)) == 0.0  # refuses remote
    assert experience_score(cand, JobProfile(role="x", level=Level.entry)) == 1.0
    assert experience_score(cand, JobProfile(role="x", level=Level.mid)) == 0.4
    assert experience_score(cand, JobProfile(role="x", level=Level.senior)) == 0.0


def test_role_score_uses_canonical_names():
    cand = CandidateProfile(target_roles=["Back-end developer"])
    assert role_score(cand, JobProfile(role="backend engineer")) == 1.0
    assert role_score(cand, JobProfile(role="data analyst")) == 0.0
    assert role_score(CandidateProfile(), JobProfile(role="data analyst")) == 0.5


def test_metrics():
    rel = {"a": 2, "b": 1, "c": 2}
    assert recall_at(["a", "x", "c"], rel, k=5) == 1.0
    assert mrr_at(["x", "b", "a"], rel) == 1 / 3
    assert abs(ndcg_at(["a", "c", "b"], rel) - 1.0) < 1e-9
    assert ndcg_at(["x", "y"], rel) == 0.0


def test_match_returns_sensible_results(matcher):
    res = matcher.match("Fresher. I build server-side APIs with Python, Django and SQL. Based in Pune.", top_k=5)
    assert len(res) == 5
    assert res[0].score >= res[-1].score
    assert any("backend" in r.profile.role for r in res[:3])


def test_filters(matcher):
    res = matcher.search("python developer", top_k=10, remote_only=True)
    assert res and all(r.profile.remote for r in res)
    res = matcher.search("python developer", top_k=10, location="Gurgaon")
    assert res and all(r.profile.remote or r.profile.location in ("gurugram", "noida", "delhi") for r in res)
    res = matcher.search("python developer", top_k=10, level="intern")
    assert res and all(r.profile.level in (Level.intern, Level.unknown) for r in res)


def test_explanations_use_template_without_llm(matcher):
    res = matcher.match("Data analyst intern, SQL and Excel, Mumbai", top_k=2, explain=True)
    assert all(r.explanation for r in res)


def test_save_load_roundtrip(matcher, tmp_path):
    matcher.save(tmp_path)
    m2 = Matcher.load(tmp_path)
    q = "senior devops engineer kubernetes terraform aws"
    assert [r.job.job_id for r in matcher.match(q, top_k=5)] == [r.job.job_id for r in m2.match(q, top_k=5)]


def test_full_system_beats_keyword_search_on_held_out_cases(matcher):
    from hirematch.evaluate import run_mode

    cases = load_cases()
    profiles = candidate_profiles(matcher, cases)
    w, _, test_scores = tune_weights(matcher, cases, profiles, step=0.1)
    odd = list(range(1, len(cases), 2))
    bm25 = run_mode(matcher, [cases[i] for i in odd], [profiles[i] for i in odd], "bm25")
    assert test_scores.ndcg10 > bm25.ndcg10 + 0.1
    assert abs(sum(w.normalised().as_list()) - 1) < 1e-9
