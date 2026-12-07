"""Command line: python -m hirematch <command>

  build   Build the search index from the sample jobs or a CSV
  match   Rank jobs for a resume (PDF or .txt)
  search  Free-text job search
  tune    Tune the scoring weights on the test set (saves weights.json)
  eval    Print the comparison table (BM25 vs embeddings vs hybrid vs full)
  chat    Talk to the job-search agent (needs an LLM)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import ROOT, get_settings


def _matcher(args, with_reranker: bool = False):
    from .extract import get_extractor
    from .llm import get_llm
    from .pipeline import Matcher

    s = get_settings()
    llm = get_llm(s)
    extractor = get_extractor(getattr(args, "extractor", "auto"), llm=llm)
    reranker = None
    if with_reranker:
        from .rerank import get_reranker

        reranker = get_reranker()
    return Matcher.load(s.index_dir, extractor=extractor, llm=llm, reranker=reranker)


def _print_results(results) -> None:
    if not results:
        print("No jobs found.")
        return
    for i, r in enumerate(results, 1):
        f = r.features
        where = "Remote" if r.profile.remote else r.job.location
        print(f"\n{i}. {r.job.title} - {r.job.company} ({where})  [{r.job.job_id}]  score {r.score * 100:.0f}/100")
        print(f"   meaning {f.semantic:.2f} · role {f.role:.2f} · skills {f.skills:.2f} · location {f.location:.2f} · level {f.experience:.2f}"
              + (f" · rerank {f.rerank:.2f}" if f.rerank is not None else ""))
        if r.explanation:
            print(f"   {r.explanation}")


def cmd_build(args) -> None:
    from .data import load_jobs
    from .embeddings import get_embedder
    from .extract import get_extractor
    from .pipeline import Matcher

    s = get_settings()
    jobs = load_jobs(args.csv, limit=args.limit)
    extractor = get_extractor(args.extractor)
    embedder = get_embedder(args.embedder)
    print(f"Building index: {len(jobs)} jobs · extractor={extractor.name} · embeddings={embedder.name}")

    def progress(done, total):
        if done == total or done % max(1, total // 20) == 0:
            print(f"  extracted {done}/{total}", flush=True)

    m = Matcher.build(jobs, extractor, embedder, workers=args.workers, progress=progress)
    m.save(s.index_dir)
    print(f"Saved index to {s.index_dir}")


def cmd_match(args) -> None:
    from .resume import read_resume

    m = _matcher(args, with_reranker=args.rerank)
    text = read_resume(args.resume)
    profile = m.profile(text)
    print("Extracted profile:")
    print(json.dumps(profile.model_dump(mode="json"), indent=2))
    res = m.match(text, profile=profile, top_k=args.top_k, rerank=args.rerank, explain=not args.no_explain,
                  location=args.location, remote_only=args.remote_only)
    _print_results(res)


def cmd_search(args) -> None:
    m = _matcher(args, with_reranker=args.rerank)
    res = m.match(args.query, top_k=args.top_k, rerank=args.rerank, explain=not args.no_explain,
                  location=args.location, remote_only=args.remote_only, level=args.level)
    _print_results(res)


def cmd_tune(args) -> None:
    from .evaluate import candidate_profiles, load_cases, tune_weights

    s = get_settings()
    m = _matcher(args)
    cases = load_cases()
    w, tune_s, test_s = tune_weights(m, cases, candidate_profiles(m, cases), step=args.step)
    w = w.normalised()
    w.save(s.index_dir / "weights.json")
    print(f"Best weights: semantic={w.semantic:.2f} role={w.role:.2f} skills={w.skills:.2f} location={w.location:.2f} experience={w.experience:.2f}")
    print(f"  tuning half:   nDCG@10={tune_s.ndcg10:.3f}  MRR@10={tune_s.mrr10:.3f}  Recall@5={tune_s.recall5:.3f}")
    print(f"  held-out half: nDCG@10={test_s.ndcg10:.3f}  MRR@10={test_s.mrr10:.3f}  Recall@5={test_s.recall5:.3f}")
    print(f"Saved to {s.index_dir / 'weights.json'}")


def cmd_eval(args) -> None:
    from .evaluate import full_report, load_cases
    from .scoring import Weights

    s = get_settings()
    m = _matcher(args, with_reranker=args.rerank)
    tuned = Weights.load(s.index_dir / "weights.json") if (s.index_dir / "weights.json").exists() else None
    report, data = full_report(m, load_cases(), tuned=tuned, with_rerank=args.rerank)
    print(report)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "eval_results.md").write_text(report + "\n")
    (out / "eval_results.json").write_text(json.dumps(data, indent=2))
    print(f"\nSaved to {out / 'eval_results.md'}")


def cmd_chat(args) -> None:
    from .agent import JobAgent
    from .llm import LLMClient

    m = _matcher(args)
    agent = JobAgent(m, LLMClient())
    if args.resume:
        from .resume import read_resume

        p = agent.load_resume(read_resume(args.resume))
        print(f"Loaded resume: {', '.join(p.skills[:8])} ...")
    print("Ask about jobs (Ctrl+C to quit). Try: 'find remote python internships' or 'best jobs for my resume'")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        reply = agent.ask(q)
        for tc in reply.tool_calls:
            print(f"  [tool] {tc.name}({json.dumps(tc.arguments)})")
        print(f"agent> {reply.text}")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="hirematch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build the search index")
    b.add_argument("--csv", help="job postings CSV (e.g. from Kaggle). Default: bundled sample jobs")
    b.add_argument("--limit", type=int, help="use at most N jobs (random sample)")
    b.add_argument("--extractor", choices=["auto", "llm", "rules"], default="auto")
    b.add_argument("--embedder", choices=["auto", "st", "lsa"], default="auto")
    b.add_argument("--workers", type=int, default=4, help="parallel LLM calls while extracting")
    b.set_defaults(func=cmd_build)

    for name, fn in (("match", cmd_match), ("search", cmd_search)):
        c = sub.add_parser(name, help=f"{name} jobs")
        if name == "match":
            c.add_argument("resume", help="resume file (.pdf or .txt)")
        else:
            c.add_argument("query", help='e.g. "remote python backend internship"')
            c.add_argument("--level", choices=["intern", "entry", "mid", "senior", "lead"])
        c.add_argument("--top-k", type=int, default=10)
        c.add_argument("--rerank", action="store_true", help="re-rank top 20 with a cross-encoder")
        c.add_argument("--no-explain", action="store_true")
        c.add_argument("--location")
        c.add_argument("--remote-only", action="store_true")
        c.add_argument("--extractor", choices=["auto", "llm", "rules"], default="auto")
        c.set_defaults(func=fn)

    t = sub.add_parser("tune", help="tune scoring weights on the test set")
    t.add_argument("--step", type=float, default=0.05, help="grid step for the weights (smaller = slower)")
    t.add_argument("--extractor", choices=["auto", "llm", "rules"], default="auto")
    t.set_defaults(func=cmd_tune)

    e = sub.add_parser("eval", help="compare system versions on the test set")
    e.add_argument("--rerank", action="store_true")
    e.add_argument("--extractor", choices=["auto", "llm", "rules"], default="auto")
    e.set_defaults(func=cmd_eval)

    ch = sub.add_parser("chat", help="talk to the job-search agent (needs an LLM)")
    ch.add_argument("--resume")
    ch.add_argument("--extractor", choices=["auto", "llm", "rules"], default="auto")
    ch.set_defaults(func=cmd_chat)

    args = p.parse_args(argv)
    from .llm import LLMError

    try:
        args.func(args)
    except (FileNotFoundError, LLMError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
