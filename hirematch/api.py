"""REST API for HireMatch, built with FastAPI.

Run:   uvicorn hirematch.api:app --reload
Docs:  http://localhost:8000/docs  (interactive, generated from the code)

Endpoints
  GET    /api/info                              index size, models, whether an LLM is configured
  GET    /api/samples                           sample resumes to try
  POST   /api/resumes/parse                     PDF / text file -> plain text
  POST   /api/match                             resume text -> profile + ranked jobs
  GET    /api/jobs/{job_id}                     one job and its extracted facts
  GET    /api/eval                              evaluation table (results/eval_results.json)
  POST   /api/agent/sessions                    start a chat with the agent
  POST   /api/agent/sessions/{id}/resume        give the agent a resume
  POST   /api/agent/sessions/{id}/messages      send a message, get the reply and the tools it used
  DELETE /api/agent/sessions/{id}               end a chat

If the React site has been built (frontend/dist), it is served at / as well,
so in production one server runs everything.
"""
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .agent import JobAgent
from .config import ROOT, get_settings
from .extract import get_extractor
from .llm import LLMClient, get_llm
from .pipeline import Matcher
from .resume import read_resume_bytes
from .schemas import CandidateProfile, Job, JobProfile, MatchResult

log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024   # 5 MB is plenty for a resume
MAX_TEXT_CHARS = 50_000
SAMPLES_DIR = ROOT / "data" / "sample_resumes"
EVAL_JSON = ROOT / "results" / "eval_results.json"
SITE_DIR = ROOT / "frontend" / "dist"

ResumeFile = Annotated[UploadFile, File(description="A .pdf or .txt resume, max 5 MB")]


# ---------------------------------------------------------------- request / response models
class MatchRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS, description="Resume text, or what you're looking for")
    top_k: int = Field(8, ge=1, le=20)
    rerank: bool = Field(False, description="Cross-encoder re-ranking: more accurate, slower")
    explain: bool = Field(False, description="Write a 'why it fits' note per job (one LLM request each)")
    location: str | None = Field(None, max_length=100, description="Only jobs in this city (remote jobs always kept)")
    remote_only: bool = False

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty")
        return v


class MatchResponse(BaseModel):
    profile: CandidateProfile
    results: list[MatchResult]


class InfoResponse(BaseModel):
    jobs: int
    embedder: str
    extractor: str
    llm_enabled: bool
    llm_model: str | None


class Sample(BaseModel):
    name: str
    text: str


class ParsedResume(BaseModel):
    filename: str
    text: str


class JobDetails(BaseModel):
    job: Job
    profile: JobProfile


class EvalRow(BaseModel):
    system: str
    recall5: float
    mrr10: float
    ndcg10: float
    n: int


class EvalResponse(BaseModel):
    rows: list[EvalRow]
    weights: dict[str, float]


class SessionCreated(BaseModel):
    session_id: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ToolCallOut(BaseModel):
    name: str
    arguments: dict
    result_preview: str


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCallOut]


class ResumeLoaded(BaseModel):
    profile: CandidateProfile


# ---------------------------------------------------------------- agent sessions
@dataclass
class _Session:
    agent: JobAgent
    lock: threading.Lock = field(default_factory=threading.Lock)  # one message at a time per chat
    last_used: float = field(default_factory=time.monotonic)


class AgentSessions:
    """Chat agents kept in memory, one per open chat.

    Each agent holds its own conversation history. The oldest chats are dropped
    when there are too many, and idle ones expire, so memory stays bounded.
    """

    def __init__(self, max_sessions: int = 200, ttl_seconds: float = 2 * 3600):
        self.max_sessions = max_sessions
        self.ttl = ttl_seconds
        self._items: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()

    def create(self, agent: JobAgent) -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self._expire()
            self._items[sid] = _Session(agent)
            while len(self._items) > self.max_sessions:
                self._items.popitem(last=False)
        return sid

    def get(self, sid: str) -> _Session:
        with self._lock:
            self._expire()
            s = self._items.get(sid)
            if s is None:
                raise HTTPException(404, "Chat not found or expired. Start a new one.")
            s.last_used = time.monotonic()
            self._items.move_to_end(sid)
            return s

    def delete(self, sid: str) -> None:
        with self._lock:
            self._items.pop(sid, None)

    def _expire(self) -> None:
        cutoff = time.monotonic() - self.ttl
        for sid in [k for k, s in self._items.items() if s.last_used < cutoff]:
            del self._items[sid]


# ---------------------------------------------------------------- helpers
async def _read_upload(file: UploadFile) -> str:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB).")
    name = file.filename or "resume.txt"
    if not name.lower().endswith((".pdf", ".txt")):
        raise HTTPException(415, "Only .pdf and .txt files are supported.")
    try:
        text = read_resume_bytes(data, name)
    except Exception as e:  # noqa: BLE001 - broken / encrypted PDFs raise many different types
        raise HTTPException(400, f"Couldn't read {name}: {e}") from e
    if not text:
        raise HTTPException(422, "No text found in this file (it may be a scanned image). Paste the text instead.")
    return text[:MAX_TEXT_CHARS]


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [o.strip() for o in raw.split(",") if o.strip()]


# ---------------------------------------------------------------- app
@dataclass
class _AppState:
    matcher: Matcher | None = None
    llm: LLMClient | None = None
    load_error: str | None = None   # set if the index couldn't be loaded at startup


def create_app(matcher: Matcher | None = None, llm: LLMClient | None = None, serve_site: bool = True) -> FastAPI:
    """Build the API. Tests pass their own matcher / fake LLM; normally the index is loaded at startup."""

    state = _AppState(matcher=matcher, llm=llm if llm is not None else (matcher.llm if matcher is not None else None))
    sessions = AgentSessions()
    rerank_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state.matcher is None:
            settings = get_settings()
            state.llm = get_llm(settings)
            try:
                state.matcher = Matcher.load(settings.index_dir, extractor=get_extractor("auto", llm=state.llm),
                                             llm=state.llm)
                log.info("loaded %d jobs", len(state.matcher.jobs))
            except FileNotFoundError as e:
                state.load_error = str(e)
                log.error("%s", e)
        yield

    app = FastAPI(title="HireMatch API", version="1.0",
                  description="Upload a resume, get ranked jobs with reasons, or chat with a job-search agent.",
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=_cors_origins(), allow_methods=["*"], allow_headers=["*"])

    def get_matcher() -> Matcher:
        if state.matcher is None:
            raise HTTPException(503, state.load_error or "Index not loaded. Run: python -m hirematch build")
        return state.matcher

    MatcherDep = Annotated[Matcher, Depends(get_matcher)]  # endpoints that need the index ask for this

    # ------------------------------------------------------------ general
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok" if state.matcher is not None else "no_index"}

    @app.get("/api/info", response_model=InfoResponse)
    def info(m: MatcherDep):
        return InfoResponse(jobs=len(m.jobs), embedder=m.embedder.name, extractor=m.extractor.name,
                            llm_enabled=state.llm is not None,
                            llm_model=state.llm.model if state.llm is not None else None)

    @app.get("/api/samples", response_model=list[Sample])
    def samples():
        return [Sample(name=p.stem, text=p.read_text()) for p in sorted(SAMPLES_DIR.glob("*.txt"))]

    @app.post("/api/resumes/parse", response_model=ParsedResume)
    async def parse_resume(file: ResumeFile):
        return ParsedResume(filename=file.filename or "", text=await _read_upload(file))

    # ------------------------------------------------------------ matching
    # Plain `def` (not async): FastAPI runs these in a thread pool, so slow work
    # (embeddings, LLM calls) doesn't block other requests.
    @app.post("/api/match", response_model=MatchResponse)
    def match(req: MatchRequest, m: MatcherDep):
        if req.rerank and m.reranker is None:
            with rerank_lock:  # load the cross-encoder once, on first use
                if m.reranker is None:
                    from .rerank import get_reranker

                    m.reranker = get_reranker()
        profile = m.profile(req.text)
        results = m.match(req.text, profile=profile, top_k=req.top_k, rerank=req.rerank, explain=req.explain,
                          location=(req.location or "").strip() or None, remote_only=req.remote_only)
        return MatchResponse(profile=profile, results=results)

    @app.get("/api/jobs/{job_id}", response_model=JobDetails)
    def job_details(job_id: str, m: MatcherDep):
        hit = m.get_job(job_id)
        if hit is None:
            raise HTTPException(404, f"No job with id {job_id}")
        return JobDetails(job=hit[0], profile=hit[1])

    @app.get("/api/eval", response_model=EvalResponse)
    def evaluation(m: MatcherDep):
        rows = []
        if EVAL_JSON.exists():
            data = json.loads(EVAL_JSON.read_text())
            rows = [EvalRow(system=name, **vals) for name, vals in data.items()]
        return EvalResponse(rows=rows, weights={k: round(v, 3) for k, v in asdict(m.weights).items()})

    # ------------------------------------------------------------ agent
    def require_llm() -> LLMClient:
        if state.llm is None:
            raise HTTPException(503, "The agent needs an LLM. Copy .env.example to .env, add an API key, and restart.")
        return state.llm

    LLMDep = Annotated[LLMClient, Depends(require_llm)]

    @app.post("/api/agent/sessions", response_model=SessionCreated, status_code=201)
    def new_session(m: MatcherDep, llm: LLMDep):
        return SessionCreated(session_id=sessions.create(JobAgent(m, llm)))

    @app.post("/api/agent/sessions/{session_id}/resume", response_model=ResumeLoaded)
    async def agent_resume(session_id: str, file: ResumeFile):
        s = sessions.get(session_id)
        text = await _read_upload(file)

        # Reading the resume may call the LLM: do it in a worker thread, not on the event loop.
        def load():
            with s.lock:
                return s.agent.load_resume(text)

        return ResumeLoaded(profile=await run_in_threadpool(load))

    @app.post("/api/agent/sessions/{session_id}/messages", response_model=ChatResponse)
    def agent_message(session_id: str, req: ChatRequest):
        s = sessions.get(session_id)
        with s.lock:
            reply = s.agent.ask(req.message)
        return ChatResponse(reply=reply.text,
                            tool_calls=[ToolCallOut(name=c.name, arguments=c.arguments, result_preview=c.result_preview)
                                        for c in reply.tool_calls])

    @app.delete("/api/agent/sessions/{session_id}", status_code=204)
    def end_session(session_id: str):
        sessions.delete(session_id)

    # ------------------------------------------------------------ website
    if serve_site and SITE_DIR.is_dir():
        app.mount("/", StaticFiles(directory=SITE_DIR, html=True), name="site")

    return app


app = create_app()
