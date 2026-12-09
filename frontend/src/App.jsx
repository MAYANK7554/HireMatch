import { useEffect, useState } from "react";
import { api, retryServer, useServerStatus } from "./api";
import MatchPage from "./components/MatchPage";
import AgentChat from "./components/AgentChat";
import EvalPage from "./components/EvalPage";
import Sidebar from "./components/Sidebar";
import { Alert } from "./components/ui";

const TABS = [
  { id: "match", label: "Match my resume", icon: "📄" },
  { id: "agent", label: "Ask the agent", icon: "💬" },
  { id: "eval", label: "How good is it?", icon: "📊" },
];

const DEFAULT_SETTINGS = { topK: 8, rerank: false, explain: false, location: "", remoteOnly: false };

export default function App() {
  const [tab, setTab] = useState("match");
  const [info, setInfo] = useState(null);
  const [error, setError] = useState("");
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);

  useEffect(() => {
    api.info().then((i) => {
      setInfo(i);
      setError("");
    }).catch((e) => setError(e.message));
  }, []);

  return (
    <div className="min-h-screen bg-[#f7f6f3] md:flex">
      <Sidebar settings={settings} setSettings={setSettings} info={info} />

      <main className="relative min-w-0 flex-1">
        {/* soft red glow behind the title */}
        <div className="pointer-events-none absolute inset-x-0 top-0 h-80 bg-gradient-to-b from-red-100/70 via-orange-50/40 to-transparent" />

        <div className="relative px-5 pb-16 pt-10 md:px-16 md:pt-16">
          <h1 className="text-5xl font-bold tracking-tight">
            Hire<span className="text-brand">Match</span>
          </h1>
          <p className="mt-2 text-lg text-muted">
            Upload a resume, get the jobs that fit you best, ranked, with a reason for each.
          </p>

          <nav className="mt-8 flex gap-6 overflow-x-auto border-b border-line" role="tablist">
            {TABS.map((t) => (
              <button
                key={t.id}
                role="tab"
                aria-selected={tab === t.id}
                onClick={() => setTab(t.id)}
                className={`-mb-px flex items-center gap-2 whitespace-nowrap border-b-2 pb-3 text-[15px] font-medium transition-colors ${
                  tab === t.id ? "border-brand text-brand" : "border-transparent text-ink/70 hover:text-brand"
                }`}
              >
                <span aria-hidden>{t.icon}</span>
                {t.label}
              </button>
            ))}
          </nav>

          <div className="mt-8">
            <ServerStatus />
            {error && (
              <div className="mb-6">
                <Alert>{error}</Alert>
              </div>
            )}
            {/* Pages are hidden, not removed, so results and chat survive switching tabs. */}
            <div hidden={tab !== "match"}>
              <MatchPage settings={settings} />
            </div>
            <div hidden={tab !== "agent"}>
              <AgentChat llmEnabled={info?.llm_enabled} />
            </div>
            <div hidden={tab !== "eval"}>
              <EvalPage active={tab === "eval"} />
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

// Shown while the free server is waking up, so a slow first load doesn't look broken.
function ServerStatus() {
  const { status, since } = useServerStatus();
  const [, tick] = useState(0);
  useEffect(() => {
    if (status !== "waking") return;
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [status]);

  if (status === "waking") {
    const secs = Math.round((Date.now() - since) / 1000);
    return (
      <div className="mb-6">
        <Alert kind="info">
          <span className="flex items-center gap-3">
            <span className="size-4 shrink-0 animate-spin rounded-full border-2 border-sky-700 border-t-transparent" aria-hidden />
            <span>
              <b>Starting up the server…</b> It sleeps when nobody is using it, so the first visit takes about a
              minute ({secs} s so far). You can add your resume meanwhile; your search will run as soon as it's ready.
            </span>
          </span>
        </Alert>
      </div>
    );
  }
  if (status === "down") {
    return (
      <div className="mb-6">
        <Alert>
          The server isn't responding right now.{" "}
          <button type="button" onClick={() => retryServer().then(() => window.location.reload())} className="font-semibold underline">
            Try again
          </button>
        </Alert>
      </div>
    );
  }
  return null;
}
