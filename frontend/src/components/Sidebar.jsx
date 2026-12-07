import { Toggle, inputClass } from "./ui";

const MIN = 3;
const MAX = 20;

// Left panel with the search settings (used by the "Match my resume" tab).
export default function Sidebar({ settings, setSettings, info }) {
  function set(name, value) {
    setSettings((old) => ({ ...old, [name]: value }));
  }
  const pct = ((settings.topK - MIN) / (MAX - MIN)) * 100;

  return (
    <aside className="shrink-0 border-b border-line bg-white px-6 py-8 md:sticky md:top-0 md:flex md:h-screen md:w-[300px] md:flex-col md:overflow-y-auto md:border-b-0 md:border-r">
      <div className="flex items-center gap-2.5">
        <img src="/favicon.svg" alt="" className="size-8" />
        <span className="text-lg font-bold">
          Hire<span className="text-brand">Match</span>
        </span>
      </div>

      <h2 className="mt-10 text-xs font-semibold uppercase tracking-wider text-muted">Settings</h2>

      <div className="mt-4 space-y-6">
        <label className="block">
          <span className="text-sm font-medium">Results</span>
          {/* the number sits above the slider's knob */}
          <span className="relative mt-1 block h-5 text-sm font-semibold text-brand">
            <span className="absolute -translate-x-1/2" style={{ left: `calc(${pct}% + ${8 - pct * 0.16}px)` }}>
              {settings.topK}
            </span>
          </span>
          <input
            type="range"
            min={MIN}
            max={MAX}
            value={settings.topK}
            onChange={(e) => set("topK", Number(e.target.value))}
            className="slider w-full"
            style={{ "--fill": `${pct}%` }}
          />
        </label>

        <Toggle
          checked={settings.rerank}
          onChange={(v) => set("rerank", v)}
          label="Cross-encoder re-ranking"
          help="More accurate, slower. Downloads a model on first use."
        />
        <Toggle
          checked={settings.explain}
          onChange={(v) => set("explain", v)}
          label="Explain each match"
          help="Writes a short 'why it fits' note per job. With an LLM this uses one API request per result (repeat searches are cached); without one, a template is used."
        />

        <label className="block">
          <span className="text-sm font-medium">Only jobs in (city)</span>
          <input
            value={settings.location}
            onChange={(e) => set("location", e.target.value)}
            placeholder="e.g. Bengaluru"
            className={`mt-2 ${inputClass}`}
          />
          <span className="mt-1 block text-xs text-muted">Remote jobs are always shown.</span>
        </label>

        <label className="flex items-center gap-3 text-[15px]">
          <input
            type="checkbox"
            checked={settings.remoteOnly}
            onChange={(e) => set("remoteOnly", e.target.checked)}
            className="size-4 accent-brand"
          />
          Remote only
        </label>
      </div>

      {info && (
        <div className="mt-10 rounded-xl bg-panel p-4 text-sm md:mt-auto">
          <p className="flex items-center gap-2 font-medium">
            <span className={`size-2 rounded-full ${info.llm_enabled ? "bg-emerald-500" : "bg-stone-400"}`} aria-hidden />
            {info.llm_enabled ? "AI on" : "AI off"}
          </p>
          <p className="mt-1 break-all text-xs text-muted">
            {info.llm_enabled ? info.llm_model : "not configured (rules fallback)"}
          </p>
        </div>
      )}
    </aside>
  );
}
