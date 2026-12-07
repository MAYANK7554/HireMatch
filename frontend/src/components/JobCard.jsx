import { Card, Expander } from "./ui";

// The 5 ranking signals the backend computes (hirematch/scoring.py), each 0..1.
const SIGNALS = [
  ["semantic", "Meaning"],
  ["role", "Role"],
  ["skills", "Skills"],
  ["location", "Location"],
  ["experience", "Level"],
];

// How the score out of 100 is labelled. Always shown as words too, not colour alone.
function fitBand(score) {
  if (score >= 75) return { label: "Great fit", badge: "bg-emerald-50 text-emerald-800 ring-emerald-200", edge: "bg-emerald-500" };
  if (score >= 50) return { label: "Good fit", badge: "bg-amber-50 text-amber-800 ring-amber-200", edge: "bg-amber-400" };
  return { label: "Partial fit", badge: "bg-stone-100 text-stone-600 ring-stone-200", edge: "bg-stone-300" };
}

export default function JobCard({ rank, result }) {
  const { job, profile, features, score, explanation, matched_skills, missing_skills } = result;
  const where = profile.remote ? "Remote" : job.location || "—";
  const signals = features.rerank != null ? [...SIGNALS, ["rerank", "Re-rank"]] : SIGNALS;
  const pct = Math.round(score * 100);
  const band = fitBand(pct);

  return (
    <Card className="relative overflow-hidden transition-shadow hover:shadow-md">
      <span className={`absolute inset-y-0 left-0 w-1 ${band.edge}`} aria-hidden />
      <article className="space-y-4 p-5 pl-6">
        <div className="flex items-start justify-between gap-4">
          <div className="min-w-0">
            <h3 className="text-lg font-semibold leading-snug">
              <span className="text-muted">{rank}.</span> {job.title}
            </h3>
            <p className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-muted">
              {job.company && <span className="font-medium text-ink/80">{job.company}</span>}
              <span aria-hidden>·</span>
              <span>📍 {where}</span>
              <span aria-hidden>·</span>
              <span className="capitalize">{profile.level} level</span>
            </p>
          </div>
          <div className="shrink-0 text-right">
            <p className="text-xs text-muted">Match</p>
            <p className="text-4xl font-semibold leading-tight tabular-nums">{pct}</p>
            <span className={`mt-1 inline-block rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${band.badge}`}>
              {band.label}
            </span>
          </div>
        </div>

        {explanation && (
          <p className="rounded-lg bg-[#faf9f7] px-4 py-3 text-[15px] leading-relaxed">💡 {explanation}</p>
        )}

        {(matched_skills.length > 0 || missing_skills.length > 0) && (
          <ul className="flex flex-wrap gap-1.5" aria-label="Skills">
            {matched_skills.map((s) => (
              <li key={s} className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs text-emerald-800 ring-1 ring-emerald-200">
                ✓ {s}
              </li>
            ))}
            {missing_skills.map((s) => (
              <li key={s} className="rounded-full bg-red-50 px-2.5 py-0.5 text-xs text-red-800 ring-1 ring-red-200">
                ✗ {s}
              </li>
            ))}
          </ul>
        )}

        <div className="grid grid-cols-3 gap-x-3 gap-y-3 sm:grid-cols-5">
          {signals.map(([key, label]) => (
            <ScoreBar key={key} label={label} value={features[key]} />
          ))}
        </div>

        {job.url && (
          <a
            href={job.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-sm font-medium text-brand hover:underline"
          >
            View original posting ↗
          </a>
        )}

        <Expander title="Job post">
          <pre className="whitespace-pre-wrap font-mono text-[13px] leading-relaxed">{job.description}</pre>
        </Expander>
      </article>
    </Card>
  );
}

// Label + value above a thin bar, like st.progress(value, text="Meaning 0.91").
function ScoreBar({ label, value }) {
  const v = Math.min(Math.max(value ?? 0, 0), 1);
  return (
    <div>
      <p className="flex justify-between whitespace-nowrap text-[13px]">
        <span className="text-muted">{label}</span>
        <span className="tabular-nums">{v.toFixed(2)}</span>
      </p>
      <div
        className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-red-100"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={Number(v.toFixed(2))}
      >
        <div className="h-full rounded-full bg-brand" style={{ width: `${v * 100}%` }} />
      </div>
    </div>
  );
}
