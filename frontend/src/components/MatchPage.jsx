import { useEffect, useRef, useState } from "react";
import { api, useServerStatus } from "../api";
import JobCard from "./JobCard";
import { Alert, Card, Expander, FileUpload, inputClass } from "./ui";

export default function MatchPage({ settings }) {
  const [text, setText] = useState("");
  const [fileName, setFileName] = useState("");
  const [samples, setSamples] = useState([]);
  const [sample, setSample] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [warning, setWarning] = useState("");
  const [result, setResult] = useState(null); // { profile, results }
  const resultsRef = useRef(null);
  const { status: server } = useServerStatus();

  useEffect(() => {
    api.samples().then(setSamples).catch(() => setSamples([]));
  }, []);

  async function handleFile(file) {
    setError("");
    setWarning("");
    try {
      const parsed = await api.parseResume(file);
      setText(parsed.text);
      setFileName(file.name);
    } catch (e) {
      // 422 = file was read but had no text (e.g. a scanned image)
      if (e.status === 422) setWarning(e.message);
      else setError(e.message);
    }
  }

  function pickSample(name) {
    setSample(name);
    const s = samples.find((x) => x.name === name);
    if (s) {
      setText(s.text);
      setFileName("");
    }
  }

  async function findJobs() {
    setLoading(true);
    setError("");
    try {
      const data = await api.match({
        text,
        top_k: settings.topK,
        rerank: settings.rerank,
        explain: settings.explain,
        location: settings.location || null,
        remote_only: settings.remoteOnly,
      });
      setResult(data);
      // On phones the results are below the form: scroll to them.
      if (window.matchMedia("(max-width: 1023px)").matches) {
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid gap-8 lg:grid-cols-5">
      {/* ------------------------------------------------ input */}
      <Card className="space-y-5 self-start p-5 lg:sticky lg:top-6 lg:col-span-2">
        <FileUpload label="Upload your resume" fileName={fileName} onFile={handleFile} />
        {warning && <Alert kind="warning">{warning}</Alert>}

        <label className="block">
          <span className="text-sm font-medium">...or try a sample resume</span>
          <select value={sample} onChange={(e) => pickSample(e.target.value)} className={`mt-2 ${inputClass}`}>
            <option value="">-</option>
            {samples.map((s) => (
              <option key={s.name} value={s.name}>
                {s.name}.txt
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="text-sm font-medium">...or paste text / type what you want</span>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={8}
            placeholder="e.g. fresher looking for python backend jobs in Pune, open to remote"
            className={`mt-2 leading-relaxed ${inputClass}`}
          />
        </label>

        <button
          type="button"
          onClick={findJobs}
          disabled={!text.trim() || loading}
          className="w-full rounded-lg bg-brand px-4 py-3 text-[15px] font-semibold text-white shadow-sm shadow-red-200 transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-stone-200 disabled:text-stone-400 disabled:shadow-none"
        >
          {loading ? "Finding jobs..." : "Find jobs →"}
        </button>
      </Card>

      {/* ------------------------------------------------ results */}
      <section ref={resultsRef} className="scroll-mt-4 space-y-4 lg:col-span-3" aria-live="polite" aria-busy={loading}>
        {error && <Alert>{error}</Alert>}
        {loading && (
          <Spinner
            text={server === "ready" ? "Reading your resume, searching and ranking..." : "Waiting for the server to start, then searching..."}
          />
        )}
        {!result && !loading && <EmptyState />}
        {result && !loading && (
          <>
            <Expander title="What we understood from your resume">
              <ProfileSummary profile={result.profile} />
            </Expander>
            <p className="pt-2 text-sm text-muted">{result.results.length} matches, best first</p>
            {result.results.length === 0 ? (
              <Alert kind="info">No jobs found. Try removing filters.</Alert>
            ) : (
              result.results.map((r, i) => <JobCard key={r.job.job_id} rank={i + 1} result={r} />)
            )}
          </>
        )}
      </section>
    </div>
  );
}

function ProfileSummary({ profile }) {
  const facts = [
    ["Looking for", profile.target_roles.join(", ")],
    ["Level", profile.level !== "unknown" ? profile.level : ""],
    ["Experience", profile.years_experience != null ? `${profile.years_experience} years` : ""],
    ["Locations", profile.preferred_locations.join(", ")],
    ["Remote", profile.open_to_remote ? "Open to remote" : "Not remote"],
  ].filter(([, value]) => value);
  return (
    <div className="space-y-3 text-sm">
      <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1">
        {facts.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-muted">{label}</dt>
            <dd className="capitalize">{value}</dd>
          </div>
        ))}
      </dl>
      {profile.skills.length > 0 && (
        <ul className="flex flex-wrap gap-1.5" aria-label="Skills found">
          {profile.skills.map((s) => (
            <li key={s} className="rounded-full bg-panel px-2.5 py-0.5 text-xs ring-1 ring-line">
              {s}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function EmptyState() {
  const steps = [
    ["1", "Add your resume", "Upload a PDF, pick a sample, or just type what you want."],
    ["2", "We read and rank", "Skills, level and location are pulled out, then every job is searched and scored."],
    ["3", "See why each fits", "A match score, five signal bars, and the skills you have or miss."],
  ];
  return (
    <Card className="p-8">
      <p className="text-lg font-semibold">Your matches will show up here</p>
      <ol className="mt-6 space-y-5">
        {steps.map(([n, title, text]) => (
          <li key={n} className="flex gap-4">
            <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-red-50 text-sm font-semibold text-brand ring-1 ring-red-200">
              {n}
            </span>
            <span>
              <span className="block font-medium">{title}</span>
              <span className="block text-sm text-muted">{text}</span>
            </span>
          </li>
        ))}
      </ol>
    </Card>
  );
}

export function Spinner({ text }) {
  return (
    <p className="flex items-center gap-3 text-[15px]">
      <span className="size-5 animate-spin rounded-full border-2 border-brand border-t-transparent" aria-hidden />
      {text}
    </p>
  );
}
