import { useEffect, useState } from "react";
import { api } from "../api";
import { Alert, Card } from "./ui";

const METRICS = [
  ["recall5", "Recall@5"],
  ["mrr10", "MRR@10"],
  ["ndcg10", "nDCG@10"],
];

// Signal names as shown on the job cards.
const NAMES = { semantic: "meaning", experience: "level" };

// Loads the numbers the first time the tab is opened.
export default function EvalPage({ active }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (active && !data) api.evaluation().then(setData).catch((e) => setError(e.message));
  }, [active, data]);

  if (error) return <Alert>{error}</Alert>;
  if (!data) return null;

  return (
    <div className="max-w-3xl space-y-4 text-[15px] leading-relaxed">
      <p>
        Each version of the system is scored on labelled test resumes. <strong>Recall@5</strong>: share of perfect
        matches in the top 5. <strong>MRR@10</strong>: how high the first perfect match ranks.{" "}
        <strong>nDCG@10</strong>: overall quality of the top 10.
      </p>

      {data.rows.length === 0 ? (
        <Alert kind="info">
          Run <code>python -m hirematch tune</code> then <code>python -m hirematch eval</code> to fill this in.
        </Alert>
      ) : (
        <>
          <Headline rows={data.rows} />
          <p>
            Evaluated on {data.rows[0].n} held-out test cases (odd-numbered cases; weights were tuned on the even
            ones).
          </p>
          <p className="text-sm text-muted">
            Accuracy needs right answers to check against, so it is measured on a labelled test set built from sample
            jobs. The real Naukri jobs you search have no labels; the same ranking and tuned weights are used on them.
          </p>
          <Card className="overflow-x-auto">
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className="border-b border-line px-4 py-3 text-left font-semibold">System</th>
                  {METRICS.map(([key, label]) => (
                    <th key={key} className="border-b border-line px-4 py-3 text-left font-semibold">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.rows.map((row, i) => {
                  const last = i === data.rows.length - 1; // the full, tuned system
                  return (
                    <tr key={row.system} className={last ? "bg-red-50/60 font-semibold" : ""}>
                      <td className="border-b border-line px-4 py-3">{row.system}</td>
                      {METRICS.map(([key]) => (
                        <td key={key} className="border-b border-line px-4 py-3 tabular-nums">
                          {row[key].toFixed(3)}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </Card>
          <p>
            Tuned weights:{" "}
            {Object.entries(data.weights)
              .map(([name, w]) => `${NAMES[name] ?? name} ${w.toFixed(2)}`)
              .join(", ")}
          </p>
        </>
      )}
    </div>
  );
}

// Three headline numbers: the full system vs keyword search alone (first row).
function Headline({ rows }) {
  const base = rows[0];
  const best = rows[rows.length - 1];
  return (
    <div className="grid gap-4 sm:grid-cols-3">
      {METRICS.map(([key, label]) => (
        <Card key={key} className="p-5">
          <p className="text-sm text-muted">{label}</p>
          <p className="mt-1 text-4xl font-semibold tabular-nums">{best[key].toFixed(2)}</p>
          <p className="mt-1 text-sm text-emerald-700">
            ▲ {(best[key] - base[key]).toFixed(2)} vs keyword search ({base[key].toFixed(2)})
          </p>
        </Card>
      ))}
    </div>
  );
}
