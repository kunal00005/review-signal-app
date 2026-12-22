import React, { useState } from "react";
import {
  Download,
  FileText,
  Check,
  Smile,
  Frown,
  Meh,
  CircleHelp,
} from "lucide-react";
import {
  BarChart,
  Bar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { csv, download, post } from "./client";
import Comparison from "./Comparison";
export const pct = (n) => (n == null ? "—" : (100 * n).toFixed(1) + "%");
const icons = {
  Positive: Smile,
  Negative: Frown,
  Neutral: Meh,
  Unknown: CircleHelp,
};

export function Single({ row, onError }) {
  const Icon = icons[row.sentiment];
  const [saved, save] = useState(false);
  async function correct(correction) {
    try {
      await post("feedback", {
        version: row.model_version,
        label: row.sentiment,
        correction,
      });
      save(true);
    } catch (e) {
      onError(e.message);
    }
  }
  return (
    <section className="panel">
      <p className="eyebrow">Prediction</p>
      <div className={"hero " + row.sentiment}>
        <Icon size={36} />
        {row.sentiment}
      </div>
      {row.sentiment === "Unknown" && (
        <p>No familiar words found. Try a more detailed review.</p>
      )}
      {row.decision_scores && (
        <small>
          Relative decision scores from BERT and the SVM. These scores are
          uncalibrated.
        </small>
      )}
      {Object.entries(row.decision_scores ?? row.probabilities).map(
        ([label, p]) => (
          <div key={label}>
            <div className="flex justify-between mt-3">
              <span>{label}</span>
              <b>{pct(p)}</b>
            </div>
            <div className="track">
              <div className={label} style={{ width: p * 100 + "%" }} />
            </div>
          </div>
        ),
      )}
      {row.confidence != null && (
        <small>
          {row.model_version === "multilingual-bert"
            ? "Grouped star probabilities from BERT."
            : "The decision can favor less common labels. Bars show estimated probabilities before decision weighting."}
        </small>
      )}
      {row.comparison && (
        <>
          <h3>Same review across models</h3>
          {Object.entries(row.comparison).map(([name, label]) => (
            <div key={name} className="entry">
              <span>{name}</span>
              <b className={label}>{label}</b>
            </div>
          ))}
          <small>Feedback and exports apply to the selected model.</small>
        </>
      )}
      {!!row.explanation.length && (
        <>
          <h3>Word effects</h3>
          <div className="flex flex-wrap gap-2">
            {row.explanation.map((x) => (
              <span className="pill" key={x.word}>
                {x.word} {x.effect > 0 ? "+" : ""}
                {(x.effect * 100).toFixed(1)}
              </span>
            ))}
          </div>
          <small>
            Change in the predicted class score in percentage points when the
            word is present.
          </small>
        </>
      )}
      {!!row.aspects.length && (
        <>
          <h3>Topics · estimated by clause</h3>
          {row.aspects.map((a, i) => (
            <details key={i} className="py-1">
              <summary className="cursor-pointer">
                {a.topic}
                <b className={"float-right " + a.sentiment}>{a.sentiment}</b>
              </summary>
              <p className="text-sm my-2">{a.text}</p>
            </details>
          ))}
        </>
      )}
      <h3>What would you label this review?</h3>
      {saved ? (
        <p className="flex gap-2">
          <Check size={18} /> Feedback saved
        </p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {["Positive", "Neutral", "Negative"].map((x) => (
            <button key={x} onClick={() => correct(x)}>
              {x}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

export function Report({ rows, onError }) {
  return (
    <button
      onClick={async () => {
        try {
          download(
            await post("report", {
              labels: rows.map((r) => r.sentiment),
              version: rows[0].model_version,
            }),
            "Sentiment.pdf",
          );
        } catch (e) {
          onError(e.message);
        }
      }}
    >
      <FileText size={16} /> PDF report
    </button>
  );
}

export function Bulk({ data, onError }) {
  const keywords = React.useMemo(() => {
    const counts = new Map();
    const stop = new Set(
      "this that what with have been from there they were when then your will would just very some into their about which".split(
        " ",
      ),
    );
    for (const row of data.rows) {
      for (const word of new Set(row.text.toLowerCase().match(/[a-z]{4,}/g))) {
        if (!stop.has(word)) counts.set(word, (counts.get(word) || 0) + 1);
      }
    }
    return [...counts].sort((a, b) => b[1] - a[1]).slice(0, 8);
  }, [data]);
  const [query, search] = useState(""),
    [label, filter] = useState("All"),
    [limit, show] = useState(25);
  const rows = data.rows.filter(
    (r) =>
      (label === "All" || label === r.sentiment) &&
      r.text.toLowerCase().includes(query.toLowerCase()),
  );
  return (
    <section className="panel mt-5" id="predictions">
      <div className="flex items-center gap-2 flex-wrap">
        <h2 className="mr-auto">
          {data.rows.length} {data.rows.length === 1 ? "review" : "reviews"}
        </h2>
        <button
          onClick={() =>
            download(
              new Blob([JSON.stringify(data, null, 2)], {
                type: "application/json",
              }),
              "Predictions.json",
            )
          }
        >
          <Download size={16} /> Export JSON
        </button>
        <button onClick={() => csv(data)}>
          <Download size={16} /> Export CSV
        </button>
        <Report rows={data.rows} onError={onError} />
      </div>
      <div className="flex flex-wrap gap-3 my-5">
        {Object.entries(data.counts).map(([k, v]) => (
          <button
            key={k}
            className={k}
            onClick={() => filter(label === k ? "All" : k)}
          >
            {k} · {v} ({pct(v / data.rows.length)})
          </button>
        ))}
      </div>
      <div className="flex rounded-full overflow-hidden h-3">
        {Object.entries(data.counts).map(([k, v]) => (
          <div
            key={k}
            className={k}
            title={k + " " + pct(v / data.rows.length)}
            style={{
              width: pct(v / data.rows.length),
              background: "currentColor",
            }}
          />
        ))}
      </div>
      {!!keywords.length && (
        <>
          <h3>Frequent words · reviews containing each</h3>
          <div className="flex flex-wrap gap-2 mb-4">
            {keywords.map(([word, n]) => (
              <button
                key={word}
                className="sample"
                onClick={() => search(word)}
              >
                {word} · {n}
              </button>
            ))}
          </div>
        </>
      )}
      <div className="flex gap-3 flex-wrap">
        <input
          className="grow"
          type="search"
          placeholder="Search reviews"
          value={query}
          aria-label="Search reviews"
          onChange={(e) => search(e.target.value)}
        />
        <select
          aria-label="Sentiment filter"
          value={label}
          onChange={(e) => filter(e.target.value)}
        >
          {["All", ...Object.keys(data.counts)].map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </div>
      <small>
        {rows.length} matching {rows.length === 1 ? "review" : "reviews"} ·
        exports include the full batch
      </small>
      {rows.slice(0, limit).map((r, i) => (
        <div className="entry" key={i}>
          <span>{r.text}</span>
          <b className={r.sentiment}>
            {r.sentiment} {pct(r.confidence)}
          </b>
        </div>
      ))}
      {limit < rows.length && (
        <button onClick={() => show(limit + 25)}>Show more</button>
      )}
    </section>
  );
}

export function Models({ info }) {
  if (info.comparison) return <Comparison info={info} />;
  const chart = Object.entries(info.cv).map(([name, v]) => ({
    name,
    score: +(100 * v.macro_f1).toFixed(2),
  }));
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <section className="panel">
        <p className="eyebrow">Training · four-fold cross-validation</p>
        <h2>Macro F1 by algorithm</h2>
        <ResponsiveContainer width="100%" height={345}>
          <BarChart layout="vertical" data={chart}>
            <XAxis type="number" domain={[0, 100]} />
            <YAxis
              type="category"
              dataKey="name"
              width={130}
              tick={{ fontSize: 11 }}
            />
            <Tooltip contentStyle={{ color: "#201d32" }} />
            <Bar dataKey="score" fill="#8061da" radius={5} />
          </BarChart>
        </ResponsiveContainer>
        <small>
          {info.train} training reviews · {info.test} held out · seed{" "}
          {info.seed}
        </small>
      </section>
      <section className="panel">
        <p className="eyebrow">Selected model · {info.version}</p>
        <h2>{info.winner}</h2>
        {Object.entries({
          "Macro F1": info.macro_f1,
          Accuracy: info.accuracy,
          "Majority baseline": info.baseline,
          "Balanced accuracy": info.balanced_accuracy,
          "Negative recall": info.report.Negative.recall,
          "Negative average precision": info.negative_ap,
        }).map(([k, v]) => (
          <div className="entry" key={k}>
            {k}
            <b>{pct(v)}</b>
          </div>
        ))}
        <h3>Confusion matrix</h3>
        <table>
          <thead>
            <tr>
              <th>Actual ↓</th>
              {info.classes.map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {info.matrix.map((r, i) => (
              <tr key={i}>
                <th>{info.classes[i]}</th>
                {r.map((v, j) => (
                  <td key={j}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <h3>Prediction drift · {info.monitor.size} recent reviews</h3>
        <p>
          {info.monitor.distance == null
            ? "At least 50 predictions needed."
            : (info.monitor.alert
                ? "Shift detected · "
                : "Total variation · ") + pct(info.monitor.distance)}
        </p>
      </section>
    </div>
  );
}
