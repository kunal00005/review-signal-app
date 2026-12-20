import React, { useState, useEffect } from "react";
import { ArrowRight, Download, FlaskConical } from "lucide-react";
import "./study.css";
import Queue from "./Queue";

const pct = (n) => (100 * n).toFixed(2) + "%";
const pp = (n) => (n > 0 ? "+" : "") + (100 * n).toFixed(2) + " pp";
const count = (m) => m.matrix.reduce((s, row) => s + row[1], 0);

function Outcomes({ model, title }) {
  const hits = model.matrix[1][1],
    total = count(model);
  return (
    <div className="outcomes">
      <b>{title}</b>
      <div className="dots" aria-hidden="true">
        {Array.from({ length: 200 }, (_, i) => (
          <i key={i} className={i < hits ? "hit" : i < total ? "miss" : ""} />
        ))}
      </div>
      <p>
        <strong>{hits}</strong> correct · <strong>{total - hits}</strong> false
        positives
      </p>
    </div>
  );
}

export default function Study({ tryModel, embedded }) {
  const [rows, set] = useState(embedded ?? null);
  const [index, select] = useState(1);
  const [failed, fail] = useState(false);
  useEffect(() => {
    if (embedded) return;
    fetch("/study.json")
      .then((r) => r.json())
      .then(set)
      .catch(() => fail(true));
  }, []);
  if (!rows)
    return (
      <p role="status">
        {failed ? "Could not load the experiment report." : "Loading results…"}
      </p>
    );
  const row = rows[index],
    a = row.reference.report.Neutral,
    b = row.candidate.report.Neutral;
  return (
    <>
      <Queue row={row} />
      <div className="study">
        <section className="studyLead">
          <div>
            <div className="eyebrow">
              <FlaskConical size={16} /> Controlled model comparison
            </div>
            <h2>Can we improve neutral precision without losing recall?</h2>
            <p>
              Each trial compares recall-tuned BERT with a blend of BERT and a
              linear SVM. A candidate must improve neutral precision and
              preserve recall on 500 previously unseen reviews.
            </p>
          </div>
          <div className="studyDecision">
            <div className="studySwitch">
              {rows.map((r, i) => (
                <button
                  key={r.year}
                  aria-pressed={index === i}
                  onClick={() => select(i)}
                >
                  Trial {i + 1} · {r.year}
                </button>
              ))}
            </div>
            <h3>
              {row.passed ? "Kept as experimental" : "Rejected for recall loss"}
            </h3>
            <p>
              {row.passed
                ? "Both point estimates improved. The intervals still include zero, so the default stays unchanged."
                : "Precision rose, but two fewer neutral reviews were found. This trial informed the next rule."}
            </p>
          </div>
        </section>
        <div className="grid gap-5 md:grid-cols-2">
          {["precision", "recall"].map((k, i) => (
            <section className="panel" key={k}>
              <p className="eyebrow">Neutral {k}</p>
              <div className="numbers">
                {pct(a[k])}
                <ArrowRight size={22} />
                <b>{pct(b[k])}</b>
                <span className={b[k] >= a[k] ? "Positive" : "Negative"}>
                  {pp(b[k] - a[k])}
                </span>
              </div>
              <p>
                {i
                  ? "Of the 100 three-star reviews, how many did we find?"
                  : "Of the reviews flagged as neutral, how many had three stars?"}
              </p>
              <small>
                95% interval for change · {pp(row.delta[k][0])} to{" "}
                {pp(row.delta[k][1])}
              </small>
            </section>
          ))}
        </div>
        <section className="panel">
          <div className="flex flex-wrap justify-between gap-3">
            <h2>What the review team would see</h2>
            <div className="legend">
              <i className="hit" /> Correct <i className="miss" /> False
              positive
            </div>
          </div>
          <div className="dotGrid">
            <Outcomes
              title={"BERT · " + count(row.reference) + " flagged"}
              model={row.reference}
            />
            <Outcomes
              title={"Hybrid · " + count(row.candidate) + " flagged"}
              model={row.candidate}
            />
          </div>
          <small>
            Each filled dot represents one review flagged as neutral. Empty
            spaces keep both charts on the same scale. Stars are a proxy for
            sentiment.
          </small>
        </section>
        <section className="panel">
          <h2>How the test was run</h2>
          <div className="methods">
            <div>
              <h3>01 · Select</h3>
              <p>
                Search 1,232 weight combinations on development reviews. Require
                gains in precision while protecting recall and macro F1. Trial 2
                rewards extra recall.
              </p>
            </div>
            <div>
              <h3>02 · Freeze</h3>
              <p>
                Save the decision weights before scoring the next cohort. Use
                100 distinct reviews per star rating from verified Electronics
                purchases.
              </p>
            </div>
            <div>
              <h3>03 · Check</h3>
              <p>
                Compare both models on identical reviews. Resample paired
                outcomes 5,000 times by class to estimate uncertainty.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-between mt-6 gap-3">
            <a
              className="flex gap-2 items-center"
              href={
                embedded
                  ? "data:application/json;charset=utf-8," +
                    encodeURIComponent(JSON.stringify(embedded, null, 2))
                  : "/study.json"
              }
              download="study.json"
            >
              <Download size={16} /> Download experiment data
            </a>
            {tryModel && row.passed && (
              <button onClick={tryModel}>
                Try the hybrid model <ArrowRight size={16} />
              </button>
            )}
          </div>
        </section>
      </div>
    </>
  );
}
