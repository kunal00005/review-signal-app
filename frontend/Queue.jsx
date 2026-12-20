import React, { useState } from "react";
import "./queue.css";

function estimate(model, share) {
  const [neg, neutral, pos] = model.matrix;
  const sum = (row) => row.reduce((a, b) => a + b, 0);
  const hits = Math.round((10 * share * neutral[1]) / sum(neutral));
  const falseFlags = Math.round(
    ((1000 - 10 * share) * (neg[1] + pos[1])) / (sum(neg) + sum(pos)),
  );
  return {
    hits,
    falseFlags,
    misses: share * 10 - hits,
    precision: ((100 * hits) / (hits + falseFlags)).toFixed(1),
  };
}

export default function Queue({ row }) {
  const [share, change] = useState(20);
  const [hybrid, choose] = useState(true);
  const a = estimate(row.reference, share),
    b = estimate(row.candidate, share);
  const q = hybrid ? b : a;
  const parts = [
    q.hits,
    q.falseFlags,
    q.misses,
    1000 - q.hits - q.falseFlags - q.misses,
  ];
  const names = [
    "Correct flags",
    "False alarms",
    "Missed neutral",
    "Correct skips",
  ];
  const colors = ["#60ecd0", "#ffad7e", "#c8afff", "#405277"];
  let offset = 0;
  return (
    <section className="queue">
      <div>
        <small>Sentiment lab &nbsp; / &nbsp; Queue simulator</small>
        <h2>Which reviews deserve a second look?</h2>
        <p>
          Imagine 1,000 reviews arrive today. Adjust the share of three-star
          reviews and see how many neutral flags a team can trust.
        </p>
        <div className="qToggle">
          {["Tuned BERT", "BERT + SVM"].map((name, i) => (
            <button
              key={name}
              aria-pressed={hybrid === !!i}
              onClick={() => choose(!!i)}
            >
              {name}
            </button>
          ))}
        </div>
        <label>
          Neutral share <b>{share}%</b>
          <input
            aria-label="Neutral share"
            type="range"
            min="1"
            max="50"
            value={share}
            onChange={(e) => change(+e.target.value)}
          />
        </label>
        <div className="qScale">
          <span>1%</span>
          <button onClick={() => change(20)}>Reset to study mix</button>
          <span>50%</span>
        </div>
      </div>
      <div className="qChart">
        <div aria-live="polite">
          <strong>{q.precision}%</strong> projected precision
          <p>
            {q.hits} of {q.hits + q.falseFlags} flags would be correct.
          </p>
        </div>
        <svg viewBox="0 0 450 180" aria-hidden="true">
          {parts.map((n, i) => {
            const start = offset;
            offset += n;
            return (
              <g key={i} fill={colors[i]}>
                {Array.from({ length: n }, (_, j) => {
                  const k = start + j;
                  return (
                    <circle
                      key={j}
                      cx={Math.floor(k / 20) * 9 + 4.5}
                      cy={(k % 20) * 9 + 4.5}
                      r="3.35"
                    />
                  );
                })}
              </g>
            );
          })}
        </svg>
        <div className="qLegend">
          {parts.map((n, i) => (
            <div key={i}>
              <i style={{ background: colors[i] }} />
              {names[i]} <b>{n}</b>
            </div>
          ))}
        </div>
      </div>
      <p className="qFoot">
        Each dot represents one projected review. Estimates use the {row.year}{" "}
        trial rates, rounded to whole reviews. Negative and positive reviews
        stay equally common. Three stars serve as a proxy for neutral sentiment.
      </p>
    </section>
  );
}
