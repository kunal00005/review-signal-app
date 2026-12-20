import React, { useState } from "react";
import { ArrowUpRight, ArrowDownRight, Database, Layers3 } from "lucide-react";
import "./comparison.css";

const pct = (x) => (100 * x).toFixed(1) + "%";
const baseline = "Original logistic regression";
function metrics(result) {
  return {
    "Macro F1": result.macro_f1,
    "Negative recall": result.report.Negative.recall,
    ...(result.report.Neutral
      ? { "Neutral recall": result.report.Neutral.recall }
      : {}),
    "Positive recall": result.report.Positive.recall,
    Accuracy: result.accuracy,
    "Balanced accuracy": result.balanced_accuracy,
  };
}

export default function Comparison({ info }) {
  const [source, choose] = useState("comparison");
  const [metric, sort] = useState("Macro F1");
  const [selected, inspect] = useState(info.winner);
  const table = info[source],
    score = table[selected],
    values = metrics(score),
    base = metrics(table[baseline]);
  const names = Object.keys(table).sort(
    (a, b) => metrics(table[b])[metric] - metrics(table[a])[metric],
  );
  const support = info.classes.reduce((n, k) => n + score.report[k].support, 0);
  const top = metrics(table[names[0]])[metric];
  const leaders = names.filter((name) => metrics(table[name])[metric] === top);
  return (
    <div className="benchmark">
      <div className="scope">
        <div>
          <p className="eyebrow">Evaluation set</p>
          <div className="tabs">
            <button
              aria-pressed={source === "comparison"}
              onClick={() => choose("comparison")}
            >
              Alexa
            </button>
            <button
              aria-pressed={source === "external"}
              onClick={() => choose("external")}
            >
              Electronics
            </button>
          </div>
        </div>
        <p>
          <Database size={16} /> {support} held-out reviews
        </p>
        <p>
          <Layers3 size={16} /> {names.length} models and variants
        </p>
      </div>
      <section className="panel selected">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2>{selected}</h2>
          <span>
            {selected === info.winner
              ? "Deployed English model"
              : selected === baseline
                ? "Original model"
                : "Comparison model"}{" "}
            · {info.mode === "three" ? "Three classes" : "Binary"}
          </span>
        </div>
        <div className="stats">
          {Object.entries(values)
            .slice(0, 4)
            .map(([label, val]) => {
              const diff = val - base[label],
                Icon = diff >= 0 ? ArrowUpRight : ArrowDownRight;
              return (
                <div key={label}>
                  <span>{label}</span>
                  <strong>{pct(val)}</strong>
                  <small
                    className={
                      diff > 0 ? "Positive" : diff < 0 ? "Negative" : ""
                    }
                  >
                    {Math.abs(diff) < 0.0005 ? (
                      "No change"
                    ) : (
                      <>
                        <Icon size={15} />
                        {diff > 0 ? "+" : ""}
                        {(100 * diff).toFixed(1)} pp
                      </>
                    )}
                  </small>
                </div>
              );
            })}
        </div>
        <small>
          Changes in percentage points from the original logistic regression on
          these same reviews.
        </small>
      </section>
      <div className="grid gap-5 lg:grid-cols-[1.25fr_1fr]">
        <section className="panel">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
            <h2>Compare models</h2>
            <select
              aria-label="Rank models by"
              value={metric}
              onChange={(e) => sort(e.target.value)}
            >
              {Object.keys(values).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </div>
          <p className="mb-3" aria-live="polite">
            <strong>{leaders.join(" and ")}</strong>{" "}
            {leaders.length > 1 ? "tie for the highest" : "has the highest"}{" "}
            {metric.toLowerCase()} on{" "}
            {source === "external" ? "Electronics" : "Alexa"} at {pct(top)}.
          </p>
          {names.map((name) => {
            const v = metrics(table[name])[metric];
            return (
              <button
                key={name}
                className="rank"
                aria-pressed={selected === name}
                onClick={() => inspect(name)}
              >
                <span>{name}</span>
                <div className="track">
                  <div style={{ width: pct(v) }} />
                </div>
                <b>{pct(v)}</b>
              </button>
            );
          })}
          <small>
            Select a model to inspect its errors. Changing this selection leaves
            the deployed model unchanged.
          </small>
        </section>
        <section className="panel">
          <p className="eyebrow">Predicted label →</p>
          <h2>Confusion matrix</h2>
          <table className="matrix">
            <thead>
              <tr>
                <th>Actual ↓</th>
                {info.classes.map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {score.matrix.map((r, i) => (
                <tr key={i}>
                  <th>{info.classes[i]}</th>
                  {r.map((n, j) => (
                    <td
                      key={j}
                      title={
                        info.classes[i] +
                        " → " +
                        info.classes[j] +
                        " · " +
                        pct(n / score.report[info.classes[i]].support)
                      }
                      style={{
                        background:
                          "color-mix(in srgb, " +
                          (i === j ? "var(--green)" : "var(--red)") +
                          " " +
                          (n
                            ? 6 +
                              (23 * n) / score.report[info.classes[i]].support
                            : 0) +
                          "%, transparent)",
                      }}
                    >
                      {n}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <small>
            Rows show the true labels. The diagonal counts correct predictions.
          </small>
          <h3>Performance by class</h3>
          <table>
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Found / total</th>
              </tr>
            </thead>
            <tbody>
              {info.classes.map((k, i) => (
                <tr key={k}>
                  <th>{k}</th>
                  <td>{pct(score.report[k].precision)}</td>
                  <td>{pct(score.report[k].recall)}</td>
                  <td>
                    {score.matrix[i][i]} / {score.report[k].support}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <small>
            {source === "external"
              ? "This sample contains 50 reviews per star rating. Its class mix differs from Alexa."
              : "Few minority examples make recall sensitive to individual reviews."}
          </small>
        </section>
      </div>
      <section className="panel">
        <p className="eyebrow">Training details</p>
        <h2>What changed</h2>
        <div className="mix">
          {info.classes.map((k) => (
            <div key={k}>
              <b className={k}>
                {k} · {info.distribution[k].toLocaleString()}
              </b>
              <span>{pct(info.distribution[k] / info.train)}</span>
              <div className="track">
                <div
                  className={k}
                  style={{ width: pct(info.distribution[k] / info.train) }}
                />
              </div>
            </div>
          ))}
        </div>
        <p className="mt-2">
          {info.original_train.toLocaleString()} Alexa reviews and{" "}
          {info.extra.toLocaleString()} additional electronics reviews trained
          the six new classical models. They combine word pairs and character
          fragments across {info.features.toLocaleString()} features. The
          English model was selected using three training folds, before scoring
          either test set.
        </p>
        <p className="mt-3">
          BERT uses pretrained star scores. The recall-tuned variant adjusts
          decision weights on Alexa training reviews. The transformer weights
          remain frozen. Three stars{" "}
          {info.mode === "three"
            ? "represent neutral sentiment"
            : "count as positive"}
          .
        </p>
        {info.monitor && (
          <>
            <h3>
              Prediction drift · {info.monitor.size} recent English predictions
            </h3>
            <p>
              {info.monitor.distance == null
                ? "At least 50 predictions needed."
                : (info.monitor.alert
                    ? "Shift detected · "
                    : "Total variation · ") + pct(info.monitor.distance)}
            </p>
          </>
        )}
        <div className="actions flex flex-wrap gap-5 items-center mt-3">
          <button onClick={() => window.print()}>Print comparison</button>
          <a
            className="inline-block mt-3"
            download={info.mode + "-metrics.json"}
            href={
              "data:application/json;charset=utf-8," +
              encodeURIComponent(JSON.stringify(info, null, 2))
            }
          >
            Download metrics ↓
          </a>
        </div>
      </section>
    </div>
  );
}
