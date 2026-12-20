import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  AudioLines,
  ArrowRight,
  UploadCloud,
  MessageSquareText,
  FileSpreadsheet,
  Sun,
  Moon,
  WandSparkles,
  ChartNoAxesCombined,
  History,
  FlaskConical,
} from "lucide-react";
import { post, request } from "./client";
import { Single, Bulk, Models, Report } from "./Results";
import Study from "./Study";
import "./style.css";

const samples = [
  "I love my Echo! The sound quality is excellent.",
  "It stopped working after a week. Very disappointed.",
  "The sound is great but the microphone is terrible.",
];
function App() {
  const [compare, setCompare] = useState(false);
  const [engine, selectEngine] = useState("classic");
  const [page, view] = useState("Analyze"),
    [mode, setMode] = useState("binary"),
    [info, update] = useState(null);
  const [text, write] = useState(""),
    [file, upload] = useState(null),
    [bulk, toggle] = useState(false);
  const [error, warn] = useState(""),
    [busy, wait] = useState(false),
    [result, set] = useState(null);
  const [retain, optIn] = useState(localStorage.retain === "yes");
  const [history, remember] = useState(() => {
      try {
        return retain ? JSON.parse(localStorage.reviews || "[]") : [];
      } catch {
        return [];
      }
    }),
    [dark, theme] = useState(localStorage.theme === "dark");
  useEffect(() => {
    localStorage.retain = retain ? "yes" : "no";
    if (retain) localStorage.reviews = JSON.stringify(history);
    else localStorage.removeItem("reviews");
  }, [history, retain]);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  useEffect(() => {
    let stale = false;
    request("model/info?mode=" + mode)
      .then((v) => {
        if (!stale) update(v);
      })
      .catch((e) => {
        if (!stale) warn(e.message);
      });
    return () => {
      stale = true;
    };
  }, [mode, page]);
  function reset() {
    set(null);
    warn("");
  }
  function switchMode(v) {
    reset();
    if (engine === "hybrid") selectEngine("classic");
    setMode(v);
  }
  async function run() {
    wait(true);
    reset();
    try {
      if (bulk) {
        const body = new FormData();
        body.append("file", file);
        set(
          await request("predict/bulk?mode=" + mode, { method: "POST", body }),
        );
      } else {
        const row = await post("predict", { text, mode, engine, compare });
        set(row);
        remember((prev) => [{ text, mode, row, engine }, ...prev].slice(0, 20));
      }
    } catch (e) {
      warn(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <header>
        <div className="wrap flex items-center justify-between gap-4 flex-wrap">
          <div className="brand">
            <span>
              <AudioLines size={23} />
            </span>
            Review Signal
          </div>
          <nav>
            {[
              ["Analyze", WandSparkles],
              ["Models", ChartNoAxesCombined],
              ["Case study", FlaskConical],
              ["History", History],
            ].map(([k, Icon]) => (
              <button
                disabled={busy}
                key={k}
                aria-pressed={page === k}
                onClick={() => {
                  view(k);
                  warn("");
                }}
              >
                <Icon size={16} />
                {k}
              </button>
            ))}
          </nav>
          <button
            className="theme"
            aria-label="Toggle dark mode"
            onClick={() => theme(!dark)}
          >
            {dark ? <Sun size={18} /> : <Moon size={18} />}
          </button>
        </div>
      </header>
      <main className="wrap">
        <div className="flex items-end justify-between flex-wrap gap-4 mb-7">
          <div>
            <p className="eyebrow">
              {page === "Analyze"
                ? "Sentiment workspace"
                : page === "Models"
                  ? "Review benchmarks"
                  : page === "Case study"
                    ? "Applied machine learning"
                    : "Current tab"}
            </p>
            <h1>
              {
                {
                  Analyze: "Review analysis",
                  Models: "Model performance",
                  "Case study": "The neutral review experiment",
                  History: "Recent reviews",
                }[page]
              }
            </h1>
          </div>
          {page !== "History" && page !== "Case study" && (
            <select
              aria-label="Classification mode"
              value={mode}
              disabled={busy}
              onChange={(e) => switchMode(e.target.value)}
            >
              <option value="binary">Positive / Negative</option>
              <option value="three">Include neutral · experimental</option>
            </select>
          )}
        </div>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {page === "Models" && info && info.mode === mode && (
          <Models key={mode} info={info} />
        )}
        {page === "Case study" && (
          <Study
            tryModel={
              info?.hybrid_available
                ? () => {
                    reset();
                    toggle(false);
                    setMode("three");
                    selectEngine("hybrid");
                    setCompare(true);
                    write(
                      "The sound is fine, but setup took longer than I expected.",
                    );
                    view("Analyze");
                  }
                : null
            }
          />
        )}
        {page === "History" && (
          <section className="panel">
            <div className="flex items-center justify-between">
              <label>
                <input
                  type="checkbox"
                  checked={retain}
                  onChange={(e) => optIn(e.target.checked)}
                />{" "}
                Keep the last 20 reviews on this browser after reload
              </label>
              <button onClick={() => remember([])}>Clear</button>
            </div>
            {!history.length && <small>No reviews yet.</small>}
            {history.map((item, i) => (
              <button
                className="entry w-full text-left"
                key={i}
                onClick={() => {
                  toggle(false);
                  view("Analyze");
                  setMode(item.mode);
                  selectEngine(item.engine);
                  setCompare(Boolean(item.row.comparison));
                  write(item.text);
                  set(item.row);
                }}
              >
                <span>{item.text}</span>
                <b className={item.row.sentiment}>{item.row.sentiment}</b>
              </button>
            ))}
          </section>
        )}
        {page === "Analyze" && (
          <>
            <div className="grid gap-5 lg:grid-cols-[1.25fr_1fr] items-start">
              <section className="panel">
                <div className="tabs">
                  <button
                    disabled={busy}
                    aria-pressed={!bulk}
                    onClick={() => {
                      toggle(false);
                      reset();
                    }}
                  >
                    <MessageSquareText size={17} />
                    Single review
                  </button>
                  <button
                    disabled={busy}
                    aria-pressed={bulk}
                    onClick={() => {
                      toggle(true);
                      reset();
                    }}
                  >
                    <FileSpreadsheet size={17} />
                    Bulk CSV
                  </button>
                </div>
                {bulk ? (
                  <>
                    <label
                      className="drop"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        if (!busy) {
                          upload(e.dataTransfer.files[0]);
                          reset();
                        }
                      }}
                    >
                      <UploadCloud size={36} />
                      <b>{file?.name || "Drop a CSV or click to browse"}</b>
                      UTF-8 · Sentence column · up to 5,000 rows
                      <input
                        type="file"
                        disabled={busy}
                        accept=".csv"
                        onChange={(e) => {
                          upload(e.target.files[0]);
                          reset();
                        }}
                      />
                    </label>
                    <a href="/sample.csv" download>
                      Download sample CSV
                    </a>
                  </>
                ) : (
                  <>
                    <div className="flex justify-between mb-2">
                      <label htmlFor="review">Review text</label>
                      <span>{text.length} / 5000</span>
                    </div>
                    <textarea
                      id="review"
                      maxLength={5000}
                      disabled={busy}
                      value={text}
                      placeholder="Paste a customer review here…"
                      onChange={(e) => {
                        write(e.target.value);
                        reset();
                      }}
                    />
                    <div className="flex items-center flex-wrap gap-2 mt-3">
                      Try an example
                      {samples.map((s, i) => (
                        <button
                          className="sample"
                          disabled={busy}
                          key={s}
                          onClick={() => {
                            write(s);
                            reset();
                          }}
                        >
                          {["Positive", "Negative", "Mixed"][i]}
                        </button>
                      ))}
                    </div>
                  </>
                )}
                {!bulk && info?.multilingual && (
                  <label className="flex items-center justify-between gap-2 mt-5 flex-wrap">
                    Model
                    <select
                      aria-label="Model"
                      value={engine}
                      disabled={busy}
                      onChange={(e) => {
                        selectEngine(e.target.value);
                        reset();
                      }}
                    >
                      <option value="classic">Fast · {info.winner}</option>
                      <option value="bert">Multilingual BERT</option>
                      {info.bert_weights && (
                        <option value="bert-tuned">BERT · recall tuned</option>
                      )}
                      {mode === "three" && info.hybrid && (
                        <option value="hybrid">Hybrid · experimental</option>
                      )}
                    </select>
                  </label>
                )}
                {!bulk && info?.multilingual && (
                  <label className="flex gap-2 items-center mt-4">
                    <input
                      type="checkbox"
                      checked={compare}
                      disabled={busy}
                      onChange={(e) => {
                        setCompare(e.target.checked);
                        reset();
                      }}
                    />
                    Compare predictions with BERT
                  </label>
                )}
                <button
                  className="primary"
                  disabled={busy || !(bulk ? file : text.trim())}
                  onClick={run}
                >
                  {busy
                    ? "Analyzing…"
                    : bulk
                      ? "Analyze CSV"
                      : "Analyze sentiment"}{" "}
                  <ArrowRight size={19} />
                </button>
                <small>
                  {!bulk && (engine !== "classic" || compare)
                    ? "BERT · up to 512 tokens · first run may take a minute"
                    : info
                      ? info.winner + " · English product reviews"
                      : "Loading model information…"}
                </small>
              </section>
              <div aria-live="polite">
                {result && !bulk ? (
                  <>
                    <Single row={result} onError={warn} />
                    <div className="mt-3">
                      <Report rows={[result]} onError={warn} />
                    </div>
                  </>
                ) : (
                  <section className="panel empty">
                    <div className="wave">
                      {[
                        14, 28, 44, 26, 55, 85, 48, 32, 66, 92, 58, 35, 47, 21,
                        12,
                      ].map((h, i) => (
                        <i key={i} style={{ height: h }} />
                      ))}
                    </div>
                    <h2>
                      {busy
                        ? "Reading reviews…"
                        : result
                          ? "Batch complete"
                          : "Sentiment results"}
                    </h2>
                    <p>
                      {result
                        ? "Explore the predictions below."
                        : bulk
                          ? "Upload reviews to see the distribution and export predictions."
                          : "Analyze a review to see its sentiment, word effects and product topics."}
                    </p>
                  </section>
                )}
              </div>
            </div>
            {bulk && result && <Bulk data={result} onError={warn} />}
          </>
        )}
        <footer>
          {info?.storage && (
            <span>
              Public demo ·{" "}
              {info.storage === "postgresql"
                ? "PostgreSQL"
                : "Temporary storage"}{" "}
              · Only labels and corrections are stored on the server. Avoid
              sensitive text.
            </span>
          )}
          Review Signal ·{" "}
          {mode === "three"
            ? "Three-star ratings are treated as neutral."
            : "Predictions are estimates."}{" "}
          {!info?.public && <a href="/docs">API reference ↗</a>}
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
