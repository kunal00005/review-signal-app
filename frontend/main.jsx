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
import LargeResults, { createBatch } from "./LargeResults";
import { Single, Bulk, Models, Report } from "./Results";
import Study from "./Study";
import "./style.css";

const samples = [
  "I love my Echo! The sound quality is excellent.",
  "It stopped working after a week. Very disappointed.",
  "The sound is great but the microphone is terrible.",
];
function App() {
  const worker = React.useRef(null);
  const [progress, showProgress] = useState(null);
  const [localOnly, preferLocal] = useState(false);
  useEffect(() => () => worker.current?.close(), []);
  const [compare, setCompare] = useState(false);
  const [preview, inspect] = useState(null);
  const [column, choose] = useState("");
  const [reading, read] = useState(false);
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
  function releaseFile() {
    worker.current?.close();
    worker.current = null;
    showProgress(null);
    reset();
    upload(null);
    inspect(null);
    choose("");
  }
  async function selectFile(selected) {
    if (busy || !selected) return;
    releaseFile();
    wait(true);
    read(true);
    try {
      if (selected === "sample") {
        const response = await fetch("/sample.csv");
        if (!response.ok) throw new Error("Could not load the sample.");
        selected = new File([await response.blob()], "Sample.csv");
      }
      let data;
      if (!localOnly && selected.size <= 1000000) {
        const body = new FormData();
        body.append("file", selected);
        try {
          data = await request("files/preview", { method: "POST", body });
        } catch (e) {
          if (e.status !== 413) throw e;
        }
      }
      if (!data) {
        showProgress({ stage: "Reading file", value: 0 });
        worker.current = createBatch(showProgress);
        data = await worker.current.call("preview", { file: selected });
      }
      inspect(data);
      choose(data.column || "");
      upload(selected);
    } catch (e) {
      releaseFile();
      if (e.message !== "Canceled") warn(e.message);
    } finally {
      wait(false);
      read(false);
    }
  }
  async function run() {
    wait(true);
    reset();
    try {
      if (bulk && preview?.local) {
        showProgress({ stage: "Analyzing reviews", value: 0 });
        set(await worker.current.call("score", { column, mode }));
      } else if (bulk) {
        const body = new FormData();
        body.append("file", file);
        set(
          await request(
            "predict/bulk?" + new URLSearchParams({ mode, column }),
            { method: "POST", body },
          ),
        );
      } else {
        const row = await post("predict", { text, mode, engine, compare });
        set(row);
        remember((prev) => [{ text, mode, row, engine }, ...prev].slice(0, 20));
      }
    } catch (e) {
      if (e.message !== "Canceled") warn(e.message);
    } finally {
      wait(false);
    }
  }
  const total = result?.size ?? result?.rows?.length;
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
                    Upload file
                  </button>
                </div>
                {bulk ? (
                  <>
                    <label
                      className="drop"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        selectFile(e.dataTransfer.files[0]);
                      }}
                    >
                      <UploadCloud size={36} />
                      <b>
                        {reading
                          ? "Reading file…"
                          : file?.name || "Drop your reviews here or browse"}
                      </b>
                      <span>
                        CSV · Excel (.xlsx) · TSV · JSON · JSONL · TXT · DOCX
                      </span>
                      <small>
                        Up to 250 MB · 1,000,000 reviews · Office files up to 50
                        MB
                      </small>
                      <input
                        type="file"
                        disabled={busy}
                        aria-label="Choose review file"
                        accept=".csv,.tsv,.xlsx,.json,.jsonl,.ndjson,.txt,.docx"
                        onChange={(e) => {
                          selectFile(e.target.files[0]);
                          e.target.value = "";
                        }}
                      />
                    </label>
                    {!preview && (
                      <label className="flex gap-2 mb-3 items-center">
                        <input
                          type="checkbox"
                          checked={localOnly}
                          disabled={busy}
                          onChange={(e) => preferLocal(e.target.checked)}
                        />
                        Always process files on this device
                      </label>
                    )}
                    {preview && (
                      <label className="grid gap-2 mb-4">
                        Review column
                        <select
                          aria-label="Review column"
                          value={column}
                          disabled={busy}
                          onChange={(e) => {
                            choose(e.target.value);
                            reset();
                          }}
                        >
                          <option value="" disabled>
                            Choose a column
                          </option>
                          {preview.columns.map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                    <div className="flex gap-4 items-center flex-wrap">
                      {file && (
                        <button disabled={busy} onClick={releaseFile}>
                          Clear file
                        </button>
                      )}
                      <button
                        disabled={busy}
                        onClick={() => selectFile("sample")}
                      >
                        Try sample data
                      </button>
                      <a href="/sample.csv" download>
                        Download sample CSV
                      </a>
                    </div>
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
                  disabled={busy || !(bulk ? file && column : text.trim())}
                  onClick={run}
                >
                  {reading
                    ? "Preparing preview…"
                    : busy
                      ? "Analyzing…"
                      : bulk
                        ? "Analyze file"
                        : "Analyze sentiment"}{" "}
                  <ArrowRight size={19} />
                </button>
                {bulk && busy && progress && (
                  <div className="my-3">
                    <p role="status">
                      {progress.stage} · {Math.floor(progress.value * 100)}%
                    </p>
                    <progress
                      className="w-full"
                      max="1"
                      value={progress.value}
                    />
                    <button onClick={releaseFile}>Cancel</button>
                  </div>
                )}
                <small>
                  {!bulk && (engine !== "classic" || compare)
                    ? "BERT · up to 512 tokens · first run may take a minute"
                    : info
                      ? info.winner + " · English product reviews"
                      : "Loading model information…"}
                </small>
              </section>
              <div aria-live="polite">
                {bulk ? (
                  <section className="panel fileSummary">
                    <p className="eyebrow">
                      {result
                        ? "Analysis complete"
                        : preview
                          ? "File preview"
                          : "File guide"}
                    </p>
                    {result ? (
                      <>
                        <h2>
                          {total.toLocaleString()}{" "}
                          {total === 1 ? "review" : "reviews"} analyzed
                        </h2>
                        {Object.entries(result.counts).map(([name, n]) => (
                          <div className={name + " summaryBar"} key={name}>
                            <b>{name}</b>
                            <span>
                              {n} · {((100 * n) / total).toFixed(1)}%
                            </span>
                            <div>
                              <i
                                style={{
                                  width: (100 * n) / total + "%",
                                }}
                              />
                            </div>
                          </div>
                        ))}
                        <a href="#predictions">View results and download</a>
                      </>
                    ) : preview ? (
                      <>
                        <h2>
                          {preview.size.toLocaleString()} rows ·{" "}
                          {preview.columns.length} columns
                        </h2>
                        <p>
                          {column
                            ? "First rows from " + column
                            : "Select the column containing review text."}
                        </p>
                        {column &&
                          preview.sample.map((row, i) => (
                            <div key={i} className="previewRow">
                              <b>{i + 1}</b>
                              {row[preview.columns.indexOf(column)] ||
                                "Empty cell"}
                            </div>
                          ))}
                      </>
                    ) : (
                      <>
                        <h2>Turn feedback into a report</h2>
                        <p>
                          Preview your file, select the review column and
                          analyze the batch. Filter results by sentiment or
                          download CSV and PDF reports.
                        </p>
                        <p>
                          <b>Excel and delimited files</b>
                          <br />
                          Include headers. Excel uses the first worksheet.
                        </p>
                        <p>
                          <b>Text and Word</b>
                          <br />
                          One review per line or document paragraph.
                        </p>
                        <p>
                          <b>JSON and JSONL</b>
                          <br />
                          Use a list of strings or flat records with matching
                          fields.
                        </p>
                      </>
                    )}
                    <small>
                      {preview?.local
                        ? "Processed on this device. Keep this tab open until you export."
                        : preview
                          ? "FastAPI batch · Files are processed in memory."
                          : "Files over 1 MB run in this browser. Smaller files go to FastAPI for preview unless you choose on-device processing. Large batches depend on device memory. For slower devices, split your file."}
                    </small>
                  </section>
                ) : result ? (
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
                    <h2>{busy ? "Reading review…" : "Sentiment results"}</h2>
                    <p>
                      Analyze a review to see its sentiment, word effects and
                      product topics.
                    </p>
                  </section>
                )}
              </div>
            </div>
            {bulk &&
              result &&
              (result.local ? (
                <LargeResults data={result} client={worker.current} />
              ) : (
                <Bulk data={result} onError={warn} />
              ))}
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
