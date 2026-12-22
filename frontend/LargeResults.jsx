import React, { useState, useEffect } from "react";
import { download, post } from "./client";
import { pct } from "./Results";

export function createBatch(onProgress) {
  const worker = new Worker(new URL("./batch.worker.js", import.meta.url), {
    type: "module",
  });
  const pending = new Map();
  let id = 0;
  let stopped = false;
  function close(reason = "Canceled") {
    stopped = true;
    worker.terminate();
    for (const item of pending.values()) item.reject(Error(reason));
    pending.clear();
  }
  worker.onerror = () =>
    close("Worker stopped. Try a smaller file or refresh the page.");
  worker.onmessage = ({ data }) => {
    if (data.stage) {
      onProgress(data);
      return;
    }
    const job = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) job?.reject(Error(data.error));
    else job?.resolve(data.result);
  };
  return {
    close,
    call(action, params) {
      return new Promise((resolve, reject) => {
        if (stopped)
          return reject(
            Error("Clear the file and try again with a smaller batch."),
          );
        pending.set(++id, { resolve, reject });
        worker.postMessage({ action, id, ...params });
      });
    },
  };
}

export default function LargeResults({ data, client }) {
  const [query, find] = useState(""),
    [label, filter] = useState("All"),
    [page, turn] = useState(0);
  const [results, set] = useState(null),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  useEffect(() => {
    let stale = false;
    set(null);
    const timer = setTimeout(
      () =>
        client
          .call("search", { query, label, page })
          .then((r) => {
            if (!stale) set(r);
          })
          .catch((e) => {
            if (!stale) warn(e.message);
          }),
      query ? 300 : 0,
    );
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [query, label, page, client, data]);
  async function save(format) {
    wait(true);
    warn("");
    try {
      const file =
        format === "pdf"
          ? await post("report/counts", {
              counts: data.counts,
              version: data.version,
            })
          : await client.call("save", { format });
      download(file, "Predictions." + format);
    } catch (e) {
      warn(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <section className="panel mt-5" id="predictions">
      <div className="flex gap-3 flex-wrap items-center">
        <h2 className="mr-auto">{data.size.toLocaleString()} reviews</h2>
        {["csv", "json", "pdf"].map((format) => (
          <button key={format} disabled={busy} onClick={() => save(format)}>
            {format === "pdf" ? "PDF report" : "Export " + format.toUpperCase()}
          </button>
        ))}
      </div>
      <small>
        {busy
          ? "Preparing download…"
          : "Exports include the entire batch. PDF uses only the totals and model version."}
      </small>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      <div className="flex flex-wrap gap-3 my-5">
        <input
          type="search"
          className="grow"
          placeholder="Search reviews"
          aria-label="Search reviews"
          value={query}
          onChange={(e) => {
            find(e.target.value);
            turn(0);
          }}
        />
        <select
          aria-label="Sentiment filter"
          value={label}
          onChange={(e) => {
            filter(e.target.value);
            turn(0);
          }}
        >
          {["All", ...Object.keys(data.counts)].map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </div>
      {!results ? (
        <p>Searching…</p>
      ) : (
        <>
          <div className="flex gap-3 items-center flex-wrap">
            <span className="mr-auto">
              {results.matches.toLocaleString()} matching reviews · Page{" "}
              {page + 1} of {Math.max(1, Math.ceil(results.matches / 25))}
            </span>
            <button disabled={!page} onClick={() => turn(page - 1)}>
              Previous
            </button>
            <button
              disabled={(page + 1) * 25 >= results.matches}
              onClick={() => turn(page + 1)}
            >
              Next
            </button>
          </div>
          {results.found.map((r, i) => (
            <div key={i} className="entry">
              <span>{r.text}</span>
              <b className={r.sentiment}>
                {r.sentiment} {pct(r.confidence)}
              </b>
            </div>
          ))}
        </>
      )}
    </section>
  );
}
