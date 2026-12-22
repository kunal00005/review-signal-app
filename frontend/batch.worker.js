import { gunzipSync } from "fflate";
import { readLarge } from "./readLarge";
import { classify } from "./linear";
import binaryUrl from "./binary.json.gz?url";
import threeUrl from "./three.json.gz?url";

let chunks = [],
  columns,
  size,
  index,
  labels,
  classes,
  confidence,
  model,
  version,
  counts;
let previous = 0;
function progress(stage, value) {
  if (performance.now() - previous < 130 && value < 1) return;
  previous = performance.now();
  postMessage({ stage, value });
}
function preview(file) {
  if (file.size > 250_000_000) throw Error("Choose a file up to 250 MB.");
  chunks = [];
  size = 0;
  columns = null;
  let block = [],
    chars = 0,
    total = 0;
  const sample = [];
  function flush() {
    if (block.length) {
      const blob = new Blob(["[" + block.join(",") + "]"]);
      total += blob.size;
      if (total > 350_000_000)
        throw Error(
          "Expanded table exceeds 350 MB. Split the file or remove unused columns.",
        );
      chunks.push({ start: size - block.length, blob, length: block.length });
      block = [];
      chars = 0;
    }
  }
  readLarge(
    file,
    (row) => {
      if (!columns) {
        columns = row.map((x) => x.trim());
        if (
          !columns.length ||
          columns.length > 40 ||
          columns.some((x) => !x || x.length > 128) ||
          new Set(columns).size !== columns.length
        )
          throw Error("Use up to 40 unique, nonempty column headers.");
        if (
          columns.includes("Predicted sentiment") ||
          (columns.includes("Score") && columns.includes("Model score"))
        )
          throw Error("Remove existing prediction columns.");
        return;
      }
      if (row.length !== columns.length)
        throw Error("Check the column count in data row " + (size + 1) + ".");
      if (++size > 1_000_000)
        throw Error("Split the file into batches of up to 1,000,000 reviews.");
      if (size <= 3) sample.push(row.map((x) => x.slice(0, 180)));
      const line = JSON.stringify(row);
      block.push(line);
      chars += line.length;
      if (chars >= 256000 || block.length >= 2000) flush();
    },
    (v) => progress("Reading file", v),
  );
  flush();
  if (!size) throw Error("No reviews found. Check the file layout.");
  const names = columns.map((k) => k.toLowerCase().replace(/[^a-z]/g, ""));
  const suggested = [
    "sentence",
    "review",
    "reviewtext",
    "verifiedreviews",
    "text",
    "feedback",
    "comment",
    "comments",
    "content",
    "message",
    "body",
    "description",
  ].find((n) => names.includes(n));
  return {
    local: true,
    columns,
    size,
    sample,
    column:
      columns[names.indexOf(suggested)] ||
      (columns.length === 1 ? columns[0] : null),
  };
}

async function score({ mode, column }) {
  ++searchId;
  index = columns.indexOf(column);
  if (index < 0) throw Error("Select a review column.");
  if (model?.mode !== mode) {
    postMessage({ stage: "Loading model", value: 0 });
    const response = await fetch(mode === "three" ? threeUrl : binaryUrl);
    if (!response.ok)
      throw Error("Model download failed. Retry when connected.");
    const raw = new Uint8Array(await response.arrayBuffer());
    model = JSON.parse(
      new TextDecoder().decode(raw[0] === 31 ? gunzipSync(raw) : raw),
    );
    model.mode = mode;
  }
  version = model.version;
  labels = [...model.labels, "Unknown"];
  classes = new Uint8Array(size);
  confidence = new Float32Array(size);
  counts = {};
  const cache = new Map();
  for (const chunk of chunks) {
    let i = chunk.start;
    for (const row of JSON.parse(await chunk.blob.text())) {
      const text = row[index];
      if (
        !text.trim() ||
        text.length > 5000 ||
        !/[a-z0-9\p{L}\p{N}]/iu.test(text)
      )
        throw Error(
          "Data row " +
            (i + 1) +
            " needs 1 to 5,000 characters of review text.",
        );
      const hit = cache.get(text) || classify(model, text);
      if (text.length <= 512 && cache.size < 4096) cache.set(text, hit);
      classes[i] = hit[0];
      confidence[i] = hit[1];
      const label = labels[hit[0]];
      counts[label] = (counts[label] || 0) + 1;
      i++;
      if (i % 256 === 0) progress("Analyzing reviews", i / size);
    }
    progress("Analyzing reviews", i / size);
  }
  return { local: true, size, counts, version };
}

let searchId = 0;
async function search({ query, label, page }) {
  const id = ++searchId;
  const found = [];
  let matches = 0;
  const needle = query.toLowerCase();
  for (const chunk of chunks) {
    if (id !== searchId) return;
    if (
      !needle &&
      label === "All" &&
      (chunk.start + chunk.length <= page * 25 || found.length >= 25)
    ) {
      matches += chunk.length;
      continue;
    }
    let i = chunk.start;
    for (const row of JSON.parse(await chunk.blob.text())) {
      const sentiment = labels[classes[i]];
      if (
        (label === "All" || label === sentiment) &&
        (!needle || row[index].toLowerCase().includes(needle))
      ) {
        if (matches >= page * 25 && found.length < 25)
          found.push({
            text: row[index],
            sentiment,
            confidence: sentiment === "Unknown" ? null : confidence[i],
          });
        matches++;
      }
      i++;
    }
  }
  return { found, matches };
}

const quote = (v) =>
  '"' +
  String(v)
    .replace(/^\s*[=+\-@]/, (m) => "'" + m)
    .replaceAll('"', '""') +
  '"';
async function save(format, labels, classes, confidence) {
  const csv = format === "csv";
  const header = [
    ...columns,
    "Predicted sentiment",
    columns.includes("Score") ? "Model score" : "Score",
  ];
  const parts = [
    csv
      ? header.map(quote).join(",") + "\r\n"
      : '{"columns":' +
        JSON.stringify(columns) +
        ',"counts":' +
        JSON.stringify(counts) +
        ',"version":' +
        JSON.stringify(version) +
        ',"rows":[',
  ];
  for (const chunk of chunks) {
    let i = chunk.start;
    const output = [];
    for (const row of JSON.parse(await chunk.blob.text())) {
      const sentiment = labels[classes[i]];
      const value = sentiment === "Unknown" ? null : confidence[i];
      output.push(
        csv
          ? [...row, sentiment, value ?? ""].map(quote).join(",") + "\r\n"
          : (i ? "," : "") +
              JSON.stringify({ original: row, sentiment, confidence: value }),
      );
      i++;
    }
    parts.push(new Blob([output.join("")]));
    progress("Preparing download", i / size);
  }
  if (!csv) parts.push("]}");
  return new Blob(parts, { type: csv ? "text/csv" : "application/json" });
}

self.onmessage = async ({ data }) => {
  try {
    const result = await {
      preview: () => preview(data.file),
      score: () => score(data),
      search: () => search(data),
      save: () => save(data.format, labels, classes, confidence),
    }[data.action]();
    postMessage({ id: data.id, result });
  } catch (e) {
    postMessage({
      id: data.id,
      error: e.message || "Could not read file. Try a smaller batch.",
    });
  }
};
