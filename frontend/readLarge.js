import Papa from "papaparse";
import { JSONParser } from "@streamparser/json";
import { Unzip, UnzipInflate } from "fflate";
import { SaxesParser } from "saxes";

const fail = (message) => {
  throw Error(message);
};

// Only used in a dedicated worker. Keep UTF-8/16 decoder state between slices.
function slices(file, consume, progress) {
  const reader = new FileReaderSync();
  const step = 65536;
  for (let pos = 0; pos < file.size; pos += step) {
    const bytes = new Uint8Array(
      reader.readAsArrayBuffer(file.slice(pos, pos + step)),
    );
    consume(bytes, pos + step >= file.size);
    progress(Math.min(1, (pos + step) / file.size));
  }
}

function xmlEntry(file, entry, setup, progress) {
  let found = false,
    finished = false,
    total = 0;
  const zip = new Unzip((item) => {
    if (item.name !== entry || found) return;
    found = true;
    const xml = new SaxesParser({ xmlns: true });
    const decoder = new TextDecoder("utf-8", { fatal: true });
    xml.on("doctype", () => fail("Unsupported XML declaration."));
    setup(xml);
    item.ondata = (error, bytes, end) => {
      if (error) throw error;
      total += bytes.length;
      if (total > 200_000_000)
        fail("Office content exceeds 200 MB. Save as CSV or TXT.");
      xml.write(decoder.decode(bytes, { stream: !end }));
      if (end) {
        xml.close();
        finished = true;
      }
    };
    item.start();
  });
  zip.register(UnzipInflate);
  slices(file, (bytes, last) => zip.push(bytes, last), progress);
  if (found && !finished) fail("Incomplete Office document.");
  return found;
}

function office(file, kind, emit, progress) {
  if (file.size > 50_000_000)
    fail("Office files are limited to 50 MB. Export as CSV or TXT.");
  if (kind === "docx") {
    emit(["Sentence"]);
    const ok = xmlEntry(
      file,
      "word/document.xml",
      (xml) => {
        let text = "",
          inside = false;
        xml.on("opentag", (tag) => {
          if (tag.local === "t") inside = true;
        });
        xml.on("text", (part) => {
          if (inside) text += part;
        });
        xml.on("closetag", (tag) => {
          if (tag.local === "t") inside = false;
          if (tag.local === "p") {
            if (text.trim()) emit([text.trim()]);
            text = "";
          }
        });
      },
      progress,
    );
    if (!ok) fail("Cannot find Word paragraphs. Save as TXT.");
    return;
  }
  const strings = [];
  let chars = 0;
  xmlEntry(
    file,
    "xl/sharedStrings.xml",
    (xml) => {
      let text = "",
        inside = false;
      xml.on("opentag", (tag) => {
        if (tag.local === "t") inside = true;
      });
      xml.on("text", (part) => {
        if (inside) text += part;
      });
      xml.on("closetag", (tag) => {
        if (tag.local === "t") inside = false;
        if (tag.local === "si") {
          chars += text.length;
          if (chars > 32_000_000 || strings.length > 1_000_000)
            fail("Too many shared Excel strings. Export to CSV.");
          strings.push(text);
          text = "";
        }
      });
    },
    (v) => progress(v * 0.3),
  );
  let sheetId, entry;
  xmlEntry(
    file,
    "xl/workbook.xml",
    (xml) =>
      xml.on("opentag", (tag) => {
        if (tag.local === "sheet" && !sheetId)
          sheetId = Object.values(tag.attributes).find(
            (a) => a.local === "id",
          )?.value;
      }),
    () => {},
  );
  xmlEntry(
    file,
    "xl/_rels/workbook.xml.rels",
    (xml) =>
      xml.on("opentag", (tag) => {
        if (
          tag.local === "Relationship" &&
          tag.attributes.Id?.value === sheetId
        ) {
          const path = tag.attributes.Target.value;
          entry = path.startsWith("/") ? path.slice(1) : "xl/" + path;
        }
      }),
    () => {},
  );
  let width;
  const ok = xmlEntry(
    file,
    entry || "xl/worksheets/sheet1.xml",
    (xml) => {
      let row = [],
        col,
        type,
        value = "",
        inside = false;
      xml.on("opentag", (tag) => {
        if (tag.local === "row") row = [];
        if (tag.local === "c") {
          const id = tag.attributes.r?.value.match(/^[A-Z]+/)?.[0];
          col = id
            ? [...id].reduce((n, c) => 26 * n + c.charCodeAt(0) - 64, 0) - 1
            : row.length;
          if (col >= 40) fail("Use up to 40 columns.");
          value = "";
          type = tag.attributes.t?.value;
        }
        if (tag.local === "v" || tag.local === "t") inside = true;
      });
      xml.on("text", (part) => {
        if (inside) value += part;
      });
      xml.on("closetag", (tag) => {
        if (tag.local === "v" || tag.local === "t") inside = false;
        if (tag.local === "c" && value !== "") {
          if (type === "s" && strings[Number(value)] === undefined)
            fail("Invalid Excel string reference.");
          row[col] = type === "s" ? strings[Number(value)] : value;
        }
        if (tag.local === "row" && row.length) {
          width ??= row.length;
          if (row.length > width) fail("Check your Excel headers.");
          emit(Array.from({ length: width }, (_, i) => row[i] ?? ""));
        }
      });
    },
    (v) => progress(0.3 + 0.7 * v),
  );
  if (!ok) fail("Cannot read the first worksheet. Export to CSV.");
}

export function readLarge(file, emit, progress) {
  const ext = file.name.split(".").pop().toLowerCase();
  if (["xlsx", "docx"].includes(ext)) return office(file, ext, emit, progress);
  if (!["csv", "tsv", "txt", "json", "jsonl", "ndjson"].includes(ext))
    fail("Unsupported file type.");
  let decoder,
    parser,
    keys,
    carry = "",
    newline,
    delimiter;
  if (ext === "txt") emit(["Sentence"]);
  function record(record) {
    const obj = typeof record === "string" ? { Sentence: record } : record;
    if (!obj || typeof obj !== "object" || Array.isArray(obj))
      fail("Expected flat JSON records or strings.");
    if (!keys) {
      keys = Object.keys(obj);
      emit(keys);
    }
    if (
      Object.keys(obj).length !== keys.length ||
      !keys.every((k) => Object.hasOwn(obj, k))
    )
      fail("JSON fields must match.");
    emit(
      keys.map((k) => {
        if (obj[k] !== null && typeof obj[k] === "object")
          fail("Flatten nested JSON before importing.");
        return String(obj[k] ?? "");
      }),
    );
  }
  slices(
    file,
    (bytes, last) => {
      decoder ??= new TextDecoder(
        bytes[0] === 255 && bytes[1] === 254
          ? "utf-16le"
          : bytes[0] === 254 && bytes[1] === 255
            ? "utf-16be"
            : "utf-8",
        { fatal: true },
      );
      const text = decoder.decode(bytes, { stream: !last });
      if (text.includes("\x00")) fail("Use UTF-8 or UTF-16 text.");
      if (ext === "json") {
        if (!parser) {
          if (!text.trim()) return;
          parser = new JSONParser({
            paths: [text.trimStart().startsWith("[") ? "$.*" : "$.reviews.*"],
            keepStack: false,
            stringBufferSize: 65536,
          });
          parser.onValue = ({ value }) => record(value);
        }
        if (!parser.isEnded || text.trim()) parser.write(text);
        if (last && !parser.isEnded) parser.end();
        return;
      }
      const source = carry + text;
      if (ext === "csv" || ext === "tsv") {
        newline ??= source.match(/\r\n|\n|\r/)?.[0] || "\n";
        delimiter ??=
          ext === "tsv"
            ? "\t"
            : Papa.parse(source, {
                newline,
                preview: 8,
                delimitersToGuess: [",", ";", "\t", "|"],
              }).meta.delimiter;
        const parsed = new Papa.Parser({ delimiter, newline }).parse(
          source,
          0,
          !last,
        );
        if (parsed.errors.some((e) => last || e.row < parsed.data.length))
          fail("Check CSV quoting and column separators.");
        for (const row of parsed.data)
          if (row.length > 1 || row[0] !== "") emit(row);
        carry = last ? "" : source.slice(parsed.meta.cursor);
      } else {
        const lines = source.split(/\r\n|\r|\n/);
        carry = last ? "" : lines.pop();
        for (const line of lines)
          if (line.trim()) {
            if (ext === "txt") emit([line.trim()]);
            else record(JSON.parse(line));
          }
      }
      if (carry.length > 1_000_000)
        fail("A record exceeds 1 MB. Check line endings and quoting.");
    },
    progress,
  );
}
