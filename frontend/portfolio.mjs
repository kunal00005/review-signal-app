import { build } from "vite";
import { mkdir, writeFile, readFile } from "node:fs/promises";
const output = await build({
  publicDir: false,
  define: {"process.env.NODE_ENV":JSON.stringify("production")},
  build: {
    write: false,
    lib: { entry: "Portfolio.jsx", name: "ReviewSignal", formats: ["iife"] },
    cssCodeSplit: false,
  },
});
const files = [output]
  .flatMap((x) => (Array.isArray(x) ? x : [x]))
  .flatMap((x) => x.output);
const css = files
  .filter((f) => f.fileName.endsWith(".css"))
  .map((x) => x.source)
  .join("\n");
const js = files.find((x) => x.type === "chunk").code;
const data = JSON.stringify(
  JSON.parse(await readFile("public/study.json", "utf8")),
).replaceAll("<", "\\u003c");
if (!css || !js) throw new Error("Incomplete build");
await mkdir("../portfolio", { recursive: true });
await writeFile(
  "../portfolio/index.html",
  "<!doctype html>" +
    '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review Signal · NLP experiment</title><style>' +
    css +
    '</style></head><body><div id="root"></div><script>window.studyData=' +
    data +
    ";" +
    js.replace(/<\/script/gi, "<\\/script") +
    "</script></body></html>",
);
