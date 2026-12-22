export async function request(path, options) {
  const res = await fetch("/api/v1/" + path, {
    ...options,
    signal: AbortSignal.timeout(150000),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    throw Object.assign(
      new Error(
        typeof detail === "string"
          ? detail
          : detail?.[0]?.msg || "Request failed. Please try again.",
      ),
      { status: res.status },
    );
  }
  return res.headers.get("content-type")?.includes("pdf")
    ? res.blob()
    : res.json();
}

export const post = (path, data) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });

export function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function csv(data) {
  const rows = [
    [
      ...data.columns,
      "Predicted sentiment",
      data.columns.includes("Score") ? "Model score" : "Score",
    ],
    ...data.rows.map((r, i) => [
      ...data.original[i],
      r.sentiment,
      r.confidence ?? "",
    ]),
  ];
  const quote = (value) =>
    '"' +
    String(value)
      .replace(/^\s*[=+\-@]/, (v) => "'" + v)
      .replaceAll('"', '""') +
    '"';
  download(
    new Blob([rows.map((row) => row.map(quote).join(",")).join("\r\n")], {
      type: "text/csv",
    }),
    "Predictions.csv",
  );
}
