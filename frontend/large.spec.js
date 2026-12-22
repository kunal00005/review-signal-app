import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
test.use({
  launchOptions: { channel: process.env.BROWSER_CHANNEL || undefined },
});
const base = process.env.APP_URL || "http://127.0.0.1:8018";
async function start(page) {
  await page.goto(base, { timeout: 120000 });
  await page.getByRole("button", { name: "Upload file" }).click();
}
async function submit(page, file, count) {
  await page.getByLabel("Choose review file").setInputFiles(file);
  const analyze = page.getByRole("button", { name: "Analyze file" });
  await expect(analyze.or(page.getByRole("alert"))).toBeVisible({
    timeout: 120000,
  });
  await expect(page.getByRole("alert")).toHaveCount(0);
  await analyze.click();
  await expect(
    page
      .getByText(count.toLocaleString("en-US") + " reviews analyzed")
      .or(page.getByRole("alert")),
  ).toBeVisible({ timeout: 300000 });
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(page.getByText(/Processed on this device/)).toBeVisible();
}
const sample = (name, text) => ({
  name,
  mimeType: "text/plain",
  buffer: Buffer.from(text),
});
test("large file preview, scoring, filters and downloads", async ({ page }) => {
  test.setTimeout(180000);
  const sent = [];
  page.on("request", (req) => {
    if (req.method() === "POST") sent.push(new URL(req.url()).pathname);
  });
  await start(page);
  await page.getByLabel("Classification mode").selectOption("three");
  await submit(
    page,
    sample(
      "reviews.csv",
      "id,Review\r\n" +
        '1,"Excellent sound, très bien!\nGreat service"\r\n2,Terrible sound\r\n'.repeat(
          17000,
        ),
    ),
    34000,
  );
  expect(sent).toEqual([]);
  await page.getByLabel("Search reviews").fill("terrible");
  await expect(page.getByText(/17,000 matching/)).toBeVisible();
  await page.getByText("Next", { exact: true }).click();
  await expect(page.getByText(/Page 2 of/)).toBeVisible();
  for (const label of ["Export CSV", "Export JSON", "PDF report"]) {
    const next = page.waitForEvent("download");
    await page.getByText(label, { exact: true }).click();
    const path = await (await next).path();
    const content = await readFile(path, "utf8");
    if (label === "Export JSON") {
      const data = JSON.parse(content);
      expect(data.rows.length).toBe(34000);
      expect(data.rows[0].original[1]).toContain("très bien!");
      expect(data.rows[1].sentiment).toBe("Negative");
    } else if (label === "Export CSV")
      expect(content.match(/Terrible sound/g).length).toBe(17000);
    else expect(content.startsWith("%PDF")).toBeTruthy();
  }
  expect(sent).toEqual(["/api/v1/report/counts"]);
});
test("small file over the row limit falls back and can be cleared", async ({
  page,
}) => {
  await start(page);
  await submit(
    page,
    sample("reviews.txt", "Excellent sound\n".repeat(5001)),
    5001,
  );
  await page.getByText("Clear file").click();
  await expect(page.getByText("Try sample data")).toBeVisible();
});
test("streamed JSON and delimited text", async ({ page }) => {
  await start(page);
  await page.getByLabel(/Always process files/).check();
  for (const [ext, text] of [
    ["json", JSON.stringify(Array(5500).fill({ review: "Great quality" }))],
    ["jsonl", '{"review":"Great quality"}\n'.repeat(5500)],
    ["tsv", "ID\tFeedback\n" + "1\tGreat quality\n".repeat(5500)],
  ]) {
    await submit(page, sample("test." + ext, text), 5500);
  }
});
test("device capacity check", async ({ page }) => {
  test.skip(!process.env.BATCH_FIXTURES, "Local fixture directory required");
  test.setTimeout(540000);
  await start(page);
  await page.getByLabel(/Always process files/).check();
  for (const name of ["test.xlsx", "test.docx", "test.csv"]) {
    const t = Date.now();
    await submit(
      page,
      process.env.BATCH_FIXTURES + "/" + name,
      name === "test.csv" ? 1000000 : 6200,
    );
    await expect(page.getByText(/matching reviews/)).toBeVisible();
    console.log(name, (Date.now() - t) / 1000);
  }
});

test("row cap and cancellation leave the next import usable", async ({
  page,
}) => {
  test.setTimeout(120000);
  await start(page);
  await page
    .getByLabel("Choose review file")
    .setInputFiles(sample("too-many.txt", "ok\n".repeat(1000001)));
  await expect(page.getByRole("alert")).toContainText("1,000,000", {
    timeout: 50000,
  });
  await page
    .getByLabel("Choose review file")
    .setInputFiles(sample("stop.txt", "Very good sound\n".repeat(200000)));
  await page.getByRole("button", { name: "Cancel" }).click({ timeout: 3000 });
  await expect(page.getByText("Try sample data")).toBeEnabled();
  await page.getByText("Try sample data").click();
  await expect(page.getByLabel("Review column")).toHaveValue("Sentence", {
    timeout: 10000,
  });
});
