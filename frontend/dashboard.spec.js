import { test, expect } from "@playwright/test";
test("audit results, responsive design and hybrid inference", async ({
  page,
}) => {
  test.setTimeout(180000);
  const base = process.env.APP_URL || "http://127.0.0.1:8018";
  await page.goto(base);
  await page.getByRole("button", { name: "Case study" }).click();
  await expect(page.getByText("Kept as experimental")).toBeVisible();
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: "../docs/study.png", fullPage: true });
  await page.getByText("Trial 1 · 2020").click();
  await expect(page.getByText("Rejected for recall loss")).toBeVisible();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
  await page.getByText("Trial 2 · 2019").click();
  if (await page.getByText("Try the hybrid model").count()) {
    await page.getByText("Try the hybrid model").click();
    await page.getByRole("button", { name: "Analyze sentiment" }).click();
    await expect(page.getByText(/Relative decision scores/)).toBeVisible({
      timeout: 150000,
    });
    await expect(page.locator(".entry")).toHaveCount(4);
  }
});
test.use({
  launchOptions: { channel: process.env.BROWSER_CHANNEL || undefined },
});
test("review, CSV, metrics and history", async ({ page }) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(process.env.APP_URL || "http://127.0.0.1:8018");
  await page.getByRole("button", { name: "Negative", exact: true }).click();
  await page.getByRole("button", { name: "Analyze sentiment" }).click();
  await expect(page.locator(".hero")).toHaveText("Negative");
  await page.getByText("Upload file").click();
  await page
    .locator("input[type=file]")
    .setInputFiles("../Data/SentimentBulk.csv");
  await page.getByText("Analyze file").click();
  await expect(page.getByText("7 reviews", { exact: true })).toBeVisible();
  await page.getByText("Models", { exact: true }).click();
  await expect(page.getByText("Negative recall").first()).toBeVisible();
  await page.getByText("History", { exact: true }).click();
  const persist = page.getByLabel(/Keep the last 20 reviews/);
  await expect(persist).not.toBeChecked();
  await persist.check();
  await page.reload();
  await page.getByText("History", { exact: true }).click();
  await expect(persist).toBeChecked();
  await expect(page.locator(".entry")).toHaveCount(1);
  await persist.uncheck();
  await page.locator(".entry").first().click();
  await expect(page.locator(".hero")).toHaveText("Negative");
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: "../docs/dashboard.png", fullPage: true });
  await page.getByLabel("Toggle dark mode").click();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
  expect(errors).toEqual([]);
});

test("compare recall and inspect errors on both test sets", async ({
  page,
}) => {
  const base = process.env.APP_URL || "http://127.0.0.1:8018";
  const response = await page.request.get(
    base + "/api/v1/model/info?mode=three",
  );
  const info = await response.json();
  test.skip(!info.comparison, "Expanded artifacts not installed");
  await page.goto(base);
  await page.getByText("Models", { exact: true }).click();
  await page.getByLabel("Classification mode").selectOption("three");
  await page
    .getByLabel("Rank models by")
    .selectOption({ label: "Neutral recall" });
  await page.getByRole("button", { name: /BERT · recall tuned/ }).click();
  await expect(page.locator(".selected h2")).toHaveText("BERT · recall tuned");
  await expect(page.locator(".matrix tbody tr")).toHaveCount(3);
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: "../docs/comparison.png", fullPage: true });
  await page.getByRole("button", { name: "Electronics" }).click();
  await expect(page.getByText("250 held-out reviews")).toBeVisible();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
});

test("compare one review using real BERT and the English model", async ({
  page,
}) => {
  test.setTimeout(180000);
  page.setDefaultTimeout(12000);
  const base = process.env.APP_URL || "http://127.0.0.1:8018";
  const info = await (
    await page.request.get(base + "/api/v1/model/info?mode=three")
  ).json();
  test.skip(
    !info.multilingual || !info.bert_weights,
    "Optional models not installed",
  );
  await page.goto(base);
  await page.getByLabel("Classification mode").selectOption("three");
  await page.getByLabel("Model", { exact: true }).selectOption("bert-tuned");
  await page.getByText("Mixed", { exact: true }).click();
  await page.getByLabel("Compare predictions with BERT").check();
  await page.getByRole("button", { name: "Analyze sentiment" }).click();
  await expect(page.getByText("Same review across models")).toBeVisible({
    timeout: 150000,
  });
  await expect(page.locator(".entry")).toHaveCount(info.hybrid ? 4 : 3);
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: "../docs/side-by-side.png", fullPage: true });
});
