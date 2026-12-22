import { test, expect } from "@playwright/test";
test.use({
  launchOptions: { channel: process.env.BROWSER_CHANNEL || undefined },
});
test("preview, choose the text field, filter and download", async ({
  page,
}) => {
  test.setTimeout(140000);
  await page.goto(process.env.APP_URL || "http://127.0.0.1:8018", {
    timeout: 100000,
  });
  await page.getByRole("button", { name: "Upload file" }).click();
  await page.getByLabel("Choose review file").setInputFiles({
    name: "reviews.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify([
        { ID: 1, Note: "I love this product" },
        { ID: 2, Note: "It broke after a week" },
      ]),
    ),
  });
  const choose = page.getByLabel("Review column");
  await expect(choose).toBeVisible({ timeout: 15000 });
  await expect(page.getByText("Analyze file")).toBeDisabled();
  await choose.selectOption("Note");
  await expect(page.getByText("I love this product")).toBeVisible();
  await page.getByText("Analyze file").click();
  await expect(page.getByText("2 reviews analyzed")).toBeVisible({
    timeout: 15000,
  });
  await page.getByLabel("Search reviews").fill("love");
  await expect(page.getByText(/1 matching review/)).toBeVisible();
  for (const title of ["Export JSON", "Export CSV", "PDF report"]) {
    const pending = page.waitForEvent("download");
    await page.getByText(title, { exact: true }).click();
    expect(await (await pending).failure()).toBeNull();
  }
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
  await page.getByText("Try sample data").click();
  await expect(choose).toHaveValue("Sentence", { timeout: 15000 });
});
