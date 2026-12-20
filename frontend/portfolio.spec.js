import { test, expect } from "@playwright/test";
import { pathToFileURL } from "node:url";
test.use({
  launchOptions: { channel: process.env.BROWSER_CHANNEL || undefined },
});
test("offline report works without an API", async ({ page }) => {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.context().setOffline(true);
  await page.goto(pathToFileURL("../portfolio/index.html").href);
  await expect(page.getByText("Kept as experimental")).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Try live predictions" }),
  ).toHaveAttribute("href", "https://kunal-reviews.onrender.com/");
  await expect(page.locator(".queue circle")).toHaveCount(1000);
  await expect(page.locator(".qChart strong")).toHaveText("41.1%");
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: "../docs/simulator.png" });
  await page.getByRole("button", { name: "Tuned BERT", exact: true }).click();
  await expect(page.locator(".qChart strong")).toHaveText("40.8%");
  await page.getByRole("slider").press("Home");
  await expect(page.locator(".qChart strong")).toHaveText("2.7%");
  await page.getByText("Reset to study mix").click();
  await page.setViewportSize({ width: 375, height: 812 });
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.getByRole("button", { name: "Three classes" }).click();
  await expect(page.locator(".matrix tbody tr")).toHaveCount(3);
  await page.getByRole("button", { name: "Binary" }).click();
  await expect(page.locator(".matrix tbody tr")).toHaveCount(2);
  expect(errors).toEqual([]);
});
