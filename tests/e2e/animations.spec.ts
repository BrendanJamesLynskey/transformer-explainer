/**
 * Every animation plays, pauses, steps, scrubs, resets and answers the
 * keyboard, with no console errors, in light and dark mode at 1280 and
 * 390 px (visual standard §4). Copied from Systolic Arrays Explained, with
 * the pause helper's race fix from Inference Trade-offs Explained.
 */
import { expect, test, type Locator, type Page } from "@playwright/test";

const ANIMATIONS = [
  ["/learn/01-overview", "overview-hero"],
  ["/learn/02-embeddings", "embedding-animation"],
  ["/learn/03-attention", "attention-animation"],
  ["/learn/03-attention", "heads-split-animation"],
  ["/learn/04-ffn", "ffn-animation"],
  ["/learn/05-layernorm-residuals", "layernorm-animation"],
  ["/learn/06-stacking", "stacking-animation"],
  ["/learn/07-sampling", "generation-animation"],
  ["/learn/08-kv-cache", "kv-cache-animation"],
  ["/playground", "playground-generation"],
  // Part 2, Training (brief 29A)
  ["/training/01-training-loop", "training-hero"],
  ["/training/02-data-and-tokens", "bpe-animation"],
  ["/training/03-objective", "objective-animation"],
  ["/training/04-backprop", "backprop-animation"],
  ["/training/05-optimisers", "optim2d-animation"],
  // brief 29B
  ["/training/06-learning-rate-and-schedules", "schedule-animation"],
  ["/training/07-init-norm-mup", "depth-animation"],
  ["/training/08-stability", "attention-growth-animation"],
  ["/training/09-mixed-precision", "rounding-animation"],
  ["/training/10-memory", "memory-animation"],
  // brief 29C
  ["/training/11-data-parallelism", "ring-animation"],
  ["/training/12-model-parallelism", "pipeline-animation"],
  ["/training/13-slow-links", "demo-animation"],
  ["/training/14-scaling-laws", "isoflop-animation"],
  ["/training/15-running-a-real-job", "goodput-animation"],
  ["/training/16-after-pretraining", "sft-animation"],
] as const;

async function step(fig: Locator): Promise<number> {
  return Number(await fig.getAttribute("data-step"));
}

async function pause(fig: Locator): Promise<void> {
  // the visibility observer may start the animation just after it scrolls
  // into view: pause until it stays paused (a user pause is never undone).
  // The race fix from Inference Trade-offs Explained (brief 20C).
  await expect(async () => {
    if ((await fig.getAttribute("data-playing")) === "true")
      await fig.getByTestId("play").click();
    await fig.page().waitForTimeout(300);
    expect(await fig.getAttribute("data-playing")).toBe("false");
  }).toPass({ timeout: 15_000 });
}

function errors(page: Page): string[] {
  const out: string[] = [];
  page.on("pageerror", (e) => out.push(`pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") out.push(`console: ${m.text()}`);
  });
  return out;
}

for (const scheme of ["light", "dark"] as const) {
  for (const width of [1280, 390]) {
    test.describe(`${scheme} @ ${width}px`, () => {
      test.use({ colorScheme: scheme, viewport: { width, height: 900 } });
      for (const [path, id] of ANIMATIONS) {
        test(`${id} plays, steps, scrubs and resets`, async ({ page }) => {
          const errs = errors(page);
          // These tests click every control many times; each click is an
          // analytics event, and /api/events allows 60 a minute per IP
          // (429 after that, a console error). Analytics have their own
          // e2e tests (admin.spec.ts), so answer them here without the
          // server.
          await page.route("**/api/events", (r) =>
            r.fulfill({ json: { ok: true, data: { written: 0 } } }),
          );
          await page.goto(path);
          // every widget on the page has loaded (and laid out) first
          await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
          const fig = page.getByTestId(id);
          await expect(fig).toBeVisible({ timeout: 30_000 });
          await fig.scrollIntoViewIfNeeded();
          // it plays (it may already be playing: it starts when visible)
          await pause(fig);
          await fig
            .getByRole("button", { name: "Reset to the first step" })
            .click();
          expect(await step(fig)).toBe(0);
          await fig.getByTestId("play").click();
          await expect(fig).toHaveAttribute("data-playing", "true");
          await expect
            .poll(() => step(fig), { timeout: 8000 })
            .toBeGreaterThan(0);
          await pause(fig);
          // steps forward and back
          const s0 = await step(fig);
          const scrub = fig.getByTestId("scrub");
          const max = Number(await scrub.getAttribute("max"));
          if (s0 >= max)
            await fig.getByRole("button", { name: "Step back" }).click();
          const s1 = await step(fig);
          await fig.getByRole("button", { name: "Step forward" }).click();
          expect(await step(fig)).toBe(s1 + 1);
          await fig.getByRole("button", { name: "Step back" }).click();
          expect(await step(fig)).toBe(s1);
          // scrubs, and the caption follows
          const before = await fig.getByTestId("caption").textContent();
          await scrub.fill(String(max));
          expect(await step(fig)).toBe(max);
          await expect(fig.getByTestId("caption")).not.toHaveText(before ?? "");
          // keyboard: arrows step, Home resets, Space plays
          await fig.focus();
          await page.keyboard.press("ArrowLeft");
          expect(await step(fig)).toBe(max - 1);
          await page.keyboard.press("Home");
          expect(await step(fig)).toBe(0);
          await page.keyboard.press("ArrowRight");
          expect(await step(fig)).toBe(1);
          await page.keyboard.press(" ");
          await expect(fig).toHaveAttribute("data-playing", "true");
          await page.keyboard.press(" ");
          await expect(fig).toHaveAttribute("data-playing", "false");
          // speed and reset
          await fig.getByRole("combobox", { name: "Speed" }).selectOption("4");
          await fig
            .getByRole("button", { name: "Reset to the first step" })
            .click();
          expect(await step(fig)).toBe(0);
          // controls are at least 44 px tall (touch targets)
          const box = await fig.getByTestId("play").boundingBox();
          expect(box!.height).toBeGreaterThanOrEqual(44);
          const overflow = await page.evaluate(
            () =>
              document.scrollingElement!.scrollWidth -
              document.scrollingElement!.clientWidth,
          );
          expect(overflow).toBeLessThanOrEqual(0);
          expect(errs).toEqual([]);
        });
      }
    });
  }
}

test.describe("reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });
  for (const [path, id] of ANIMATIONS) {
    test(`${id} does not play by itself`, async ({ page }) => {
      await page.goto(path);
      await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
      const fig = page.getByTestId(id);
      await expect(fig).toBeVisible({ timeout: 30_000 });
      await fig.scrollIntoViewIfNeeded();
      await page.waitForTimeout(2500);
      await expect(fig).toHaveAttribute("data-playing", "false");
      expect(await step(fig)).toBe(0);
      // stepping still works
      await fig.getByRole("button", { name: "Step forward" }).click();
      expect(await step(fig)).toBe(1);
    });
  }
});

test("the KV cache animation's counter follows the cache", async ({ page }) => {
  await page.route("**/api/events", (r) =>
    r.fulfill({ json: { ok: true, data: { written: 0 } } }),
  );
  await page.goto("/learn/08-kv-cache");
  await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
  const fig = page.getByTestId("kv-cache-animation");
  await expect(fig).toBeVisible({ timeout: 30_000 });
  await fig.scrollIntoViewIfNeeded();
  await pause(fig);
  const reset = fig.getByRole("button", { name: "Reset to the first step" });
  const forward = fig.getByRole("button", { name: "Step forward" });
  await reset.click();
  // empty cache
  await expect(fig.getByTestId("kv-positions")).toHaveText("0");
  await expect(fig.getByTestId("kv-bytes")).toHaveText("0");
  // prefill: the 3-character prompt writes 3 positions at once,
  // 3 x 256 bytes (2 x 2 blocks x 2 heads x 8 numbers x 4 bytes each)
  await forward.click();
  await expect(fig.getByTestId("kv-positions")).toHaveText("3");
  await expect(fig.getByTestId("kv-bytes")).toHaveText("768");
  await expect(fig.getByTestId("kv-0-0-K-col-2")).toHaveAttribute(
    "data-fresh",
    "true",
  );
  // the read step: nothing is written, the query's weights appear
  await forward.click();
  await expect(fig.getByTestId("kv-bytes")).toHaveText("768");
  await expect(fig.getByTestId("kv-attn-0-0-2")).toBeVisible();
  // decode: one more column, 256 more bytes
  await forward.click();
  await expect(fig.getByTestId("kv-positions")).toHaveText("4");
  await expect(fig.getByTestId("kv-bytes")).toHaveText("1,024");
  await expect(fig.getByTestId("kv-0-0-K-col-3")).toHaveAttribute(
    "data-fresh",
    "true",
  );
  // the cache beats recomputing: 4 positions of work against 3 + 4
  await expect(fig.getByTestId("kv-work")).toContainText("with the cache 4");
  await expect(fig.getByTestId("kv-work")).toContainText("without it 7");
  // a new prompt restarts from the empty cache
  await fig.getByRole("textbox", { name: "Cache prompt" }).fill("hello");
  await expect(fig.getByTestId("kv-positions")).toHaveText("0");
  await forward.click();
  await expect(fig.getByTestId("kv-positions")).toHaveText("5");
  await reset.click();
  expect(await step(fig)).toBe(0);
  await expect(fig.getByTestId("kv-positions")).toHaveText("0");
});

test("animations play when scrolled into view and pause when scrolled away", async ({
  page,
}) => {
  await page.goto("/learn/03-attention");
  const fig = page.getByTestId("attention-animation");
  await fig.scrollIntoViewIfNeeded();
  await expect(fig).toHaveAttribute("data-playing", "true");
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await expect(fig).toHaveAttribute("data-playing", "false");
});

test("touching the scrub bar pauses, even on the step already shown", async ({
  page,
}) => {
  await page.goto("/learn/03-attention");
  const fig = page.getByTestId("attention-animation");
  await fig.scrollIntoViewIfNeeded();
  await expect(fig).toHaveAttribute("data-playing", "true");
  const before = await step(fig);
  await fig.getByTestId("scrub").dispatchEvent("pointerdown");
  await expect(fig).toHaveAttribute("data-playing", "false");
  // pausing did not move the animation
  expect(await step(fig)).toBeGreaterThanOrEqual(before);
});

test.describe("phone labels", () => {
  test.use({ viewport: { width: 390, height: 900 } });
  for (const [path, id] of ANIMATIONS) {
    test(`${id}: every SVG label is at least 11 px on a 390 px screen`, async ({
      page,
    }) => {
      await page.goto(path);
      await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
      const fig = page.getByTestId(id);
      await fig.scrollIntoViewIfNeeded();
      // let the size observer settle
      await page.waitForTimeout(300);
      const sizes = await fig.evaluate((el) =>
        [...el.querySelectorAll("svg text")]
          .filter((t) => (t.textContent ?? "").trim().length > 0)
          .map((t) => {
            const css = parseFloat(getComputedStyle(t).fontSize);
            const ctm = (t as SVGGraphicsElement).getScreenCTM();
            // the scale of the transform (rotated labels included)
            const k = ctm ? Math.hypot(ctm.a, ctm.b) : 1;
            return { text: t.textContent, px: css * k };
          }),
      );
      const small = sizes.filter((s) => s.px < 10.95);
      expect(small).toEqual([]);
    });
  }
});

test("the heads animation cuts the vector into slices and joins the outputs", async ({
  page,
}) => {
  await page.route("**/api/events", (r) =>
    r.fulfill({ json: { ok: true, data: { written: 0 } } }),
  );
  await page.goto("/learn/03-attention");
  await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
  const fig = page.getByTestId("heads-split-animation");
  await expect(fig).toBeVisible({ timeout: 30_000 });
  await fig.scrollIntoViewIfNeeded();
  await pause(fig);
  const reset = fig.getByRole("button", { name: "Reset to the first step" });
  const forward = fig.getByRole("button", { name: "Step forward" });
  await reset.click();
  expect(await step(fig)).toBe(0);
  // the stream only: no slices yet, the update row is empty
  await expect(fig.getByTestId("heads-slices")).toHaveCount(0);
  await expect(fig.getByTestId("heads-out")).toHaveAttribute(
    "data-filled",
    "false",
  );
  // project, then split: two slices of 8
  await forward.click();
  await forward.click();
  await expect(fig.getByTestId("heads-slice-0")).toBeVisible();
  await expect(fig.getByTestId("heads-slice-1")).toBeVisible();
  // attend: each head has its weights and output
  await forward.click();
  await expect(fig.getByTestId("heads-attn-0")).toHaveAttribute(
    "data-filled",
    "true",
  );
  await expect(fig.getByTestId("heads-out")).toHaveAttribute(
    "data-filled",
    "true",
  );
  // join, then W_o
  await forward.click();
  await expect(fig.getByTestId("heads-joined-slices")).toBeVisible();
  await forward.click();
  await expect(fig.getByTestId("heads-update")).toBeVisible();
  // the vector toggle restarts from the first step
  await fig.getByRole("combobox", { name: "Heads vector" }).selectOption("V");
  expect(await step(fig)).toBe(0);
  await reset.click();
  expect(await step(fig)).toBe(0);
});

test("the KV cache grids are labelled and the newest column is outlined", async ({
  page,
}) => {
  await page.route("**/api/events", (r) =>
    r.fulfill({ json: { ok: true, data: { written: 0 } } }),
  );
  await page.goto("/learn/08-kv-cache");
  await expect(page.locator("[data-pending-widget]")).toHaveCount(0);
  const fig = page.getByTestId("kv-cache-animation");
  await expect(fig).toBeVisible({ timeout: 30_000 });
  await fig.scrollIntoViewIfNeeded();
  await pause(fig);
  await fig.getByRole("button", { name: "Reset to the first step" }).click();
  // the axes are named from the first step
  await expect(fig.getByTestId("kv-row-axis-0-0-K")).toHaveText("8 numbers");
  await expect(fig.getByTestId("kv-col-axis-0-0-K")).toContainText("positions");
  await expect(fig.getByTestId("kv-callout-K")).toHaveCount(0);
  // after the prefill the last of the 3 columns is outlined and called out
  await fig.getByRole("button", { name: "Step forward" }).click();
  await expect(fig.getByTestId("kv-newest-0-0-K")).toBeVisible();
  await expect(fig.getByTestId("kv-callout-K")).toContainText(
    "one token's key",
  );
  await expect(fig.getByTestId("kv-attn-label-0-0")).toContainText(
    "one weight per cached position",
  );
});

test("the cache-grid diagram lists every head and the byte sums", async ({
  page,
}) => {
  await page.goto("/learn/08-kv-cache");
  const d = page.getByTestId("kv-grids-diagram");
  await d.scrollIntoViewIfNeeded();
  await expect(d.getByTestId("kv-diagram-head-1-1")).toBeVisible();
  await expect(d).toContainText("256 B per position");
  await expect(d).toContainText("128 KiB per token");
  await expect(d).toContainText("32 query heads");
});
