/**
 * axe-core a11y smoke tests on the three pages SPEC §10 calls out as the
 * Lighthouse targets. Fails on `serious` and `critical` violations only —
 * `minor` / `moderate` issues come through as console output but don't
 * block CI (they tend to flag colour-contrast on neutrals that we tune
 * deliberately). Every page is scanned in light and in dark mode
 * (`darkMode: "media"`, so Playwright's colorScheme switches it): the dark
 * palette needs its own contrast check. The animated chapters (brief 27)
 * are scanned at 390 px too, where their phone layouts apply.
 */
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const PAGES = [
  "/",
  "/foundations",
  "/learn",
  "/learn/01-overview",
  "/learn/02-embeddings",
  "/learn/03-attention",
  "/learn/04-ffn",
  "/learn/05-layernorm-residuals",
  "/learn/06-stacking",
  "/learn/07-sampling",
  "/learn/08-kv-cache",
  "/playground",
  "/about",
  "/signin",
  "/training",
  "/training/01-training-loop",
  "/training/02-data-and-tokens",
  "/training/03-objective",
  "/training/04-backprop",
  "/training/05-optimisers",
  "/training/06-learning-rate-and-schedules",
  "/training/07-init-norm-mup",
  "/training/08-stability",
  "/training/09-mixed-precision",
  "/training/10-memory",
  "/training/11-data-parallelism",
  "/training/12-model-parallelism",
  "/training/13-slow-links",
  "/training/14-scaling-laws",
  "/training/15-running-a-real-job",
  "/training/16-after-pretraining",
] as const;

for (const scheme of ["light", "dark", "dark-390"] as const) {
  test.describe(scheme, () => {
    test.use(
      scheme === "dark-390"
        ? { colorScheme: "dark", viewport: { width: 390, height: 900 } }
        : { colorScheme: scheme },
    );
    for (const path of PAGES) {
      test(`a11y (${scheme}): ${path} has no serious or critical violations`, async ({
        page,
      }) => {
        await page.goto(path);
        // Give D3 viz a beat to mount; axe scans the live DOM.
        await page.waitForLoadState("networkidle");

        const results = await new AxeBuilder({ page })
          .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
          .analyze();

        const blocking = results.violations.filter((v) =>
          ["serious", "critical"].includes(v.impact ?? ""),
        );
        if (blocking.length > 0) {
          // eslint-disable-next-line no-console
          console.log(
            "axe blocking violations on",
            path,
            scheme,
            JSON.stringify(blocking, null, 2),
          );
        }
        expect(blocking).toEqual([]);
      });
    }
  });
}
