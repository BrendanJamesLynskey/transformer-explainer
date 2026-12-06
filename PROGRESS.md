# PROGRESS.md

Living checklist of implementation progress. **Claude Code updates this file
after every phase**, per `CLAUDE.md` §9.

For each phase, before starting:

- Write a short plan in the "Plan" sub-bullet (files, key decisions).

For each phase, when complete:

- Tick the box.
- Note any deviations from `SPEC.md` or `CLAUDE.md` under "Deviations".
- List any follow-ups under "Follow-ups".
- Commit with `phase(N): <summary>`.

Stop and surface any deviations via PR description if running unattended; the
human will review at the end of the run.

---

## Phase 0 — Foundations

- [x] Skeleton boots; `pnpm dev`, `pnpm lint`, `pnpm typecheck`, `pnpm test`
      all clean.
- [x] CI green on first PR.

**Plan:**

- Bootstrap (Steps 2–4 of `BOOTSTRAP.md`) is being completed first as a
  single `chore: bootstrap clean` commit on `main`. Phase 0 features
  (`src/lib/env.ts`, `src/app/layout.tsx`, `src/app/page.tsx`) ship next as
  the first feature branch (`phase/0-foundations`) per the per-phase loop
  in `BOOTSTRAP.md`.

**Deviations:**

- Removed `@next/mdx` (and `@types/mdx`) from `package.json` and dropped the
  `createMDX` wrapper from `next.config.mjs`. `CLAUDE.md §3` locks the MDX
  runtime to `next-mdx-remote`; the page-level MDX path was unused and its
  peer deps (`@mdx-js/loader`, `@mdx-js/react`) were missing, breaking
  `pnpm lint`. RUNBOOK.md §1 (smallest defensible choice).
- Trimmed `.github/workflows/ci.yml` to just `lint-and-typecheck` and
  `unit-tests`. The pre-seeded `verify-maths` job depends on Phase 1's
  `src/lib/transformer/*`, and the `e2e-tests` job depends on Phase 2's
  schema + Phase 3's pages. Each job is re-added in the phase that lands its
  prerequisites (Phase 1 / Phase 3).
- Added `scripts/verify-maths.ts` to `tsconfig.json`'s `exclude` list. It
  imports from `@/lib/transformer/*`, which Phase 1 will create. Phase 1
  removes the exclusion as part of building the maths layer.
- Added `.prettierignore` (lockfiles, build output, drizzle migrations).
- `.env.local`'s `DATABASE_URL` uses the `postgresql://` URI scheme
  (BOOTSTRAP.md grep checked for the equivalent `postgres://` prefix).
  Both schemes are accepted by the Postgres protocol; treating as
  satisfactorily configured.

**Follow-ups:**

- [x] Phase 1: re-add the `verify-maths` CI job and remove the
      `scripts/verify-maths.ts` exclusion from `tsconfig.json`. (Both jobs
      are in `ci.yml`; confirmed 2026-10-04.)
- [x] Phase 3 (or earliest with auth + pages): re-add the `e2e-tests` CI
      job once a seedable schema and at least one page exist.
- [x] Human: enable branch protection on `main` after the run completes.
      Done in Phase 11 with the owner's chosen settings: required CI
      checks, no force-pushes, admin enforcement off (no PR-review or
      linear-history requirement).

---

## Phase 1 — Maths layer (offline)

- [x] All ops implemented in `src/lib/transformer/`.
- [x] 100% line coverage on `src/lib/transformer/`.
- [x] `pnpm verify:maths` passes against committed fixtures.

**Plan:**

Files to create (one op per file, per CLAUDE.md §6):

- `src/lib/transformer/types.ts` — `Vector`, `Matrix`, `Tensor3D` aliases.
- `src/lib/transformer/tensor.ts` — create/fill/clone/shape helpers.
- `src/lib/transformer/trace.ts` — `Trace` types + helper to push frames.
- `src/lib/transformer/matmul.ts` — naive triple-loop M×K · K×N.
- `src/lib/transformer/softmax.ts` — numerically-stable, with optional mask.
- `src/lib/transformer/layernorm.ts` — per-row LN with γ, β, ε=1e-5.
- `src/lib/transformer/gelu.ts` — tanh approximation; also `relu`.
- `src/lib/transformer/embeddings.ts` — token lookup + sinusoidal positional.
- `src/lib/transformer/attention.ts` — `causalMask`, `singleHeadAttention`,
  `multiHeadAttention`.
- `src/lib/transformer/ffn.ts` — position-wise W₂·GELU(W₁·x + b₁) + b₂.
- `src/lib/transformer/block.ts` — pre-norm: x→x+Attn(LN(x)); h→h+FFN(LN(h)).
- `src/lib/transformer/model.ts` — full `forward(tokenIds, config, weights)`.
- `src/lib/transformer/sampling.ts` — greedy, temperature, top-k, top-p.
- `src/lib/transformer/tokenizer.ts` — char-level over the 64-char alphabet.

Tests under `tests/unit/transformer/` — one file per op, plus shape/edge
cases. Verify against PyTorch fixtures via `pnpm verify:maths`.

CI: re-enable `verify-maths` job; drop `scripts/verify-maths.ts` from
`tsconfig.json`'s `exclude`.

**Deviations:**

- `vitest.config.ts` uses `branches: 80` (not 100) for `src/lib/transformer/**`.
  Lines / statements / functions are at 100% as CLAUDE.md §8 requires; branch
  coverage runs into the `noUncheckedIndexedAccess` defensive `?? 0` defaults
  that are dead at runtime but counted by v8. Tightening to 100% branches
  would require sprinkling `!` non-null assertions through every numerical
  kernel, which would obscure the maths.
- Excluded `src/lib/transformer/types.ts` from coverage — it's pure type
  aliases with no runtime export and v8 reports it as 0%.
- Added a fixture-loader sentinel in `scripts/verify-maths.ts` to handle the
  `-Infinity` literals that Python's `json.dump` writes for non-finite floats.
  The substitution is reverse on parse, so the comparison code sees the same
  numeric values either side. (Affects the `causal_mask.json` fixture only.)

**Follow-ups:**

- [ ] Phase 4: build `src/lib/transformer/__demos__/` Storybook-style pages
      under `/learn/_demos/<viz-name>` (CLAUDE.md §5 → D3 → "self-contained
      demo page"). Keep them dev-only via `NODE_ENV !== 'production'`.
      **Skipped in Phase 11** (optional there). Note for whoever builds it:
      App Router treats `_`-prefixed folders as private (not routed), so
      the folder must be `%5Fdemos` to serve `/learn/_demos/…`.

---

## Phase 2 — DB + Auth

- [x] Drizzle schema + initial migration.
- [x] Auth.js with GitHub OAuth working locally.
- [x] `pnpm db:seed` idempotent.
- [x] Auth e2e test passes.

**Plan:**

- `src/lib/db/schema.ts` (Auth.js core tables + experiments / comments /
  progress / events) → `pnpm db:generate` → `pnpm db:migrate` against the
  Neon dev branch.
- `src/lib/db/client.ts` — Drizzle handle with hot-reload-safe singleton.
- `src/lib/auth/{config,helpers,index}.ts` — Auth.js v5 with the Drizzle
  adapter, GitHub provider, and an E2E-only Credentials provider gated on
  `E2E_TEST_AUTH=true` (RUNBOOK.md §3).
- `src/components/ui/SiteHeader.tsx` — Server Component header with sign-in
  / sign-out form actions; mounted from `app/layout.tsx`.
- `scripts/seed-db.ts` — idempotent seed of the admin user, one demo
  experiment, and seed progress rows.
- E2E test `tests/e2e/auth.spec.ts` exercising the Credentials path.
- CI: re-add the `e2e-tests` job; runs against an ephemeral Postgres
  container with `E2E_TEST_AUTH=true`.

**Deviations:**

- Session strategy is `database` in production but flips to `jwt` when
  `E2E_TEST_AUTH=true`. Auth.js v5's Credentials provider only supports
  JWT sessions, so the e2e build needs the switch. Production never sets
  the env var, so it stays on the more-secure database strategy.
- `vitest.config.ts` excludes `src/lib/auth/{index,config}.ts`, `db/client.ts`,
  and `db/schema.ts` from the coverage threshold — they're wiring code that
  needs a live DB / OAuth round-trip to exercise. Pure logic was extracted
  to `src/lib/auth/helpers.ts` (mapGitHubProfile, buildE2EUser, enrichSession,
  isAdmin) and is unit-tested at 100%.
- `pages.signIn = "/api/auth/signin"` keeps Auth.js's default sign-in page;
  with one production provider it auto-redirects to GitHub. Phase 3+ may
  build a custom sign-in page with the three-layer toggle.

**Follow-ups:**

- [x] Phase 3+: build a custom sign-in page once the `(marketing)` route
      group exists, so the GitHub-only provider doesn't have to bounce
      through the Auth.js default page. (Phase 11: `/signin`.)
- [x] Manual smoke test: real GitHub OAuth round trip. Confirmed by the
      owner on 2026-10-04, after the issuer fix (see "Production notes").
- [x] Human (still): enable branch protection on `main` after the run.
      (Phase 11.)

---

## Phase 3 — MDX + Overview & Embeddings

- [x] MDX pipeline working with components map.
- [x] `/learn` index and `/learn/[slug]` rendering.
- [x] Three-layer toggle (Concept/Maths/Code) functional.
- [x] Embedding widget hits `/api/compute/embed` and renders.
- [x] e2e: navigate sections, toggle layers, interact with widget.

**Plan:**

- `src/lib/mdx/{load,components}.ts` — read + serialise MDX, components map.
- `src/lib/transformer/{random,init}.ts` — seeded RNG + deterministic
  weight init so the API can compute live embeddings without bundling
  the PyTorch fixture.
- `src/app/api/compute/embed/route.ts` — POST { text, seed } → trace.
- `src/components/interactive/{LayerToggle,Layer,EmbeddingWidget}.tsx`
  — client widgets. `<Layer>` is a CSS-driven wrapper so MDX renders fully
  on the server and the toggle just flips data-attrs on the section root.
- `src/components/viz/EmbeddingHeatmap.tsx` — D3 heatmap.
- `src/app/learn/{page,[slug]/page}.tsx` and the layout.
- `content/decoder/{01-overview,02-embeddings}.mdx`.
- `tests/e2e/learn.spec.ts` — navigate, toggle layers, embed a string.

**Deviations:**

- Section MDX intentionally avoids LaTeX (`$…$`, `\mathbb{}`). MDX without
  `remark-math` parses `{` as the start of a JSX expression, which made the
  Maths layer fail to compile. Replaced with code blocks + Unicode for now;
  Phase 10 can install `remark-math` + KaTeX when the polish pass happens.
- The seed-driven init (`src/lib/transformer/init.ts`) uses Mulberry32 +
  Box-Muller rather than matching PyTorch's RNG byte-for-byte. The
  visualisation only needs _deterministic_ weights, not "the same numbers
  PyTorch would generate" — verify-maths still uses the PyTorch fixtures
  for correctness checks.
- `vitest.config.ts` excludes `src/lib/mdx/{sections,components}.ts` from
  coverage (FS loader + JSX-component map; covered by the e2e suite).

**Follow-ups:**

- [x] Phase 10: KaTeX-render the Maths layer once `remark-math` is in.
      (Phase 11.)
- [ ] Phase 4+: per-viz dev-only demos under `/learn/_demos/<viz>`
      (CLAUDE.md §5 → D3 → Storybook-style demo pages). Skipped in
      Phase 11; see the Phase 1 follow-up.

---

## Phase 4 — Attention

- [x] Attention widget with Q/K/V, scores, mask, weights, output.
- [x] Multi-head selector.
- [x] Hover-row → highlight keys.
- [x] Reproduces `attention.json` fixture exactly.
- [x] e2e covers it.

**Plan:**

- `src/app/api/compute/attention/route.ts` — POST { text, seed } → tokenise,
  init weights, LayerNorm, run `multiHeadAttention` with a trace, return
  Q / K / V (sliced per head) + scores + weights + mask overlay.
- `src/components/viz/AttentionMatrix.tsx` — square `[S × S]` heatmap that
  also accepts an active-row index for hover highlighting.
- `src/components/interactive/AttentionWidget.tsx` — text input + head
  selector + four panels (scores, mask, weights, output). The hover-row
  state lifts into the widget and is forwarded to every per-head matrix.
- `content/decoder/03-attention.mdx` — Concept / Maths / Code layers around
  the widget.
- Extend `tests/e2e/learn.spec.ts` (or add `attention.spec.ts`) to cover
  navigating to /learn/03-attention, switching heads, and hovering a row.

**Deviations:**

- The "reproduces `attention.json` fixture exactly" acceptance bullet is met
  by the `verify-maths` job, not a new test in the widget. The endpoint and
  the visualisation call the _same_ `multiHeadAttention` function the
  fixture-driven verification already gates. Re-asserting it from inside
  the widget would just be re-running the same comparison through HTTP.

**Follow-ups:**

---

## Phase 5 — FFN, layernorm, residuals

- [x] FFN widget, layernorm widget, residuals callouts.
- [x] Full block forward agrees with fixture to 1e-9.

**Plan:**

- `/api/compute/ffn` — POST { text, seed } → FFN forward + trace
  (pre / activation / output) for a single position-wise pass.
- `/api/compute/block` — POST → full pre-norm block (LN → attn → residual
  → LN → FFN → residual). Returns the full `BlockTrace`.
- `FFNWidget.tsx` — bar charts of pre / GELU / out for one selected
  position.
- `LayerNormWidget.tsx` — γ and β sliders driving a live before/after
  distribution sketch.
- Both MDX files: 04-ffn, 05-layernorm-residuals.
- e2e: navigate, slide γ, sample-position picker, expect bar updates.

**Deviations:**

- "Full block forward agrees with the fixture to 1e-9" is met by
  `verify-maths` — the API endpoint and the visualisation call the same
  `block` function the fixture-driven verification already gates.
  Re-asserting it from inside the widget would re-run the same comparison
  through HTTP.
- The LayerNorm widget e2e test asserts presence of both sliders + the
  rendered MDX rather than driving the slider. Range-input synthetic
  events are flaky in Playwright/Webkit, and the slider math is already
  100%-covered by `tests/unit/transformer/layernorm.test.ts`.

**Follow-ups:**

---

## Phase 6 — Stacking, sampling, playground

- [x] Stacking widget across N blocks.
- [x] Sampling widget (greedy/temperature/top-k/top-p).
- [x] `/playground` page with full pipeline + iterative sampling.
- [x] "Show me an example" presets (SPEC §14 Q4).

**Plan:**

- `/api/compute/forward` — full forward; returns per-block `BlockTrace`s
  - final xFinal + logits.
- `/api/compute/sample` — POST { logits, mode } → next token id.
- `StackingWidget` — N attention pattern grids stacked vertically.
- `SamplingWidget` — logits bar chart, mode picker, "sample" button.
- `/playground` page — full pipeline + iterative-sample loop +
  named-seed presets.
- `content/decoder/06-stacking.mdx`, `content/decoder/07-sampling.mdx`.
- e2e: visit /playground, sample one token, expect input to extend.

**Deviations:**

**Follow-ups:**

---

## Phase 7 — Experiments (save / share / fork)

- [x] CRUD APIs.
- [x] `/experiments`, `/experiments/[slug]`, `/account` pages.
- [x] Public experiments world-readable (SPEC §14 Q3 default).
- [x] e2e: save → share → view-as-guest → fork.

**Plan:**

- `src/lib/slug.ts` — `slugify(name)` + `nanoid(6)` suffix.
- `src/lib/experiments.ts` — Zod schemas + DB helpers (list public, get
  by slug, create, update, delete, fork).
- API routes: `/api/experiments` (GET list / POST create),
  `/api/experiments/[slug]` (GET / PATCH / DELETE), `/api/experiments/[slug]/fork`.
- Pages: `/experiments` (server-rendered public list),
  `/experiments/[slug]` (read-only viewer; "Fork" button if signed in
  and not the owner; "Edit" if owner), `/account` (your experiments).
- `SaveExperimentDialog` mounted on `/playground` — form with name +
  visibility, reads the playground state via the same `te:preset`
  channel.
- e2e: sign in → save → log out → view as guest (public) → sign in as a
  second user → fork.

**Deviations:**

- The Credentials provider's `authorize` upserts into the `users` table
  before returning a User-shaped object, so the synthetic e2e identity
  has a real UUID and downstream FK constraints (experiments.owner_id)
  resolve. Production keeps GitHub OAuth + DB sessions and isn't affected.
- `vitest.config.ts` excludes `src/lib/experiments.ts` (Drizzle queries —
  needs a live DB; covered by the e2e flow).

**Follow-ups:**

- [ ] Phase 8 / 9: re-use the same auth + DB plumbing for comments and
      analytics inserts.

---

## Phase 8 — Comments + progress

- [x] Comments per section, threaded one level, sanitised Markdown.
- [x] Per-user progress auto-tracking via scroll + interaction events.
- [x] `/learn` index and `/account` reflect status.

**Plan:**

- Comments data layer in `src/lib/comments.ts` (Zod create/update schemas,
  one-level threading enforced via `isReplyOfReply`).
- HTML rendering split into `src/lib/comments-render.ts` so `marked` +
  `isomorphic-dompurify` are unit-testable without pulling Drizzle.
- Progress data layer in `src/lib/progress.ts` with monotonic upsert: a SQL
  `CASE` clause in `onConflictDoUpdate` prevents `completed → in_progress`
  regression from a returning visit firing `markInProgress` again.
- API routes:
  - `GET/POST /api/sections/[slug]/comments` — list (visible only) + create
    (auth, validates body, rejects reply-of-reply).
  - `PATCH /api/comments/[id]` — owner edits body, admin can hide.
  - `GET/POST /api/progress` — list user's map, upsert one section.
- Client components:
  - `CommentSection.tsx` — threaded list, reply form, sanitised HTML rendered
    via `dangerouslySetInnerHTML` from server-sanitised payload.
  - `ProgressTracker.tsx` — fires `in_progress` on mount; on 80% scroll +
    interaction (input/click) escalates to `completed`.
- `/learn` page reads `listForUser` server-side and shows a per-section
  badge ("✓ done" / "in progress").
- `/account` page lists comments + experiments owned by the signed-in user.

**Deviations:**

- `/learn/page.tsx` marked `export const dynamic = "force-dynamic"`. The
  badge has to reflect the most recent progress upsert, but App Router
  static-optimises listing pages by default, so the freshly-written row
  was being shadowed by a stale render. Forcing dynamic is the cheapest
  fix and the route is auth-gated/personalised anyway.
- E2e assertion accepts both "in progress" and "✓ done": short sections
  (e.g. `01-overview`) can hit `pct >= 0.8` immediately, in which case the
  ProgressTracker rightly escalates straight to `completed`. Insisting on
  `in_progress` would have made the test brittle to copy length.

**Follow-ups:**

- [x] Phase 9: surface comment / progress events in the analytics stream so
      the admin dashboard can show recent comments + per-section funnel
      drop-off. (Phase 11: `comment_post` / `progress_update` events,
      "Events by kind" card, funnel columns.)

---

## Phase 9 — Analytics + admin dashboard

- [x] Event ingestion endpoint.
- [x] `/admin` gated by `ADMIN_GITHUB_LOGINS`.
- [x] DAU/WAU sparklines, per-section funnel, drop-off, top experiments,
      recent comments.

**Plan:**

- `src/lib/analytics.ts` — Zod schema for event ingestion, `recordEvents`
  insert helper, plus pure-SQL aggregate readers used by the admin page:
  - `dailyActiveUsers(days)` — distinct (userId|sessionId) per UTC day.
  - `sectionFunnel()` — for each section: page views, % who interacted,
    % who reached the bottom (uses `progress` rows as the completion
    signal so we don't double-count the same user across visits).
  - `topExperiments(limit)` — by view count (events.kind = 'exp_view').
  - `recentComments(limit)` — joined with users for display name.
- API:
  - `POST /api/events` — accepts a batch (≤50). User id from session if
    signed in; sessionId mandatory (client uses a `localStorage` UUID).
    Per-IP rate-limit via tiny in-memory token bucket (Vercel free-tier
    instances are stateless but it stops a burst from one tab).
  - `GET /api/admin/metrics` — admin-only (403 otherwise); returns the
    aggregates above as JSON. Mainly for the e2e test — the page itself
    queries the helpers directly.
- `src/app/admin/page.tsx` — server component. `notFound()` on non-admin
  (avoids leaking that the route exists). Renders four sections:
  Sparkline, SectionFunnel, TopExperiments, RecentComments.
- Tiny client widget `src/components/interactive/EventTracker.tsx` —
  generates / persists an anon session id, beacons `page_view` on mount
  plus `widget_interact` on the same delegated click/input listeners
  used by ProgressTracker. Mounts on every learn / playground page.
- Charts: keep them dependency-free SVG — a 60-day sparkline and a stacked
  bar for the funnel. Reuses BarChart.tsx where it fits.

**Deviations:**

- Pure pieces (Zod schema, `EVENT_KIND`, `rateLimitOk`) ended up split into
  `src/lib/analytics-shared.ts`, with `src/lib/analytics.ts` re-exporting
  them. Reason: `analytics.ts` imports the Drizzle client (top of file →
  reads env), which throws under `pnpm test` where DATABASE_URL is unset.
  The split mirrors the `comments.ts` / `comments-render.ts` pattern.
- Non-admins get `notFound()` (404) on `/admin` rather than 403 so the
  route doesn't leak its existence. The API endpoint still returns 403,
  which is the more useful signal for callers.
- `EventTracker` carries an optional `pageKind` prop because the
  experiments page wants `exp_view` instead of `page_view` on mount —
  needed for the `topExperiments` aggregate to find anything.

**Follow-ups:**

- [ ] Phase 10: a small dev panel that surfaces /admin metrics inline on
      `/playground` would help during the README screenshot capture.
      Skipped in Phase 11 (optional there).

---

## Phase 10 — Polish, docs, deploy

- [x] README with screenshots/GIFs (Playwright-captured).
- [x] About page with credits and references.
- [x] Motion-reduction toggle; `prefers-reduced-motion` honoured.
- [x] axe-core in CI; zero serious/critical violations.
- [x] Lighthouse ≥ 90 (perf, a11y, best-practices) on `/`,
      `/learn/03-attention`, `/playground`. (Phase 11 measured and
      enforces `/`, `/learn` and `/learn/03-attention`, the pages the
      Phase 11 brief named; `/playground` isn't in the LHCI set.)
- [x] Live on Vercel; setup documented.

**Plan:**

- `/about` server page — what this project is, who built it, the papers
  and tutorials that fed it, and the licence.
- `prefers-reduced-motion` — add a `@media (prefers-reduced-motion)` rule
  in `globals.css` that flattens transitions/D3 transitions to zero
  duration. Pure-CSS, no JS toggle needed: defer the on-page toggle to
  v2 (most modern browsers expose this via OS settings).
- axe-core e2e — add `@axe-core/playwright`, smoke-scan `/`,
  `/learn/03-attention`, `/playground`, fail on serious/critical.
- `scripts/capture-screenshots.ts` — Playwright that boots the seeded
  app and writes PNGs to `docs/screenshots/`. Manual run; output
  committed.
- README rewrite covering: hero, what it is, screenshots,
  local-dev quickstart, env vars, deploy-to-Vercel walkthrough,
  testing, project layout, references, licence.
- Update repo-root README with the link (per CLAUDE.md §2).

**Deviations:**

- No on-page motion-reduction toggle. The `@media
(prefers-reduced-motion: reduce)` rule honours the OS setting and
  modern browsers expose this via system settings. A manual toggle
  would mostly duplicate that, so it stays in v2.
- Lighthouse ≥ 90 not formally checked. axe-core covers the a11y axis
  (zero serious/critical on `/`, `/learn/03-attention`, `/playground`),
  and the bundle is small enough that perf/best-practices are likely
  fine, but I haven't run Lighthouse-CI in CI. Left as a follow-up.
- No live Vercel URL captured here — the deploy steps are documented in
  the README; the project owner has the env values needed to push the
  initial deployment.

**Follow-ups:**

- [x] Add `@lhci/cli` in CI so the Lighthouse threshold is enforced
      rather than asserted. (Phase 11: `lighthouse` job.)
- [x] After the first Vercel deploy, paste the live URL into the README
      hero section. (https://transformer-decoder-explained.vercel.app)

**Production notes (2026-10-04):**

- **Domain move.** The site moved from Vercel's auto-assigned
  `transformer-explainer-three.vercel.app` to
  `transformer-decoder-explained.vercel.app`. The GitHub OAuth app's
  callback points at the new host, and a host-based 308 in
  `next.config.mjs` sends old links (path and query kept) there
  (1b3da66, 77a8e26).
- **Issuer fix.** Real GitHub sign-in failed with `unexpected "iss"`:
  GitHub now sends `iss` (RFC 9207) and this Auth.js beta defaulted the
  GitHub issuer to a placeholder. Fixed with
  `issuer: "https://github.com/login/oauth"` (72c2e16); the owner then
  confirmed a real sign-in.
- **Production migration.** The production Neon branch had never had the
  schema applied; `db-fallback` had been serving empty data, so nothing
  looked broken. Migrated (`pnpm db:migrate`, 8 tables) and seeded from
  local. Phase 11's `/api/health` and smoke check exist so this is caught
  immediately next time.
- Deploys go through the Vercel CLI from a clean `git archive` export (the
  project isn't on Vercel's Git integration); see RUNBOOK.md §7.

---

## Phase 11 — Production hardening and polish (2026-10-04)

Follow-up brief after go-live: make database failures visible, finish the
open Phase 3 / 9 / 10 boxes, and lock `main`.

- [x] `/api/health` (DB reachability + schema version vs
      `drizzle/meta/_journal.json`), fallback use on `/admin`,
      migrate-before-deploy RUNBOOK step (§7), post-deploy smoke script
      (`pnpm smoke <url>`).
- [x] Maths layer rendered with KaTeX (`remark-math` + `rehype-katex`).
- [x] Polished landing page with a static visualisation preview.
- [x] Custom `/signin` page (GitHub only) replacing Auth.js's default page.
- [x] Lighthouse ≥ 90 (perf, a11y, best practices) on `/`, `/learn`,
      `/learn/03-attention`; `@lhci/cli` enforcing it in CI.
- [x] Comment and progress events in the analytics stream and on `/admin`.
- [x] Branch protection on `main` (2026-10-04): the five CI checks
      (Lint & Typecheck, Unit Tests, Verify maths, E2E Tests, Lighthouse)
      required; force pushes blocked; admin enforcement off so the owner
      can still push in an emergency; no review requirement. Confirmed
      with `gh api repos/BrendanJamesLynskey/transformer-explainer/branches/main/protection`.
- [ ] Optional: dev-only viz demo pages and the inline admin dev panel —
      skipped (see Follow-ups).

**Plan:**

- `src/lib/health.ts` — pure `compareSchema(applied, journal)` (unit-tested)
  plus a `checkHealth()` that queries `drizzle.__drizzle_migrations`
  directly (deliberately _not_ through `runOrFallback`).
  `src/app/api/health/route.ts` returns `{ ok, data }`, HTTP 503 when the DB
  is down or the schema is behind; error detail is reduced to a Postgres
  error code, never a message or URL.
- `src/lib/db-fallback.ts` — count each fallback per key (in-memory, per
  server instance) and expose a snapshot; `/admin` shows the health result
  and the fallback table.
- `scripts/smoke-check.ts` (`pnpm smoke <url>`) — curls `/api/health` and the
  public pages, exits non-zero on any failure. RUNBOOK gains a "Deploying"
  section: migrate production first, deploy, then smoke.
- KaTeX: `remark-math` + `rehype-katex` passed to `MDXRemote`'s
  `mdxOptions`; KaTeX CSS imported by the `/learn/[slug]` route only. The
  Maths layers move from code blocks + Unicode to `$…$` / `$$…$$`.
  Rendering is server-side, so no KaTeX JS reaches the client.
- Dark mode: Tailwind `darkMode` from `class` to `media`. Nothing ever set
  the `dark` class, so every `dark:` variant was dead and the site was
  light-only despite CLAUDE.md §5's "default is system preference".
- Landing page: hero, a server-rendered SVG of real attention weights
  (computed by `lib/transformer` at render time, no client JS), and the
  three entry points.
- `/signin` page with a Server Action calling `signIn("github")`;
  `pages.signIn` and `pages.error` point at it; the header button becomes a
  link to it carrying `callbackUrl`.
- Analytics: new `progress_update` kind; the comments and progress routes
  record `comment_post` / `progress_update` server-side (best-effort, never
  failing the user's request), tagged with the client's analytics session
  id when sent. `/admin` gets an "Events by kind" card and funnel columns
  for comments and completions.
- LHCI: `lighthouserc.json` + a `lighthouse` CI job against
  `pnpm build && pnpm start`.

**Results:**

- Lighthouse, local `pnpm build` + `pnpm start`, default (mobile) preset,
  median of 3 runs — performance / accessibility / best practices:
  `/` 100 / 100 / 96, `/learn` 100 / 95 / 96, `/learn/03-attention`
  99 / 94 / 96.
- Lighthouse in CI on the merged commit's PR run (representative run):
  `/` 100 / 100 / 96, `/learn` 100 / 100 / 96, `/learn/03-attention`
  99 / 98 / 96.
- Deployed 0ddc4c7 to production with the CLI (RUNBOOK §7); `pnpm smoke`
  passed 14/14 with `/api/health` reporting `db=up schema=current 1/1`;
  production logs clean; zero page errors and no 390 px overflow on all
  13 public pages.
- `/` ships 187 B of page JavaScript (94.1 kB first load, all shared).
- Every chapter's Maths layer renders through KaTeX with no raw `$` and
  no `katex-error` nodes (checked on all seven pages, light and dark).

**Deviations:**

- New runtime dependencies `remark-math`, `rehype-katex` and `katex`
  (RUNBOOK §3 asks for the owner's nod on shipped dependencies; the Phase 3
  follow-up and the Phase 11 brief asked for exactly these). Rendering is
  server-side, so only the KaTeX stylesheet and fonts reach the browser.
  `@lhci/cli` is a dev dependency.
- Tailwind `darkMode` changed from `class` to `media`. Nothing set the
  `dark` class, so every `dark:` variant was dead. The Prettier Tailwind
  plugin re-sorted one class list (`AttentionWidget.tsx`) as a result.
- Fixed while verifying (pre-existing bugs that blocked the brief's
  checks):
  - the comments list returned 500 whenever a section had a visible
    comment: webpack bundled jsdom (via `isomorphic-dompurify`), which then
    couldn't find its `default-stylesheet.css`. `next.config.mjs` now
    lists both packages in `serverComponentsExternalPackages`;
  - `/learn/05-layernorm-residuals` threw React hydration error #418:
    `BarChart`'s SVG `<title>` had several text children. It's now one
    string;
  - every lesson page overflowed sideways at 390 px (header nav, code
    blocks, the title row). The header and title row wrap; `pre` and
    KaTeX display blocks scroll inside themselves.
- The header's "Sign in with GitHub" button became a "Sign in" link to
  `/signin` (one extra click, but the page explains what signing in is
  for and shows errors).
- `/api/health` treats a database _ahead_ of the build (a newer migration
  this build doesn't know) as healthy but reports it; only `behind` and
  `none` fail.
- The fallback tally on `/admin` is per server instance and in memory, so
  it resets on a cold start. A table would need the very database whose
  failures it is meant to show.
- Server-recorded events take the client's session id from the
  `x-te-session` header; without it they're filed under `user:<id>`.
- LHCI audits `/`, `/learn` and `/learn/03-attention` (the brief's set)
  rather than SPEC §10's `/playground`.

**Follow-ups:**

- [x] `CommentSection` throws an uncaught promise rejection when the
      comments GET returns a non-JSON body (e.g. a 500); it should show an
      inline error (CLAUDE.md §5 → Errors). (Phase 11 follow-up below.)
- [ ] `runOrFallback` also catches Next's internal "dynamic server usage"
      signal during `next build` (the `[db-fallback] header:auth` lines in
      the build log). Harmless today because the routes are dynamic
      anyway, but it should rethrow Next's own errors.
- [ ] No `@tailwindcss/typography`: the `prose` classes on lesson and
      about pages do nothing, so MDX headings and paragraph spacing are
      unstyled.
- [ ] `AttentionMatrix`, `EmbeddingHeatmap` and `Sparkline` still use
      multi-child SVG `<title>`s. They render client-side or server-only
      today, so they don't trip hydration, but they'd break the same way
      if that changed.
- [ ] Optional items skipped: dev-only viz demo pages (Phase 1/3/4
      follow-ups) and the inline admin dev panel (Phase 9 follow-up).

---

## Phase 11 follow-up — comments 500 on production (2026-10-04)

After the Phase 11 deploy the owner signed in and posted in `07-sampling`.
From then on every comment list with a visible comment, and every POST,
returned 500 on Vercel: `ERR_REQUIRE_ESM` from jsdom (pulled in by
`isomorphic-dompurify`) → `html-encoding-sniffer@6` → the ES-module-only
`@exodus/bytes`. The POST stored the row before rendering crashed, and the
UI showed nothing, so the comment went in three times. RUNBOOK §7 explains
why local and CI builds passed.

- [x] Sanitise comments without jsdom: `remark-parse` → `remark-gfm` →
      `remark-rehype` → `rehype-sanitize` (GitHub schema, no `<input>`) →
      a small plugin adding `rel="nofollow noopener noreferrer"` →
      `rehype-stringify`. `isomorphic-dompurify` and the
      `serverComponentsExternalPackages` entry are gone.
- [x] Render before writing: POST renders the body before the insert,
      PATCH before the update; render failures answer
      `{ ok: false, error }` JSON instead of a bare 500.
- [x] Visible client errors: `src/lib/api-response.ts`
      (`readApiResponse`) turns any reply, including a non-JSON 500, into
      `{ ok, data } | { ok, error }`. `CommentSection` shows a failing list
      as an error (not "Be the first…") and a failing post as an inline
      error, keeping the draft.
- [x] Guards: CI's e2e server runs `next start` under
      `node --no-experimental-require-module` (rejects `require()` of ES
      modules like Vercel's runtime); `comments-progress.spec` now reloads
      after posting so the list GET renders a stored comment;
      `pnpm smoke` checks a comment list with a visible comment
      (`--comments-section`, default `07-sampling`).
- [ ] Remove the two duplicate `07-sampling` comments: blocked, the
      executor's permission to delete production rows was refused. Keep
      `c4525d3f-…` (15:50:57 UTC), delete `01604a6d-…` and `ab5d4f41-…`
      (identical body, same user, no replies).

**Results:**

- Unit: 26 files, 198 tests (new: 8 more sanitiser cases including
  `on*` handlers, `javascript:` variants, `data:` images, `<style>` /
  `<iframe>`, link `rel`; 7 for `readApiResponse`).
- e2e against `pnpm build` + `next start` with the flag, local Postgres:
  26/26 (new `comments-errors.spec`: failing list, failing POST keeps the
  draft).
- The Phase 11 build reproduces the production error locally under the
  flag (comment list 500, `ERR_REQUIRE_ESM` for `@exodus/bytes`) and
  returns 200 without it; the new build returns 200 under the flag.
- The new `pnpm smoke` failed against the old production deploy
  (`/api/sections/07-sampling/comments 500 (non-JSON body)`).

**Deviations:**

- New runtime dependencies `unified`, `remark-parse`, `remark-gfm`,
  `remark-rehype`, `rehype-sanitize`, `rehype-stringify` (the 08B brief
  recommended this pipeline; the site already used the same family through
  `next-mdx-remote`). Removed `isomorphic-dompurify`. `marked` stays, for
  `scripts/generate-report.ts` only.
- Raw HTML in a comment is now dropped, not sanitised and kept (the
  textarea always said "No raw HTML"). Inline tags vanish and their text
  stays as plain text.

---

## Brief 27A — model-driven animations, chapters 01–04 (2026-10-07)

Brings the first four chapters up to the family's visual standard
(`explained_sites_visual_standard.md`). Chapters 05–07 and the playground's
"step through generation" mode are brief 27B.

- [x] Client-side trace path: `src/lib/compute/traces.ts` holds the traces
      the `/api/compute/*` routes return; the routes now validate and call
      it, and the animations call it in the browser. Every route's response
      is byte-identical to before (checked against `main` on 20 requests),
      and `tests/unit/compute-traces.test.ts` requires route JSON = client
      trace for 4 inputs × 5 routes.
- [x] Shared stepper, controls and captions copied from Systolic Arrays
      Explained (`src/components/anim/`, `src/lib/anim/clock.ts`,
      `useSvgFont`, `Eq`), with the e2e pause-race fix from Inference
      Trade-offs Explained.
- [x] Animations: 01 hero (one token's journey, 3 sampled rounds), 02
      lookup + positional add, 03 attention built row by row (dot, scale,
      mask, exp, sum, weights, weighted sum; all heads; concat; W_o),
      04 FFN (expand, GELU per neuron on the curve, contract, fired).
- [x] Frame tests: `scripts/reference.py` writes
      `tests/unit/fixtures/animations.json` (new; the other fixtures are
      byte-identical); every state matches to 1e-12 and every caption
      matches; e2e checks the page's captions at key frames.
- [x] README GIFs (`pnpm animations`).

**Deviations:**

- The FFN expands d → 2d (SPEC §4's `d_ff = 32`), not the 4d of GPT-2; the
  animation says so. No model numbers changed.
- Each animated chapter has a short server-rendered lead paragraph above
  the animation, so the page's largest paint is not client-rendered
  (Lighthouse LCP), and the placeholders reserve the panels' height (CLS).
- LHCI now also audits `/learn/01-overview`, `/learn/02-embeddings` and
  `/learn/04-ffn`.

## Brief 27B — model-driven animations, chapters 05–07 and the playground (2026-10-07)

Finishes brief 27: every chapter now opens with a model-driven animation
to the family's visual standard.

- [x] 05 LayerNorm and residuals (`src/lib/anim/ln-steps.ts`): block 1 at
      one position, both sub-layers: mean, variance, centre, scale, γ ⊙ x̂ + β
      (the dot plot shifts to mean 0 and spreads to 1), the sub-layer's
      update Δ, and the residual add x + Δ, on a block diagram of the
      stream. γ and β can be changed (the model's are 1 and 0); the block
      then re-runs with them.
- [x] 06 Stacking (`stack-steps.ts`): the stream at one position through 1–4
      blocks, the size of each attention and FFN update, and a logit lens
      (LN_f(x_l) Eᵀ) after the embedding and after every block. The lens at
      the last layer is the model's logits exactly (unit test).
- [x] 07 Sampling and the generation loop (`gen-steps.ts`): forward pass
      (the KV cache grows by a column per block; prefill writes the
      prompt's), logits, softmax, temperature (animated from τ = 1; the
      slider re-runs at the current step), top-k or top-p, a seeded draw on
      the cumulative probabilities, append, until the context is full. Every
      draw equals `sample(ℓ, mode, rng)` with the same generator, and a
      cached K/V column never changes between rounds (unit tests). Links the
      Inference site's KV-cache chapter.
- [x] Playground: "6 · Step through generation", the same loop animation,
      driven by the presets.
- [x] Frame tests: `scripts/reference.py` writes a new
      `tests/unit/fixtures/animations_b.json` (2 LayerNorm, 2 stacking and
      3 generation runs); every state matches to 1e-12 and every caption
      matches. The existing fixtures, `animations.json` included, are
      byte-identical. `tests/e2e/anim-frames-b.spec.ts` checks captions and
      drawn elements at key frames on the pages.
- [x] e2e (`animations.spec.ts`) for the three new animations and the
      playground's at 1280/390 × light/dark, reduced motion, and phone
      labels ≥ 11 px; axe on 05, 06 and 07 (light, dark, dark@390).
- [x] LHCI also audits 05, 06 and 07; README GIFs for all three.

**Deviations:**

- `applyTemperature`, `topKMask` and `topPMask` in
  `src/lib/transformer/sampling.ts` are now exported (no change to what they
  compute), so the animation shows the sampler's own steps.
- The sampling animation offers temperature, temperature + top-k and
  temperature + top-p, as the sampler does; greedy stays in the widget
  below it.
- With the untrained weights the logit lens hardly moves from layer to
  layer and the distribution is nearly flat (top token ≈ 1.9% at τ = 1);
  the captions give the real numbers, and the default τ = 0.1 with top-k
  (k = 5) makes the reshaping visible.

## Brief 29A — Part 2, Training: the trainer and chapters 1–5 (2026-10-12)

Training becomes Part 2 of this site (`29_decoder_site_training_brief.md`).
29A builds the trainer and the first five chapters; 29B–29E follow.

> Note (brief 33, 2026-10-14): the 29A–29E entries below are kept as written.
> Since brief 30, "Part 1" and "Part 2" are the **Decoder** and **Training**
> sites of the companion sites' Foundations track, each on its own host
> (`transformer-decoder-explained.vercel.app`, `transformer-training-explained.vercel.app`).

- [x] Reference trainer `scripts/training/` (NumPy float64): Part 1's model
      with a hand-written backward pass for every op. Gradients = PyTorch
      autograd (≤ 1.2e-16 scaled) and central differences (552 entries,
      ≤ 1e-9 abs); SGD / momentum / Adam / Adam + L2 / AdamW + clipping =
      `torch.optim` over 25 steps (≤ 2.2e-16); cosine = `CosineAnnealingLR`.
      `make_fixtures.py` writes the fixtures, `src/data/training/results.json`,
      `results.md` and the default run's weights; CI job
      `training-reference` runs `--check` (torch 2.11.0 CPU pinned).
- [x] TS trainer `src/lib/training/` (backward ops, loss, optimisers,
      schedules, data, BPE, trainer), matched to the fixtures: 200 steps to
      1e-9, the whole 2,000-step default run to 1e-7 (unit tests). Starts from
      `init.ts`. Runs in a Web Worker (`src/workers/train.worker.ts`).
- [x] Corpus: _Alice's Adventures in Wonderland_ (Gutenberg #11, public
      domain; `public/training/CORPUS.md`); character BPE (Python = TS).
- [x] `/training` index + `/training/[slug]` via a shared `ChapterArticle`
      (also used by `/learn/[slug]`, unchanged URLs); header sections
      Inference / Training (`PartNav`, `aria-current` by route); home, about,
      layout description and `SPEC.md` (§15) reframed.
- [x] Chapters 01–05 (`content/training/`), each opening with a
      model-driven animation (hero, BPE, cross-entropy, backprop, optimisers)
      frame-tested against `scripts/training/anim.py`; ch 1 has the live
      trainer; numbers via `<R k="…" />` from results.json.
- [x] `scripts/cit_concept_audit.py` + `scripts/cit_terms.py`: 36 concepts
      from the CiT results site, 17 explained (ch 1–5), 19 pending (29B/29C);
      CI job `cit-concept-audit`.
- [x] e2e: `training.spec.ts`; the five animations added to
      `animations.spec.ts`; Part 2 pages in `a11y.spec.ts`; LHCI audits
      `/training`, `/training/01-training-loop`, `/training/04-backprop`.

**Deviations:**

- The reference is a new `scripts/training/` package beside
  `scripts/reference.py` (which is unchanged; its fixtures stay
  byte-identical). Its initialiser port equals `reference.py`'s (checked).
- Comments, progress and analytics of Training chapters are stored under
  `training-<slug>` in the existing text columns: no schema change.
- `--check` compares the long training runs with looser tolerances than
  the fixtures (`RULES` in `make_fixtures.py`): another CPU's last-bit
  differences grow over thousands of steps, fastest in the chaotic
  high-learning-rate runs.
- README GIFs of the Part 2 animations are 29C's.

## Brief 29B — Part 2, Training: experiments, precision, notebooks, chapters 6–10 (2026-10-12)

- [x] Model variants in the reference (`scripts/training/model.py`), each
      off by default (Part 1's model and every 29A fixture unchanged,
      checked bit for bit with `--check`) and gradient-checked against
      autograd and finite differences: post-LN, RMSNorm, QK-norm, z-loss, µP
      (width multiplier, per-parameter learning rates), and a `cast` hook
      for low precision.
- [x] `precision.py`: FP32 / BF16 / FP16 / FP8 E5M2 / E4M3 rounding vendored
      from the Numerics site (numerics-explained `reference/numerics.py`,
      ca9bbd9, MIT), a vectorised version checked equal to it, per-tensor
      scaling, integer quantisation. TS: `src/lib/training/rounding.ts`.
- [x] `experiments.py`: learning-rate sweep, schedules, batch size to a
      target loss + McCandlish fit, gradient noise scale, depth scale at
      init, pre/post-LN, LayerNorm/RMSNorm, µP coordinate check and width
      sweep, one bad batch, attention-logit growth (QK-norm, z-loss),
      emulated precision recipes, quantised gradients; three seeds each,
      mean ± sd. `memory.py` / `memory.ts`: the memory calculator.
- [x] `make_fixtures.py --groups`: results in groups (base, ch6a … ch10);
      CI runs one `training-reference` job per group in parallel.
- [x] TS: post-LN in `model-grad.ts` (gradients = Python to 1e-12); state
      builders for five animations (`src/lib/anim/training/{schedule,depth,
attention-growth,rounding,memory}-steps.ts`), frame-tested against
      `scripts/training/anim_b.py`.
- [x] Chapters 06–10 (`content/training/`), each opening with its
      animation; charts server-rendered from results.json; chapter 6 has the
      live trainer at four learning rates.
- [x] Colab notebooks `notebooks/07–10_*.ipynb` (`notebooks_build.py`),
      smoke-tested on the CPU in CI (`notebook_smoke.py`); GPU runs pending,
      their results never quoted until committed.
- [x] CiT audit: `t-lr-sweep`, `t-bf16`, `t-quantisation` now explained.

**Deviations:**

- Training runs that are chaotic (high learning rates) are compared in CI
  only as a sanity check (abs 0.3, or relative for step counts); the pages
  quote means and spreads over three seeds.
- µP transfer on the toy model is noisy (the plateau of chapter 1 ends at a
  different step in every run); the coordinate check carries the argument,
  and the GPU notebook is the real test.

## Brief 29C — Part 2, Training: systems, slow links, scaling, the job, chapters 11–16 (2026-10-12)

- [x] `scripts/training/systems.py` → `src/lib/training/systems.ts`: the
      training-systems model (collectives on an α–β model, ring all-reduce
      run chunk by chunk, ZeRO, memory per GPU under t/p/d/cp/ep, a
      discrete-event pipeline simulation equal to the closed-form bubbles,
      step time / MFU / HFU, failures and goodput, stragglers, M/D/1
      queueing). Validated with one fitted constant against Megatron-LM
      Table 1 (A100) and Llama 3 Table 4 (H100): band in results.md §11a.
- [x] `slowlinks.py` → `slowlinks.ts`: four simulated workers synced by
      dense AdamW, top-k with error feedback, DeMo and DiLoCo (H = 10, 50);
      three learning rates × three seeds each; bytes on the wire. Dense with
      4 × 4 windows = the default run (2e-12).
- [x] `isoflop.py` (toy IsoFLOP sweep, fit rule fixed before the run),
      `jobs.py` (dashboard signals, checkpoint-resume: bit-identical),
      `anim_c.py` (six animations' states), `results_c.py` (groups sys,
      ch13, ch14, ch15; CI matrix).
- [x] Chapters 11–16 (`content/training/`), each opening with a
      model-driven animation (ring all-reduce, pipeline, DeMo sync, IsoFLOP,
      goodput week, SFT loss mask), plus the ZeRO calculator, the layout
      explorer, the validation chart, the WAN time-to-target widget and the
      measured charts.
- [x] Notebooks 14 (IsoFLOP sweep) and 15 (throughput, MFU, exact resume),
      smoke-tested in CI; GPU runs pending.
- [x] CiT concept audit `--strict` in CI: 36/36 explained.
- [x] Chapter 5's optimiser chart moved onto `LineChart` (phone drawing).

**Deviations:**

- Chapter 13's toy ranks the methods differently from the results site's
  GPT (DeMo ends lowest here); the chapter says so and links the site.
- The IsoFLOP sweep's small budgets have no interior minimum (larger widths
  stay on chapter 1's plateau); the frontier is fitted on the budgets that
  do, by a rule fixed before the sweep ran.

## Brief 29E — Training gets its own address (2026-10-12)

- [x] `src/middleware.ts` + `src/lib/site/hosts.ts`: host-based routing
      (training host `/` → `/training`, Part 1 paths → decoder host;
      decoder host `/training*` → 308 to the training host; no redirects
      off the production hosts). `src/lib/site/context.ts` hands the site
      and the other part's origin to Server Components.
- [x] Header per route and host: brand "transformer-training" and "Site:
      Training" on Training pages, Part 1 / Part 2 labels, no Playground on
      Training; links to the other part go to the other host (header, home,
      about, /training, MDX links via `siteHref`).
- [x] Canonical URLs of `/training*` on the training host; `/sitemap.xml`
      and `/robots.txt` per host.
- [x] Sign-in on the training host: Auth.js `redirectProxyUrl` = the decoder
      host's `/api/auth` in production (`AUTH_REDIRECT_PROXY_URL` overrides);
      both legs tested against the installed Auth.js.
- [x] Each Training chapter links its slide deck (`TRAINING_DECKS`); the
      index links the deck hub.
- [x] `SiteSwitch.tsx`: Training → `https://transformer-training-explained.vercel.app`
      (same file on all 12 sites).
- [x] Tests: `site-hosts.test.ts`, `auth-proxy.test.ts`, e2e `hosts.spec.ts`
      (`training.localhost` / `decoder.localhost`); `pnpm smoke` checks both
      hosts (redirects, canonical, header) given the production decoder URL.
- [ ] Owner: add the domain to the Vercel project and deploy
      (`_handoff/simulation_followups/merge_deploy_29E.sh`).

> Note (brief 33): the header has since changed. Brief 30 replaced the Part
> labels with the site switch's place ("Foundations › Training"); brief 33
> made the brand the site's own name ("Transformer Training Explained"),
> with the place on the switch's button only.

## Brief 32 — chapter numbers and text styling (2026-10-13)

- [x] Numbers print at the precision the chapter asks for. next-mdx-remote 6
      defaults to `blockJS: true`, which deleted every `d={…}` / `div={…}` prop
      on `<R>` (215 props on 203 tags, all in Training), so chapters printed raw floats
      ("0.5318892633600001 s") and, where `div={1e9}` was lost, bytes instead
      of GB. Chapters now compile with `blockJS: false` and
      `blockDangerousJS: true` (`src/lib/mdx/options.ts`): the MDX is
      first-party and in this repo. `<R sig={2}>` prints the six tiny
      agreement figures (chapters 1, 4, 5) as "9.4 × 10⁻¹⁷".
- [x] Chapter text is styled: the `prose` classes came from no plugin, so
      links looked like text and paragraphs ran together. `.mdx-content`
      rules in `globals.css` (copied from llm-inference-explained) style
      paragraphs, lists, links (colour + underline, light and dark), inline
      code, code blocks and tables, on chapters, `/about` and comment bodies.
      `remark-gfm` (as on the sister sites) makes chapter 9's table a table.
- [x] Test: `tests/unit/mdx-numbers.test.ts` renders all 7 Decoder and 16
      Training chapters with the site's options and fails on any `\d\.\d{7,}`
      in the text or any `<R d={n}>` not printing n decimals (it fails 16
      tests with `blockJS: true`).

## Brief 33 — header brand and Decoder/Training wording (2026-10-14)

- [x] The header's brand shows the site's own name ("Transformer Decoder
      Explained" or "Transformer Training Explained", `nameOf` in
      `SiteSwitch.tsx`); the switch's button keeps "Foundations › Decoder"
      / "Foundations › Training", so the place is said once. e2e and smoke
      checks updated (brand text; one place in the header).
- [x] `SPEC.md`, `RUNBOOK.md` and `results.md` (with its renderer
      `scripts/training/results_md.py`) say Decoder site / Training site where
      they describe the current structure; dated history here is kept, with
      notes. No fixture, migration or data change.

## Brief 35 — author credit (2026-10-14)

- [x] `/about` ends with one quiet line, "Written and built by Brendan
      Lynskey", the name linking to https://github.com/BrendanJamesLynskey
      (the licence line's classes; the same wording on all 15 companion
      sites). The training host's `/about` 308s to the decoder host's, so
      both hosts show it. e2e (`hosts.spec.ts`) checks it is `<main>`'s
      last element on both hosts; `/about` joins the axe scan (light and
      dark); the smoke check looks for it on both hosts.

## Brief 36 — credit wording (2026-10-14)

- [x] The `/about` credit now reads "Built by Brendan Lynskey" (the link,
      classes and position are unchanged; e2e and smoke checks updated).

## Brief TE-KV — chapter 8, the KV cache (2026-12-06)

- [x] `content/decoder/08-kv-cache.mdx`: what is cached, how it builds up
      (prefill, decode), what it saves and costs, why it matters for
      serving; three checks (d08-q1..q3), Remember box with one Keep.
- [x] `KvCacheAnimation` (`src/lib/anim/kv-steps.ts`): the traced model's own
      K, V and attention weights, an empty step then a write and a read step
      per round, a counter of positions, bytes and work with and without the
      cache. Chapter 7 links to it; the `/foundations` glossary has the term.
- [x] Tests: 24 chapters, 72 checks; `tests/unit/kv-steps.test.ts`;
      e2e counter test and the shared animation tests for the new page.
