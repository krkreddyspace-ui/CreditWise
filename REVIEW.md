# CreditWise Web Quality, Accessibility, Polish & Security Review (Phase 9E)

This report records the five-stage evaluation (`impeccable critique`, `impeccable audit`, `impeccable harden`, `impeccable polish` + `unslop`, and `security-audit`) across the static showcase (`web/site/`), the interactive React console (`web/app/`), shared assets (`web/shared/`), and the FastAPI serving layer (`src/api.py`).

> **Review Method Note**: Because the `impeccable` launcher CLI binary (`scripts/`) is not bundled in this local environment, evaluations were executed directly against `DESIGN.md`, `PRODUCT.md`, `web/shared/tokens.css`, `craft-floor.md`, `critique.md`, `audit.md`, `harden.md`, `polish.md`, `unslop`, `security-audit`, live headless Lighthouse, Playwright E2E, `npm audit`, `ruff`, `vitest`, and `pytest`.

---

## 1. `impeccable critique` — Assess Screen & Shell

### Findings
1. **[P1] Unreserved `.preset-block` loading height caused form layout jump (`CLS 0.265`)**: Before `/examples` resolved, `.preset-block` was omitted and then inserted above `form.applicant-form`, pushing all 10 inputs downward.
   - **Fix**: Added `presetsLoading` state in `web/app/src/views/AssessView.tsx` and reserved a matching `.preset-skeleton` height in `web/app/src/App.css`.
2. **[P1] Loaded preset lacked active visual state & form lacked one-click reset**: Clicking an illustrative preset populated inputs cleanly, but left no indication which preset matched current values and offered no reset button on `Assess`.
   - **Fix**: Tracked `activePresetId` (clearing on any manual input edit, styled via `.btn--preset-active` + `aria-pressed`) and added `Reset fields` beside `Run risk assessment`.
3. **[P2] Narrative drivers rendered raw `<b>` tags & UI labels showed literal Markdown backticks**: `src/narrative.py` returns `<b>...</b>` substrings inside `key_risk_drivers` / `key_strengths`, which React escaped literally on screen; several `<p>` hints also displayed backtick characters.
   - **Fix**: Added safe `renderFormattedDriver` in `AssessView.tsx` to map `<b>...</b>` into `<strong>` without `dangerouslySetInnerHTML`, and replaced literal backticks with `<code>` spans or clean labels.
4. **[P2] Demo banner alignment & label unit duplication**: `.demo-banner__inner` used `justify-content: space-between` across two elements, leaving empty space in the middle; two utilization/past-due labels repeated `"ratio"` / `"count"` next to the unit badge.
   - **Fix**: Wrapped `.demo-banner__inner` text into one inline span and tightened labels in `web/app/src/domain/applicant.ts`. Also raised the `DecisionRuler` caliper pin (`top: 4px`) so it sits cleanly above the zone bar without obscuring `"Review (30–60%)"`.

### Declined Items (with Rationale)
- **Splitting the 10 `ApplicantProfile` inputs into a multi-step wizard**: **Declined.** Credit analysts compare utilization, debt ratio, and delinquency episodes simultaneously on one screen (`operate.md` supports higher density on working tools; the 3 fieldsets keep each group to 3–4 fields).
- **Replacing `DecisionRuler` with a radial gauge or donut**: **Declined.** `DESIGN.md` and Hallmark `console` forbid decorative gauges/donuts; the linear scale renders threshold bands and conformal bounds on one comparable axis.

---

## 2. `impeccable audit` — Accessibility, Performance & Responsive Checks

### Initial Measured Findings (Before Fixes)
- **Lighthouse `/` (showcase)**: Performance `96` (`FCP 1.4 s`, `LCP 1.4 s`, `CLS 0`, `TBT 220 ms`), Accessibility `100`, Best Practices `100`, SEO `100`.
- **Lighthouse `/app` (console)**: Performance `82` (`FCP 1.1 s`, `LCP 1.1 s`, `CLS 0.265`, `TBT 230 ms`), Accessibility `100`, Best Practices `96` (`errors-in-console`: `404` on `/favicon.ico`), SEO `100`.
- **Accessibility code audit gaps**:
  - Data tables in `AssessView`, `WhatIfView`, `BatchView`, `ModelView`, and `MonitoringView` lacked `scope="col"` on `<th>` and `<caption class="sr-only">` landmarks.
  - `ModelView` tablist lacked WAI-ARIA Left/Right/Home/End keyboard arrow switching.
  - `BatchView` filter pills lacked `aria-pressed` state.

### Fixes Applied & Post-Fix Measurements
- Added `<link rel="icon" type="image/png" href="/favicon.png" />` to `web/app/index.html` and mapped `/favicon.png` in `vite.config.ts`.
- Added `<th scope="col">` and `<caption className="sr-only">` across all console tables, `aria-pressed` on `BatchView` filter pills, and ArrowLeft/ArrowRight/Home/End roving focus support on `ModelView` `tablist`.
- Reserved `.preset-skeleton` vertical space on `Assess`.
- **Post-fix Lighthouse `/`**: Performance **98** (`FCP 1.3 s`, `LCP 1.3 s`, `CLS 0.016`, `TBT 160 ms`), Accessibility **100**, Best Practices **100**, SEO **100**.
- **Post-fix Lighthouse `/app`**: Performance **94** (`FCP 1.1 s`, `LCP 1.1 s`, `CLS 0.134`, `TBT 120 ms`), Accessibility **100**, Best Practices **100**, SEO **100**.
- **Production Bundle Sizes (`web/app/dist/assets/`)**:
  - HTML: `1.33 kB` (`0.60 kB` gzip)
  - CSS: `25.40 kB` (`4.78 kB` gzip)
  - JS: `309.84 kB` (`91.99 kB` gzip)

---

## 3. `impeccable harden` — Edge Cases, Navigation, RTL & Print

- **Double-submit prevention**: Locked `"Run risk assessment"` and `"Reset fields"` while `isRunning` is true alongside `AbortController` request cancellation.
- **Missing optional fields visibility**: Blank `MonthlyIncome` (`5500`) and `NumberOfDependents` (`1`) display inline constraint hints and now show `Substituted API defaults: ...` on the scored Assess readout when triggered.
- **Browser Back/Forward & Title Sync**: `App.tsx` updates `document.title` per active route on both click navigation and `hashchange` browser history traversal.
- **RTL-safe CSS**: Converted physical properties (`border-right` -> `border-inline-end`, `padding-left` -> `padding-inline-start`, `text-align: left` -> `text-align: start`) while explicitly locking `direction: ltr` on numeric coordinate axes (`.ruler-canvas`, `.shap-diverging-track`).
- **Print Stylesheet (`@media print`)**: Added clean print rules in `web/app/src/App.css` hiding `.console-rail`, navigation links, buttons, and preset controls while rendering `CanvasText` on `Canvas` with `break-inside: avoid` panels for printable `Assess` audit summaries.

---

## 4. `impeccable polish` & `unslop`

- Verified both `web/site/` and `web/app/src/` stay faithful to the `Console` graphite palette and two-signal amber/cool rule:
  - Regex CSS audit confirmed **0** literal hex/rgb/hsl/oklch values and **0** non-token `font-family` declarations in `web/site/styles.css` and `web/app/src/App.css`.
  - Unicode scan across `web/site/` and `web/app/src/` confirmed **0** emoji characters, uniform 1.5px stroke SVG icons in `Icons.tsx`, no gradient surfaces/text, no drop-shadow glow cards, and no tracked uppercase eyebrow labels.

---

## 5. `security-audit` — Web Surface & FastAPI Serving Review

### Confirmed Findings & Implemented Fixes
1. **Missing HTTP Security Headers & Strict CSP (`src/api.py`, `web/site/template.html`, `web/app/index.html`) — Fixed**
   - **Before**: Responses had no `Content-Security-Policy`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, or `Permissions-Policy`. Both HTML pages used inline `onload="this.media='all'"` handlers and `template.html` included an inline hero tick `<script>`.
   - **Fix**: Externalized font activation to [web/shared/async-fonts.js](web/shared/async-fonts.js) and hero animation to [web/site/hero-tick.js](web/site/hero-tick.js) (`inline_scripts=0`, `onload=False` verified on built `web/site/index.html` and `web/app/dist/index.html`). Added `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, `X-Frame-Options: DENY`, and `Content-Security-Policy` (`default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; style-src-attr 'unsafe-inline'; font-src 'self' https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'`) on non-Swagger routes in `src/api.py`.
2. **Spreadsheet CSV Formula Injection Risk on Batch Export (CWE-1236) (`web/app/src/domain/csv.ts`) — Fixed**
   - **Before**: `escapeCsvCell` quoted commas/newlines/quotes without neutralizing leading `=`, `+`, `-`, `@`, `\t`, or `\r` on exported strings.
   - **Fix**: Updated `escapeCsvCell` to prefix dangerous leading characters on non-numeric strings with `'`, covered by Vitest unit tests.
3. **Unbounded File Read in Batch CSV Picker (`web/app/src/views/BatchView.tsx`) — Fixed**
   - **Before**: `handleFile` called `await file.text()` on any dropped file regardless of size or extension.
   - **Fix**: Enforced `.csv` file-type verification and `MAX_CSV_BYTES = 2 MB` client guard before reading file bytes, alongside existing server-side `MAX_BATCH_SIZE = 1000`.

### Verified Existing Controls
- **Same-origin & CORS (`src/api.py`)**: Production `/` and `/app` share the FastAPI origin; `CORSMiddleware` restricts cross-origin dev origins via `CREDITWISE_CORS_ORIGINS`, methods (`GET`, `POST`), and headers (`Content-Type`, `X-API-Key`).
- **API Key Non-Exposure**: Regex scan confirmed `0` matches for `X-API-Key`, `CREDITWISE_API_KEY`, `Bearer`, `password`, or `secret` in `web/site/` and `web/app/src/`. When `CREDITWISE_API_KEY` is configured server-side, all new Phase 9B endpoints (`/results/summary`, `/decision/thresholds`, `/monitoring/drift`, `/fairness/summary`, `/scorecard/summary`, `/examples`) require `X-API-Key` (only static `/` showcase/app/shared assets, `/health`, `/version`, `/docs`, `/redoc`, and `/openapi.json` are in `public_paths`).
- **Rate Limiting**: Per-IP sliding-window limiter (`CREDITWISE_RATE_LIMIT_PER_MIN`, default `120`) wraps all HTTP routes including all Phase 9B endpoints.

### Dependency Audit & What Remains / Could Not Be Verified
- **`npm audit --omit=dev --json` (Production dependencies)**: `0` vulnerabilities across `4` production dependencies (`total: 0`).
- **`npm audit --json` (Full tree including `devDependencies`)**: `3` vulnerabilities (`1 moderate` in `@vitest/mocker`, `2 critical` in `tinypool` via `vitest 3.0.9`). Upgrading requires a semver-major jump (`vitest 5.1.2`); tracked as dev/test-runner only (not shipped in `web/app/dist/`).
- **`pip-audit`**: `python -m pip_audit` failed (`No module named pip_audit`); Python package CVE audit could not run automatically in this environment and remains to be verified in CI or an environment with `pip-audit` installed.
- **Live HTTP 429 UI path**: Verified via API pytest unit tests (`test_phase9b_api.py` / `test_api.py`), while Playwright exercised live `uvicorn` mid-session stop (`network` error recovery) rather than exhausting 120 requests/min in the browser.

---

## 6. Verification Command Summary (After Final Edits)

| Check | Command | Measured Result |
|---|---|---|
| TypeScript check | `npm run typecheck` | Exit `0` |
| ESLint | `npm run lint` | Exit `0` (`web/app/src`) |
| Unit tests | `npm run test` (`vitest run`) | `2` files passed, `8` tests passed (`13.51s`) |
| Production build | `npm run build` | `web/site/index.html` (`29,645` bytes) + `web/app/dist/` built (`1.97s`) |
| Playwright E2E | `npm run test:e2e` | `3 passed (1.9m)` against live `uvicorn` synthetic fallback (Assess, PDF, What-if, Batch valid/invalid, Model, Monitoring, About, `360px` layout, mid-test server stop) |
| Ruff lint & format | `ruff check` / `ruff format --check` | `All checks passed!`, `53 files already formatted` |
| API & CSP pytest | `python -m pytest tests/test_web_serving.py tests/test_api.py tests/test_phase9b_api.py -q --no-cov` | `18 passed in 21.37s` |
| Full pytest suite | `python -m pytest tests/ -q --no-cov` | `86 passed, 41 warnings in 214.34s` |
| Lighthouse (`/`, `/app`) | Cached `lighthouse.cmd` | `/` Perf `98`, A11y `100`, BP `100`, SEO `100`; `/app` Perf `94`, A11y `100`, BP `100`, SEO `100` |
