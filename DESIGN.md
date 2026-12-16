---
name: CreditWise
description: Explainable credit-default prediction showcase and audit-grade decision-support console.
colors:
  paper: "oklch(17% 0.008 250)"
  paper-2: "oklch(21% 0.009 250)"
  paper-3: "oklch(13.5% 0.007 250)"
  ink: "oklch(95% 0.005 250)"
  ink-2: "oklch(83% 0.008 250)"
  muted: "oklch(71% 0.01 250)"
  rule: "oklch(31% 0.01 250)"
  rule-2: "oklch(42% 0.012 250)"
  accent: "oklch(82% 0.15 80)"
  accent-ink: "oklch(18% 0.04 75)"
  accent-soft: "oklch(29% 0.05 80)"
  focus: "oklch(82% 0.15 80)"
  cool: "oklch(77% 0.12 245)"
  cool-soft: "oklch(29% 0.05 245)"
  ok: "oklch(76% 0.15 150)"
  ok-soft: "oklch(24.5% 0.03 150)"
  bad: "oklch(70% 0.17 25)"
  bad-soft: "oklch(24.5% 0.035 25)"
typography:
  display:
    fontFamily: "\"Host Grotesk\", ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "5.25rem"
    fontWeight: 500
    lineHeight: 1.04
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "\"Host Grotesk\", ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "3.25rem"
    fontWeight: 500
    lineHeight: 1.05
    letterSpacing: "-0.03em"
  title:
    fontFamily: "\"Host Grotesk\", ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "1.5625rem"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  body:
    fontFamily: "\"Host Grotesk\", ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
    letterSpacing: "0em"
  label:
    fontFamily: "\"Host Grotesk\", ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: "0em"
  measured:
    fontFamily: "\"Atkinson Hyperlegible Mono\", ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0em"
    fontFeature: "\"tnum\" 1, \"zero\" 1"
rounded:
  chip: "4px"
  pill: "6px"
  card: "10px"
spacing:
  xs: "8px"
  sm: "12px"
  md: "16px"
  lg: "24px"
  xl: "40px"
  2xl: "64px"
  3xl: "96px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.accent-ink}"
    rounded: "{rounded.pill}"
    padding: "12px 16px"
  button-secondary:
    backgroundColor: "{colors.paper-2}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "12px 16px"
  panel-hairline:
    backgroundColor: "{colors.paper-2}"
    textColor: "{colors.ink}"
    rounded: "{rounded.card}"
    padding: "24px"
  input-field:
    backgroundColor: "{colors.paper-3}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "12px 16px"
---

# Design: CreditWise

The locked visual design system shared by the CreditWise static showcase (`web/site/`, Persuade mode via Hallmark) and interactive operator workspace (`web/app/`, Operate mode via Impeccable). Change intentionally here and in `web/shared/tokens.css` together; never override tokens locally.

## System

- Genre: `modern-minimal`
- Shape of the first page: Console showcase (`web/site/`, Persuade) + Operator console (`web/app/`, Operate)
- Theme: `console` (`graphite`, by request)
- Axes: `dark 17 250` / `grotesk-sans Host Grotesk` / `chromatic-amber 80` · posture: `restrained`

## Overview

**Creative North Star: "The Audited Lab Console"**

CreditWise looks and reads like an instrument kept by careful engineers: a cool-graphite ground stepped across three calibrated lightness layers (`oklch(13.5% ...)` to `oklch(21% ...)`), hairline panels bounded by `1px` rules, `Host Grotesk` for human reading, and `Atkinson Hyperlegible Mono` strictly for measured model outputs, metrics, intervals, timestamps, and identifiers.

Both surfaces maintain zero decorative glow, zero drop-shadow extrusion, and zero gradient surfaces. Semantic color carries strict domain meaning rather than ornament: chromatic amber identifies the human operator, active inputs, primary actions, and deviations; cool blue identifies the ML instrument, versions, calibration traces, and conformal bounds; green (`ok`) and coral-red (`bad`) exist exclusively for status and diff comparisons.

**Key Characteristics:**
- Three graphite paper steps with cool `250deg` undertone (`paper-3`, `paper`, `paper-2`).
- Two-meaning accent split: amber for operator/person, cool blue for instrument/measured output.
- Tabular, slashed-zero monospace reserved strictly for numeric measurements, IDs, and timestamps.
- Flat hairline surfaces with zero drop shadows and instant high-contrast focus rings.

## Colors

All colors use perceptual OKLCH values declared in `web/shared/tokens.css`.

### Primary
- **Operator Amber** (`oklch(82% 0.15 80)`): Primary call-to-action fills (`--color-accent` with paired `--color-accent-ink` `oklch(18% 0.04 75)`), active keyboard focus outlines (`--color-focus`), current operator step indicators, and soft highlight tint (`oklch(29% 0.05 80)`).

### Secondary
- **Instrument Blue** (`oklch(77% 0.12 245)`): Measured model metadata, version selectors, conformal bounds, calibration traces, and quiet state tint (`oklch(29% 0.05 245)`).

### Neutral
- **Graphite Ground** (`oklch(17% 0.008 250)`): Page canvas (`--color-paper`).
- **Raised Panel** (`oklch(21% 0.009 250)`): Card, table, and grouped panel surface (`--color-paper-2`).
- **Deep Well** (`oklch(13.5% 0.007 250)`): Form inputs, code blocks, audit logs, and alternating bands (`--color-paper-3`).
- **Primary Ink** (`oklch(95% 0.005 250)`): Headings, primary control labels, and numeric readings (`--color-ink`).
- **Lead Ink** (`oklch(83% 0.008 250)`): Lead paragraphs and subheadings (`--color-ink-2`).
- **Muted Ink** (`oklch(71% 0.01 250)`): Supporting prose, labels, captions, and table headers (`--color-muted`).
- **Hairline Rules** (`oklch(31% 0.01 250)` and `oklch(42% 0.012 250)`): `1px` panel seams, dividers, and selected row spines (`--color-rule`, `--color-rule-2`).

### Status & Diffs (Semantic Only)
- **Measured Pass / Recourse Gain** (`oklch(76% 0.15 150)` on `oklch(24.5% 0.03 150)`): Diff additions, healthy service state, risk reduction rows.
- **Measured Alert / Risk Increase** (`oklch(70% 0.17 25)` on `oklch(24.5% 0.035 25)`): Drift alerts, validation errors, high-risk drivers, synthetic demo warnings.

### Named Rules
**The Two-Signal Separation Rule.** Amber belongs strictly to the human operator, primary action, and focus ring; cool blue belongs strictly to the ML instrument and measured readings. Never set an instrument metric in amber or an operator action in cool blue.
**The Restrained Accent Rule.** Keep solid amber fills under 5% of any viewport so the primary action and active state remain unambiguous.

## Typography

- **Display Font:** `"Host Grotesk"`, fallback `ui-sans-serif, system-ui, -apple-system, sans-serif`.
- **Body Font:** `var(--font-display)` (`"Host Grotesk"`).
- **Measured / Outlier Font:** `"Atkinson Hyperlegible Mono"`, fallback `ui-monospace, SFMono-Regular, Menlo, monospace`.

**Character:** Calm, architectural grotesk typography at weight `500` for headings and `400` for prose, paired with high-legibility slashed-zero tabular monospace strictly for readings, bounds, version hashes, and API identifiers.

### Hierarchy
- **Display** (`500`, `5.25rem` on showcase, `1.04` line-height, `-0.03em` tracking): Showcase hero headline only.
- **Section Head** (`500`, `3.25rem` on showcase, `1.05` line-height, `-0.03em` tracking): Major showcase sections.
- **Console Title / Item Title** (`500`, `1.5625rem`, `1.2` line-height): Panel headings and Operate view titles (`1.125–1.2` tight step ratio inside `/app`).
- **Body** (`400`, `1rem`, `1.55` line-height, max `65ch–75ch`): Running explanations, methodology copy, and disclaimers.
- **Labels & Table Heads** (`500`, `0.875rem`, sentence case, `0em` tracking): Form labels, navigation links, table column headers, and chips.
- **Measured Readings** (`400`/`500`, `0.875rem` inline or display figure size in readings, `tabular-nums slashed-zero`): Probabilities, ROC-AUC, Brier score, PSI, conformal bounds, and timestamps. Never use monospace for headings, navigation links, or buttons.

## Layout

- **Showcase (`web/site/`, Persuade):** `1440px` max container (`--container`), `64px` desktop gutter (`--gutter`, collapsing to `16px`–`24px` at narrow viewports `360px`–`960px`), 12-column desktop grid with `32px` gaps (`--gap-columns`), `overflow-x: clip` on `html` and `body`.
- **Interactive Console (`web/app/`, Operate):** Persistent compact top navigation bar plus responsive workspace grid scaling cleanly from `360px` single-column mobile forms to `1920px` capped desktop container without horizontal scroll.
- **Spacing Scale:** Ten-step scale from `--space-3xs` (`2px`) through `--space-4xl` (`144px`).

## Elevation & Depth

Surfaces are flat by default (`--shadow-card: none`). Hierarchy relies exclusively on the three graphite lightness steps (`paper-3` < `paper` < `paper-2`) and `1px` hairline borders (`--color-rule`, `--color-rule-2`).

**The No-Glow Rule.** Never add blurred box shadows, colored glow halos, glass backdrops, or surface gradients.

## Shapes

- **Panels & Containers:** `10px` radius (`--radius-card`) with `1px` `--color-rule` border. Nested dividers use `1px` hairline rules instead of nested bordered cards.
- **Buttons, Inputs & Navigation Controls:** `6px` radius (`--radius-pill`). Inputs sit on `--color-paper-3`; buttons sit on `--color-paper-2` or solid `--color-accent`.
- **State Chips:** `4px` radius (`--radius-chip`) with `1px` border and tinted fill (`--color-cool-soft`, `--color-accent-soft`, `--color-ok-soft`, `--color-bad-soft`).

## Components

### Buttons
- **Primary (`--color-accent` fill, `--color-accent-ink` ink):** `6px` radius, `Host Grotesk 500`, minimum `36px`–`44px` height, one primary action per screen/section.
- **Secondary (`--color-paper-2` fill, `1px` `--color-rule-2` border, `--color-ink`):** Identical radius and height as primary; subtle brightness step on hover and instant `2px` `--color-focus` outline on `:focus-visible`.

### Inputs & Controls
- **Fields:** `6px` radius, `--color-paper-3` fill, constant `1px` `--color-rule` border, `16px` font size on touch widths, paired `<label>` above and reserved `min-height: 1lh` helper/error slot below. Disabled controls apply `opacity: 0.55`, `cursor: not-allowed`, and the native `disabled` attribute.

### Navigation & Chips
- **Header:** Single horizontal row (`56px–72px`), Console wordmark + concise view links (`no` eyebrow labels, `no` tracked-caps nav, wraps/collapses cleanly under `60rem`).
- **Status Chips:** `4px` radius, sentence-case body face (`Host Grotesk 500`), zero decorative pulsing dots.

## Motion

- **Character:** Still by default, brisk and clinical on state transitions (`--dur-micro: 120ms`, `--dur-short: 220ms`, `--dur-long: 420ms` using `--ease-out`). Only animate `transform`, `opacity`, or simple color transitions explicitly listed (never `transition: all`).
- **Focus & Reduced Motion:** Focus rings appear instantaneously (`0ms`). Under `@media (prefers-reduced-motion: reduce)`, all transitions and animations resolve immediately.

## Do's and Don'ts

### Do
- **Do** source all colors, font stacks, radii, spacing, and motion tokens from `web/shared/tokens.css`.
- **Do** display verified metrics only from repository script outputs or live API responses, with clear units and sample context.
- **Do** display `APP_DISCLAIMER` visibly on assessment surfaces and show a persistent synthetic-demo warning when `is_synthetic_demo` is `true`.

### Don't
- **Don't** put literal hex, RGB, or OKLCH colors or raw `font-family` strings in any CSS or TSX file outside `web/shared/tokens.css`.
- **Don't** use tracked uppercase labels, eyebrow kickers above headings, nested cards inside cards, emoji icons, or gradient surfaces.
- **Don't** invent placeholder metrics, testimonials, or partner logos when a result file is absent.

## Exports

- Canonical token stylesheet: [web/shared/tokens.css](web/shared/tokens.css)
- Impeccable sidecar metadata: [.impeccable/design.json](.impeccable/design.json)
