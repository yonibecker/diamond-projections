# Diamond Projections design system

A dense, keyboard-first tool for front offices. The structure follows Linear
(near-black canvas, a ladder of surfaces, hairline borders, no decoration) and
the one accent follows Supabase (emerald). Tokens live in
`src/app/globals.css`; this file says how to use them.

## Principles

1. **Data first.** Tables and numbers carry the page. Chrome stays quiet:
   one surface step per level, hairline borders, no gradients, no glow.
2. **One accent.** Emerald marks the primary action, the selected row, focus,
   and "good" values. Never use it for decoration.
3. **Tabular everywhere.** Numbers are JetBrains Mono or tabular Inter, right
   aligned, with the unit in a smaller muted line below.
4. **Every state is visible.** Hover, press, focus, selected, loading (the old
   rows stay, dimmed) and empty each have a look.
5. **Works at every width.** 1440, 1024, 768 and 390 px are checked. Nothing
   the page is for (a verdict, a summary) is hidden on a phone.

## Color

| Token | Dark | Light | Use |
|---|---|---|---|
| `--bg` | `#08090a` | `#fbfbfa` | canvas |
| `--bg-elev` | `#0f1011` | `#ffffff` | panels, inputs |
| `--bg-elev-2` | `#18191b` | `#f3f3f1` | selected rows, raised controls |
| `--bg-hover` | `#141517` | `#f6f6f4` | row hover |
| `--border` | `#222327` | `#e6e6e2` | hairlines |
| `--border-strong` | `#34363c` | `#cfcfca` | table heads, popovers |
| `--fg` | `#f7f8f8` | `#111214` | primary text |
| `--fg-dim` | `#b0b7c3` | `#4b5059` | secondary text |
| `--fg-mute` | `#8a8f98` | `#646973` | labels, sublines (≥4.5:1 on every surface) |
| `--accent` | `#3ecf8e` | `#0f7a4c` | primary action, focus, selection |
| `--accent-dim` | `#12301f` | `#d7f0e3` | selected chips, badges |
| `--accent-fg` | `#04140b` | `#ffffff` | text on a solid accent |
| `--pos` / `--neg` | `#4cc38a` / `#f08a6c` | `#0f7754` / `#b04a24` | surplus and deltas |

Status colors (`--prospect`, `--vet`) and the four chart series are muted so
they never compete with the accent.

## Type

- **Inter** for UI, 13 px base, 12–12.5 px in tables, 10–10.5 px uppercase
  labels with 0.06–0.08em tracking.
- **JetBrains Mono** for numbers, dates, keys and version tags.
- **Fraunces** only for the brand, page titles and the player name in the
  panel. Tight tracking (−0.015 to −0.02em), `text-wrap: balance`.

## Shape and depth

- Radius: 6 px for controls, 8 px for panels, 10 px for dialogs.
- Depth comes from the surface ladder and borders. Shadows only on floating
  layers (popovers, dialogs, the compare tray), and they are soft.

## Interaction

- Controls are at least 28 px tall (36 px on touch screens).
- Transitions list their properties (never `all`), 120 ms.
- Press feedback: controls darken on `:active`.
- Focus: a 2 px accent ring on `:focus-visible`, never clipped by a parent.
- Clickable table rows also contain a real button (the player name), so the
  keyboard and screen readers can reach them.
- Dialogs set `aria-modal`, move focus in on open, close on Escape and return
  focus to the opener.
- State that defines a view (filters, sort, tabs, the plan) lives in the URL,
  written with `replaceState`.

## Layout

- Sticky top bar (brand, nav, page tools), a filter bar, then the content and
  a 400 px right-hand panel. Every page has one `<h1>` (visually hidden on
  table pages) inside `<main id="content">`, and a skip link.
- Below 900 px the panel stacks: the player panel becomes a bottom sheet,
  while summaries (trade, plan) stay in the page flow.
