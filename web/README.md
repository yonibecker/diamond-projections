# Diamond Projections — web front end

The Next.js (App Router, TypeScript) front end for the front-office rebuild
(Phase 5 in `CLAUDE.md`). It has two pages: **Rankings** (`/`) and
**Methodology** (`/methodology`).

It runs entirely on bundled **fixture data** until the Phase 4 FastAPI backend
exists. The fixtures are 150 fictional players with simulated numbers, and the
UI shows a "Fixture data" badge whenever it is serving them.

## Run

Requires Node 20+.

```bash
cd web
npm install
npm run dev            # http://localhost:3000
```

To point the UI at the real API, set the env var (it includes the version prefix):

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000/v1 npm run dev
```

To stress the virtualized table in fixture mode, inflate the fixtures with
synthetic clones:

```bash
NEXT_PUBLIC_FIXTURE_ROWS=1500 npm run dev
```

Other scripts:

| Script | What it does |
|---|---|
| `npm run build` / `npm start` | Production build and serve. Both pages are static. |
| `npm run lint` | ESLint (`next/core-web-vitals` + TypeScript). |
| `npm run typecheck` | `tsc --noEmit`. |
| `npm test` | Vitest: query/URL round-trip, fixture-backend semantics, HTTP client, components. |
| `npm run fixtures` | Regenerate `fixtures/*.json` (seeded, deterministic). |

## Layout

```
API_CONTRACT.md        The v1 API contract. Phase 4 implements exactly this.
fixtures/              Generated fixture JSON (players, trajectories, comps, meta).
scripts/generate-fixtures.mjs
src/lib/types.ts       TypeScript mirror of the contract.
src/lib/api.ts         Data layer: real API if NEXT_PUBLIC_API_URL is set, else fixtures (lazy-loaded).
src/lib/fixture-api.ts In-process reference implementation of the contract (filters, sort, paging).
src/lib/query.ts       RankingsQuery <-> URL params (same names as the API).
src/lib/hooks.ts       Fetch/cache hooks, including paged rankings.
src/components/        Table (virtualized), filters, detail panel, chart, compare, help.
```

## Rankings page behaviour

- **URL state.** Filters and sort use the API's own param names
  (`?position=SS,CF&age_max=25&sort=surplus`). The UI adds `player=<id>`,
  `compare=<id>,<id>`, and `view=compare`, so any view can be shared as a link.
  Filter changes push a history entry. Row selection replaces the current one.
- **Table.** Window-virtualized with `@tanstack/react-virtual`, at about 40 DOM rows no
  matter how many rows there are. It pages `/rankings` 200 rows at a time as you scroll.
  Ranks are over the full population, so filtering never renumbers them.
- **Keyboard.**

  | Key | Action |
  |---|---|
  | `J` / `K` (or arrows) | Move the row selection |
  | `/` | Search |
  | `F` | Open the next filter (cycles) |
  | `S` / `Shift+S` | Cycle the sort key / flip the order |
  | `C` | Add or remove the selected player from compare |
  | `V` | Open compare (2–4 players) |
  | `X` | Clear compare |
  | `T` | Toggle theme |
  | `?` | Help |
  | `Esc` | Close the open popover, sheet, or dialog |

- **Themes.** Dark-first. The UI follows the OS setting unless you toggle it, and the choice is saved in `localStorage`.
- **Phones.** Below 900px the detail panel becomes a bottom sheet. Below 640px
  the table drops to rank, player, RoC fWAR, and surplus, and search moves to its own row.
