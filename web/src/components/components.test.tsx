import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FilterBar } from "./FilterBar";
import { BandBar } from "./bits";
import { TrajectoryChart } from "./TrajectoryChart";
import { Deferrals, ModelViews, SideViews } from "./DetailPanel";
import { PlayerView } from "./PlayerView";
import type { FiltersResponse, PlayerDetail, RankingsQuery, TrajectoryResponse } from "@/lib/types";

vi.mock("next/navigation", () => ({
  useParams: () => ({ id: "fx-0001" }),
  usePathname: () => "/players/fx-0001",
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

const options: FiltersResponse = {
  positions: [
    { value: "SS", label: "SS", count: 3, player_type: "hitter" },
    { value: "SP", label: "SP", count: 2, player_type: "pitcher" },
  ],
  orgs: [{ value: "PIT", label: "Pittsburgh Pirates", count: 4 }],
  statuses: [{ value: "prospect", label: "Prospect", count: 5 }],
  contract_statuses: [{ value: "arb", label: "Arbitration", count: 1 }],
  age: { min: 17, max: 40 },
  service: { min: 0, max: 12 },
};

function setup(query: RankingsQuery = {}, open: Parameters<typeof FilterBar>[0]["open"] = null) {
  const onChange = vi.fn();
  const onSort = vi.fn();
  const setOpen = vi.fn();
  render(
    <FilterBar
      query={query}
      options={options}
      onChange={onChange}
      onClear={vi.fn()}
      sort="roc_war"
      order="desc"
      onSort={onSort}
      total={42}
      open={open}
      setOpen={setOpen}
    />,
  );
  return { onChange, onSort, setOpen };
}

describe("FilterBar", () => {
  it("summarises active filters on the chips", () => {
    setup({ position: ["SS", "CF"], age_min: 22, age_max: 25.9, status: ["prospect"] });
    expect(screen.getByRole("button", { name: /Pos: SS, CF/ })).toHaveClass("on");
    expect(screen.getByRole("button", { name: /Age 22–25/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Status: Prospect/ })).toBeInTheDocument();
    expect(screen.getByText("42 players")).toBeInTheDocument();
  });

  it("toggles a position from the popover", async () => {
    const { onChange } = setup({ position: ["SS"] }, "position");
    const dialog = screen.getByRole("dialog", { name: /position filter/ });
    await userEvent.click(within(dialog).getByLabelText("SP"));
    expect(onChange).toHaveBeenCalledWith({ position: ["SS", "SP"] });
    await userEvent.click(within(dialog).getByLabelText("SS"));
    expect(onChange).toHaveBeenLastCalledWith({ position: undefined });
  });

  it("sort buttons call onSort", async () => {
    const { onSort } = setup();
    await userEvent.click(screen.getByRole("button", { name: "Surplus $" }));
    expect(onSort).toHaveBeenCalledWith("surplus");
    expect(screen.getByRole("button", { name: "RoC fWAR" })).toHaveAttribute("aria-pressed", "true");
  });
});

describe("BandBar", () => {
  it("places p10/p90 and the mean tick on the shared axis", () => {
    const { container } = render(<BandBar band={{ p10: 10, p50: 15, p90: 40, mean: 20 }} max={80} width={80} />);
    const rects = container.querySelectorAll("rect");
    expect(rects[1].getAttribute("x")).toBe("10");
    expect(rects[1].getAttribute("width")).toBe("30");
    expect(rects[2].getAttribute("x")).toBe("19");
  });
});

describe("TrajectoryChart", () => {
  it("draws past, projected and band paths", () => {
    const t: TrajectoryResponse = {
      player_id: "x",
      past: [
        { season: 2025, age: 24, war: 2.1, pa: 500, ip: null },
        { season: 2026, age: 25, war: 3.4, pa: 600, ip: null },
      ],
      projected: [
        { season: 2027, age: 26, p10: 1, p50: 3.5, p90: 5.5, mean: 3.4, p_active: 0.98 },
        { season: 2028, age: 27, p10: 0.8, p50: 3.6, p90: 6, mean: 3.5, p_active: 0.97 },
      ],
    };
    const { container } = render(<TrajectoryChart series={[{ trajectory: t, color: "red", label: "Test" }]} />);
    expect(screen.getByRole("img", { name: /Test/ })).toBeInTheDocument();
    // band + past line + mean line
    expect(container.querySelectorAll("path").length).toBe(3);
    expect(container.querySelectorAll("circle").length).toBe(2);
    expect(screen.getByText("today")).toBeInTheDocument();
  });
});

describe("ModelViews", () => {
  it("shows each model's own projection and weight", () => {
    const band = (mean: number) => ({ p10: mean - 2, p50: mean - 1, p90: mean + 10, mean });
    const p = {
      mlb_model_weight: 1,
      model_views: {
        prospect: { roc_war: band(12), war_3yr: band(3.1) },
        mlb: { roc_war: band(1.8), war_3yr: band(0.9) },
      },
    } as unknown as PlayerDetail;
    render(<dl><ModelViews p={p} /></dl>);
    expect(screen.getByText("Prospect model").nextSibling?.textContent).toMatch(/RoC 12\.0 .*weight 0%/);
    expect(screen.getByText("MLB model").nextSibling?.textContent).toMatch(/RoC 1\.8 .*weight 100%/);
  });
});

describe("SideViews", () => {
  it("shows hitting and pitching projections for two-way players", () => {
    const band = (mean: number) => ({ p10: mean - 2, p50: mean - 1, p90: mean + 10, mean });
    const p = {
      two_way_sides: {
        hitting: { roc_war: band(12.1), war_3yr: band(7.5) },
        pitching: { roc_war: band(6.3), war_3yr: band(4.2) },
      },
    } as unknown as PlayerDetail;
    render(<dl><SideViews p={p} /></dl>);
    expect(screen.getByText("Hitting").nextSibling?.textContent).toMatch(/RoC 12\.1 .*3-yr 7\.5/);
    expect(screen.getByText("Pitching").nextSibling?.textContent).toMatch(/RoC 6\.3 .*3-yr 4\.2/);
  });
});

describe("Deferrals", () => {
  it("lists deferred money and its present value", () => {
    const p = {
      contract: { deferrals: "$68 million deferred annually", guaranteed_remaining_pv_m: 322.5 },
    } as unknown as PlayerDetail;
    render(<dl><Deferrals p={p} /></dl>);
    expect(screen.getByText("Deferred").nextSibling?.textContent).toMatch(/\$68 million deferred annually .*present value/);
  });
});

describe("PlayerView", () => {
  it("shows a player's career stats, outlook and comps", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    render(<PlayerView />);
    expect(await screen.findByRole("heading", { level: 1, name: "Aaron Winslow" })).toBeInTheDocument();
    const stats = await screen.findByRole("region", { name: "Career stats" });
    expect(within(stats).getByRole("columnheader", { name: "ERA" })).toBeInTheDocument();
    expect(within(stats).getAllByText("MLB").length).toBeGreaterThan(0);
    expect(await screen.findByRole("region", { name: "Projection by season" })).toBeInTheDocument();
    expect(await screen.findByText("Comparable players")).toBeInTheDocument();
  });
});
