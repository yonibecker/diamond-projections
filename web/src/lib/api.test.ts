// Exercises the real-API path: NEXT_PUBLIC_API_URL set, fetch mocked.
describe("api client (HTTP mode)", () => {
  beforeEach(() => {
    vi.resetModules();
    vi.stubEnv("NEXT_PUBLIC_API_URL", "https://api.example.test/v1/");
  });
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it("builds contract URLs", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const { api, USING_FIXTURES } = await import("./api");
    expect(USING_FIXTURES).toBe(false);
    await api.rankings({ position: ["SS", "CF"], age_max: 25, sort: "surplus", limit: 200, offset: 400 });
    await api.player("fx/1");
    await api.trajectory("p1");
    await api.comps("p1", 5);
    await api.filters();
    await api.meta();
    const urls = fetchMock.mock.calls.map((c) => decodeURIComponent(String((c as unknown[])[0])));
    expect(urls).toEqual([
      "https://api.example.test/v1/rankings?position=SS,CF&age_max=25&sort=surplus&limit=200&offset=400",
      "https://api.example.test/v1/players/fx/1",
      "https://api.example.test/v1/players/p1/trajectory",
      "https://api.example.test/v1/players/p1/comps?limit=5",
      "https://api.example.test/v1/filters",
      "https://api.example.test/v1/meta",
    ]);
  });

  it("surfaces contract error bodies", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error: { code: "not_found", message: "player x not found" } }), { status: 404 }),
      ),
    );
    const { api, ApiRequestError } = await import("./api");
    const err = await api.player("x").catch((e) => e);
    expect(err).toBeInstanceOf(ApiRequestError);
    expect(err).toMatchObject({ status: 404, code: "not_found", message: "player x not found" });
  });
});
