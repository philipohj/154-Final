#This code downloads the NFL data from the open source NFL data repository on github. It is NOT downloading a virus. Don't worry about it...
#This one will say 2:1 when it is done. Start worrying if it doesn't show.

NFL_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
if not (RAW / "nfl_games.csv").exists():
    _ = (RAW / "nfl_games.csv").write_bytes(urlopen(NFL_URL).read())
games = pd.read_csv(RAW / "nfl_games.csv")
games = games[pd.to_datetime(games["gameday"]) <= "2026-11-30"].reset_index(drop=True)
def team_games(games):
    g = games[games["result"].notna()].copy()
    g["gameday"] = pd.to_datetime(g["gameday"])
    home = pd.DataFrame({"team": g["home_team"], "season": g["season"], "date": g["gameday"],
                         "margin": g["result"], "spread": g["spread_line"]})
    away = pd.DataFrame({"team": g["away_team"], "season": g["season"], "date": g["gameday"],
                         "margin": -g["result"], "spread": -g["spread_line"]})
    tg = pd.concat([home, away], ignore_index=True)
    tg["loss"] = (tg["margin"] < 0).astype(int)
    tg["favored3"] = (tg["spread"] >= 3).astype(int)
    tg["upset_loss"] = tg["loss"] * tg["favored3"]
    tg["game"] = 1
    return tg
def nfl_heatmap(tg):
    keep = []
    for fips, (state, team, first) in TEAM_STATE.items():
        t = tg[(tg["team"] == team) & (tg["season"] >= first) & tg["season"].between(2011, 2024)].copy()
        t["label"] = f"{team} ({state})"
        keep.append(t)
    t = pd.concat(keep)
    per_season = t.groupby(["label", "season"])["upset_loss"].sum()
    n_fav, n_up = int(t["favored3"].sum()), int(t["upset_loss"].sum())
    macros = {"NflGames": f"{int(t['game'].sum()):,}", "NflFavored": f"{n_fav:,}",
              "NflUpsets": f"{n_up:,}", "NflUpsetRate": f"{100 * n_up / n_fav:.0f}",
              "NflTeamSeasons": f"{len(per_season):,}",
              "NflUpsetsPerSeason": f"{per_season.mean():.1f}",
              "NflFirstSeason": "2011", "NflLastSeason": "2024"}
    write_macros(RESULTS / "nfl_numbers.tex", macros)
    print(macros)
    mat = per_season.unstack("season").reindex(columns=list(range(2011, 2025)))
    mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
    ramp = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    vmax = int(np.nanmax(mat.values))
    cmap = ListedColormap(ramp[: vmax + 1])
    cmap.set_bad("#ffffff")
    norm = BoundaryNorm(np.arange(-0.5, vmax + 1.5), cmap.N)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.imshow(np.ma.masked_invalid(mat.values), cmap=cmap, norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "\u2013", ha="center", va="center", fontsize=7, color="#9c9c9c")
            else:
                ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v >= 4 else "#1f1f1f")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([str(c) for c in mat.columns], fontsize=7.5)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=7.5)
    ax.set_xlabel("NFL season", fontsize=8.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, mat.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0]), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_upsets_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
tg = team_games(games)
nfl_heatmap(tg)
print("2:1")