
class Schedule:
    BASE = np.datetime64("2015-01-01", "D")
    def __init__(self, games):
        g = games[games["result"].notna()].copy()
        g["gameday"] = pd.to_datetime(g["gameday"])
        home = pd.DataFrame({"team": g["home_team"], "date": g["gameday"],
                             "margin": g["result"], "spread": g["spread_line"]})
        away = pd.DataFrame({"team": g["away_team"], "date": g["gameday"],
                             "margin": -g["result"], "spread": -g["spread_line"]})
        tg_ = pd.concat([home, away], ignore_index=True)
        tg_["game"] = 1
        tg_["favored"] = (tg_["spread"] >= 3).astype(int)
        tg_["upset"] = ((tg_["margin"] < 0) & (tg_["spread"] >= 3)).astype(int)
        self.tg = tg_.reset_index(drop=True)
        self.cal = pd.date_range("2015-01-01", "2027-12-31", freq="D")
        self.csum = self._cumulate(self.tg)
        fav = self.tg[self.tg["favored"] == 1]
        self.loss_model = LogisticRegression(C=1e6).fit(fav[["spread"]].values, fav["upset"].values)
        self.p_upset = np.zeros(len(self.tg))
        f = self.tg["favored"].values == 1
        self.p_upset[f] = self.loss_model.predict_proba(self.tg.loc[f, ["spread"]].values)[:, 1]
    def _cumulate(self, tg_):
        csum = {}
        for team, d in tg_.groupby("team"):
            mat = d.groupby("date")[["game", "favored", "upset"]].sum().reindex(self.cal, fill_value=0).values
            csum[team] = np.vstack([np.zeros((1, 3)), np.cumsum(mat, axis=0)])
        return csum
    def resimulate(self, rng):
        new = object.__new__(Schedule)
        new.cal = self.cal
        tg_ = self.tg.copy()
        tg_["upset"] = (rng.random(len(tg_)) < self.p_upset).astype(int) * tg_["favored"]
        new.csum = self._cumulate(tg_)
        return new
    def window(self, teams, dates, lo, hi):
        out = np.zeros((len(teams), 3))
        pos = (pd.to_datetime(dates).values.astype("datetime64[D]") - self.BASE).astype(int)
        teams = np.asarray(teams)
        for t in np.unique(teams):
            r = np.flatnonzero(teams == t)
            out[r] = self.csum[t][pos[r] + hi + 1] - self.csum[t][pos[r] + lo]
        return out
rng = np.random.default_rng(2026)
sched = Schedule(games)
teams = s["fips"].map({k: v[1] for k, v in TEAM_STATE.items()}).values
past = sched.window(teams, s["date"], -30, -1)
fut = sched.window(teams, s["date"], 1, 30)
s["favored30"], s["favored30_future"] = past[:, 1], fut[:, 1]
sims = [sched.resimulate(rng).window(teams, s["date"], -30, -1)[:, 2] for _ in range(CFG["sims"])]
fav = sched.tg["favored"] == 1
print("7:1")