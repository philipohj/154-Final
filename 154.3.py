#This set of functions is exactly what it says it is, downloading data from the CDC. Once again, not a virus, it might take a few minutes.
#When completed, it will say 3:1 with a blerb of data. As you continue executing the code files, this pattern will continue so I will stop saying it after this.

BRFSS_URL = "https://www.cdc.gov/brfss/annual_data/{y}/files/LLCP{y}XPT.zip"
BRFSS_VARS = [("sex", ["SEXVAR", "SEX1", "SEX"], range(1, 3)),
              ("age_group", ["_AGEG5YR"], range(1, 14)),
              ("education", ["_EDUCAG"], range(1, 5)),
              ("income", ["_INCOMG1", "_INCOMG"], range(1, 8)),
              ("employment", ["EMPLOY1"], range(1, 9)),
              ("race", ["_RACE"], range(1, 9)),
              ("marital", ["MARITAL"], range(1, 7)),
              ("exercise", ["EXERANY2"], range(1, 3)),
              ("smoker", ["_SMOKER3"], range(1, 5))]
def load_brfss_year(year):
    zpath, xpt = RAW / f"LLCP{year}XPT.zip", RAW / f"LLCP{year}.XPT"
    if not zpath.exists():
        say(f"downloading BRFSS {year} (a few minutes)")
        zpath.write_bytes(urlopen(BRFSS_URL.format(y=year)).read())
    if not xpt.exists():
        with zipfile.ZipFile(zpath) as z:
            name = [n for n in z.namelist() if n.strip().upper().endswith(".XPT")][0]
            with z.open(name) as src, open(xpt, "wb") as dst:
                shutil.copyfileobj(src, dst)
    wanted = {"_STATE", "IDATE", "MENTHLTH", "_LLCPWT"}
    for _, cands, _ in BRFSS_VARS:
        wanted.update(cands)
    parts = [ch[[c for c in ch.columns if c in wanted]]
             for ch in pd.read_sas(xpt, format="xport", chunksize=50000)]
    return pd.concat(parts, ignore_index=True)
def clean_brfss(raw):
    df = pd.DataFrame(index=raw.index)
    df["fips"] = raw["_STATE"].astype(int)
    idate = raw["IDATE"].apply(lambda b: b.decode() if isinstance(b, bytes) else str(b))
    df["date"] = pd.to_datetime(idate.str.strip(), format="%m%d%Y", errors="coerce")
    mh = raw["MENTHLTH"].copy()
    df["mh_days"] = mh.where(~mh.isin([77, 99])).replace(88, 0)
    df["weight"] = raw.get("_LLCPWT")
    for name, cands, valid in BRFSS_VARS:
        col = next((c for c in cands if c in raw.columns), None)
        df[name] = -1 if col is None else raw[col].where(raw[col].isin(list(valid)), -1).fillna(-1).astype(int)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = np.where(df["month"] <= 7, df["year"] - 1, df["year"])
    return df
def state_daily(tg):
    frames = []
    for fips, (state, team, first) in TEAM_STATE.items():
        sub = tg[(tg["team"] == team) & (tg["season"] >= first)]
        daily = sub.groupby("date")[["game", "loss", "upset_loss"]].sum()
        daily["fips"] = fips
        frames.append(daily.reset_index())
    return pd.concat(frames, ignore_index=True)
def window_counts(daily, fips, dates, lo, hi):
    out = np.zeros((len(dates), 3))
    dates = pd.to_datetime(dates).values.astype("datetime64[D]")
    cal = pd.date_range("2010-01-01", "2027-12-31", freq="D")
    for f in np.unique(fips):
        d = daily[daily["fips"] == f]
        idx = np.where(fips == f)[0]
        mat = d.set_index("date")[["game", "loss", "upset_loss"]].reindex(cal, fill_value=0).values
        csum = np.vstack([np.zeros((1, 3)), np.cumsum(mat, axis=0)])
        pos = (dates[idx] - np.datetime64("2010-01-01", "D")).astype(int)
        out[idx] = csum[np.clip(pos + hi + 1, 0, len(cal))] - csum[np.clip(pos + lo, 0, len(cal))]
    return out
def build_sample(survey, daily):
    s = survey[survey["fips"].isin(TEAM_STATE.keys())].dropna(subset=["date", "mh_days"]).copy()
    s = s[s["season"] >= s["fips"].map({k: v[2] for k, v in TEAM_STATE.items()})]
    s["state"] = s["fips"].map({k: v[0] for k, v in TEAM_STATE.items()})
    past = window_counts(daily, s["fips"].values, s["date"], -30, -1)
    future = window_counts(daily, s["fips"].values, s["date"], 1, 30)
    s["games30"], s["losses30"], s["upsets30"] = past.T
    s["games30_future"], s["losses30_future"], s["upsets30_future"] = future.T
    s = s[s["games30"] >= 1].copy()
    s["fmd"] = (s["mh_days"] >= 14).astype(int)
    s["state_season"] = s["state"] + "-" + s["season"].astype(str)
    return s.reset_index(drop=True)
if not (DATA / "analysis_sample.csv").exists():
    survey = pd.concat([clean_brfss(load_brfss_year(y)) for y in (2022, 2023, 2024)], ignore_index=True)
    build_sample(survey, state_daily(tg)).to_csv(DATA / "analysis_sample.csv", index=False)
s = pd.read_csv(DATA / "analysis_sample.csv", parse_dates=["date"])
print("3:1", len(s), "respondents in", s["state"].nunique(), "states")