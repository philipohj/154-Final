#This is the first technical file. It sets up CART and Random Forest and runs them.
def cv_rmse(make_model, X, y, groups):
    preds = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if make_model is None:
            preds[te] = y[tr].mean()
        else:
            preds[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    return float(np.sqrt(np.mean((y - preds) ** 2)))
def rf():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=0.5,
                                 max_samples=0.3, n_jobs=-1, random_state=0)

def cart():
    return DecisionTreeRegressor(max_depth=4, min_samples_leaf=500, random_state=0)

y = s["mh_days"].values.astype(float)
groups = s["state_season"].values
specs = [("Mean only (benchmark)", None, []),
         ("CART, controls", cart, CONTROLS),
         ("CART, controls + upset losses", cart, CONTROLS + ["upsets30"]),
         ("Random forest, controls", rf, CONTROLS),
         ("Random forest, controls + upset losses", rf, CONTROLS + ["upsets30"]),
         ("Random forest, controls + placebo (future upsets)", rf, CONTROLS + ["upsets30_future"])]
rows = []
for label, make_model, feats in specs:
    X = s[feats].values.astype(float) if feats else np.zeros((len(y), 1))
    rows.append((label, cv_rmse(make_model, X, y, groups)))
feats = CONTROLS + ["upsets30"]
tr, te = next(GroupKFold(n_splits=2).split(s, y, groups))
m = rf().fit(s.loc[tr, feats].values.astype(float), y[tr])
pi = permutation_importance(m, s.loc[te, feats].values.astype(float), y[te], n_repeats=20,
                            random_state=0, scoring="neg_root_mean_squared_error")
pi_mean, pi_sd = pi.importances_mean[-1], pi.importances_std[-1]
s["ub"] = np.where(s["upsets30"] >= 2, "2+", s["upsets30"].astype(int).astype(str))
s["ub_f"] = np.where(s["upsets30_future"] >= 2, "2+", s["upsets30_future"].astype(int).astype(str))
lines = []
for b in ["0", "1", "2+"]:
    g = s[s["ub"] == b]
    lines.append(f"{b} & {len(g):,} & {g['mh_days'].mean():.2f} & "
                 f"{g['mh_days'].std() / np.sqrt(len(g)):.2f} & {100 * g['fmd'].mean():.1f} \\\\")
_ = (RESULTS / "table_by_upsets.tex").write_text("\n".join(lines) + "\n")
base = rows[0][1]
_ = (RESULTS / "table_models.tex").write_text("\n".join(
    f"{a.replace('&', chr(92) + '&')} & {r:.4f} & {r - base:+.4f} \\\\" for a, r in rows) + "\n")
rmse = dict(rows)
write_macros(RESULTS / "survey_numbers.tex", {
    "NSample": f"{len(s):,}", "NStates": str(s["state"].nunique()),
    "NStateSeasons": f"{s['state_season'].nunique():,}", "SurveyYears": "2022, 2023, 2024",
    "MeanMH": f"{s['mh_days'].mean():.2f}", "ShareFMD": f"{100 * s['fmd'].mean():.1f}",
    "ShareAnyUpset": f"{100 * (s['upsets30'] >= 1).mean():.1f}",
    "DeltaRMSE": f"{rmse[specs[4][0]] - rmse[specs[3][0]]:+.4f}",
    "DeltaRMSEPlacebo": f"{rmse[specs[5][0]] - rmse[specs[3][0]]:+.4f}",
    "PermImp": f"{pi_mean:.4f}", "PermImpSD": f"{pi_sd:.4f}", "ResultsReady": "1"})
print(*lines, sep="\n")
print(*[f"{a}: {r:.4f}" for a, r in rows], sep="\n")
def figures_2_and_3(s, y):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, col, title in [(axes[0], "ub", "Upset losses, 30 days BEFORE interview"),
                           (axes[1], "ub_f", "Placebo: upset losses, 30 days AFTER")]:
        g = s.groupby(col)["mh_days"].agg(["mean", "std", "count"]).reindex(["0", "1", "2+"]).dropna()
        x = np.arange(len(g))
        ax.errorbar(x, g["mean"], yerr=1.96 * g["std"] / np.sqrt(g["count"]), fmt="o", color=BLUE,
                    ecolor=BLUE, elinewidth=2, capsize=0, markersize=8, markeredgecolor="#ffffff",
                    markeredgewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(g.index)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(-0.5, len(g) - 0.5)
        style(ax)
        ax.set_xlabel("Number of upset losses", fontsize=8.5)
    axes[0].set_ylabel("Mean poor mental health days\n(95% CI)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_mh_by_upsets.pdf", bbox_inches="tight")
    plt.close(fig)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=0)
    tree.fit(s[CONTROLS + ["upsets30"]].values.astype(float), y)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    _ = plot_tree(tree, feature_names=CONTROLS + ["upsets30"], filled=False, impurity=False,
                  rounded=True, fontsize=8, ax=ax, precision=2)
    fig.savefig(FIGURES / "fig_cart.pdf", bbox_inches="tight")
    plt.close(fig)
figures_2_and_3(s, y)
print("4:1 figures/fig_mh_by_upsets.pdf, figures/fig_cart.pdf")