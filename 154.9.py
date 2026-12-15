#This file will probably run for like 20 minutes. Copy and paste into terminal and go get a coffee. It will say 9:1 when completed.
def pick_threads():
    try:
        Xt = np.random.default_rng(0).normal(size=(200, 3))
        BARTModel().sample(X_train=Xt, y_train=Xt[:, 0], num_gfr=1, num_mcmc=1,
                           general_params={"num_threads": -1})
        return -1
    except Exception:
        return 1
THREADS = pick_threads()
def bart_fit(X, y, trees, keep, burn, chains=1, weights=None, seed=1):
    b = BARTModel()
    b.sample(X_train=X, y_train=y, observation_weights=weights, num_gfr=max(10, chains),
             num_burnin=burn, num_mcmc=keep,
             general_params={"random_seed": seed, "num_threads": THREADS, "num_chains": chains},
             mean_forest_params={"num_trees": trees})
    return b
def bart_delta(b, X, rows_, u, w=None, groups=None):
    X0 = X[rows_]
    X1 = X0.copy()
    X1[:, u] += 1
    con = np.asarray(b.compute_contrast(X0, X1))
    w = np.ones(len(rows_)) if w is None else w[rows_]
    d = w @ con / w.sum()
    g = {name: w[mask[rows_]] @ con[mask[rows_]] / w[mask[rows_]].sum()
         for name, mask in (groups or {}).items()}
    return d, g
def split_share(b, p, u):
    fc = b.forest_container_mean
    counts = np.array([fc.get_forest_split_counts(i, p) for i in range(fc.num_samples())]).sum(axis=0)
    return counts[u] / counts.sum()
def summ(d, scale=1.0):
    d = np.asarray(d) * scale
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()
feats = CONTROLS + ["games30", "favored30", "upsets30"]
p, u, fv = len(feats), len(feats) - 1, len(feats) - 2
X = s[feats].values.astype(float)
y = s["mh_days"].values.astype(float)
feas = np.flatnonzero(X[:, fv] > X[:, u])
rows_ = np.sort(rng.choice(feas, min(CFG["delta_rows"], len(feas)), replace=False))
emp, age, sex = s["employment"].values, s["age_group"].values, s["sex"].values
groups = {"Men": sex == 1, "Women": sex == 2,
          "Age 18\u201334": (age >= 1) & (age <= 3), "Age 35\u201354": (age >= 4) & (age <= 7),
          "Age 55\u201364": (age >= 8) & (age <= 9), "Age 65+": (age >= 10) & (age <= 13),
          "Employed": (emp == 1) | (emp == 2), "Out of work": (emp == 3) | (emp == 4),
          "Retired": emp == 7, "Unable to work": emp == 8,
          "Homemaker or student": (emp == 5) | (emp == 6)}
b = bart_fit(X, y, CFG["bart_trees"], CFG["bart_keep"], CFG["bart_burn"], chains=2, seed=11)
d_main, d_groups = bart_delta(b, X, rows_, u, groups=groups)
share_main = split_share(b, p, u)
del b
Xf = s[CONTROLS + ["games30_future", "favored30_future", "upsets30_future"]].values.astype(float)
feas_f = np.flatnonzero(Xf[:, fv] > Xf[:, u])
rows_f = np.sort(rng.choice(feas_f, min(CFG["delta_rows"], len(feas_f)), replace=False))
b = bart_fit(Xf, y, CFG["bart_trees"], CFG["bart_keep"], CFG["bart_burn"], seed=12)
d_plac, _ = bart_delta(b, Xf, rows_f, u)
del b
b = bart_fit(X, s["fmd"].values.astype(float), CFG["bart_trees"], CFG["bart_keep"], CFG["bart_burn"], seed=13)
d_fmd, _ = bart_delta(b, X, rows_, u)
del b
w = s["weight"].values.astype(float)
w = np.where(np.isfinite(w) & (w > 0), w, np.nanmedian(w))
w = w / w.mean()
b = bart_fit(X, y, CFG["bart_trees"], CFG["bart_keep"], CFG["bart_burn"], weights=w, seed=14)
d_w, _ = bart_delta(b, X, rows_, u, w=w)
del b
def small_fit(Xs_, seed):
    bb = bart_fit(Xs_, y, CFG["perm_trees"], CFG["perm_keep"], 0, seed=seed)
    fs_ = np.flatnonzero(Xs_[:, fv] > Xs_[:, u])
    rr = np.sort(rng.choice(fs_, min(CFG["perm_rows"], len(fs_)), replace=False))
    dd, _ = bart_delta(bb, Xs_, rr, u)
    return split_share(bb, p, u), dd.mean()
real_share, real_d = small_fit(X, 100)
null_share = []
for k, u_sim in enumerate(sims):
    Xs_ = X.copy()
    Xs_[:, u] = u_sim
    null_share.append(small_fit(Xs_, 101 + k)[0])
null_share = np.array(null_share)
for name, d, sc in [("main", d_main, 1), ("placebo", d_plac, 1), ("distress (points)", d_fmd, 100),
                    ("survey weights", d_w, 1)]:
    m_, lo_, hi_, pp_ = summ(d, sc)
    print(f"{name}: {m_:+.3f} ({lo_:+.3f} to {hi_:+.3f}), P(>0) = {100 * pp_:.0f}%")
print(f"upset losses: {100 * share_main:.1f}% of splits; randomization: actual {100 * real_share:.2f}%, "
      f"re-simulated {100 * null_share.min():.2f}% to {100 * null_share.max():.2f}% "
      f"(average {100 * null_share.mean():.2f}%), {int(np.sum(null_share > real_share))} of {len(null_share)} larger, "
      f"p = {(1 + np.sum(null_share >= real_share)) / (1 + len(null_share)):.2f}")
def figure_7(d_main, d_plac, null_share, real_share):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    allv = np.concatenate([d_main, d_plac])
    bins = np.linspace(allv.min() - 1e-3, allv.max() + 1e-3, 40)
    _ = axes[0].hist(d_plac, bins=bins, weights=np.full(len(d_plac), 100 / len(d_plac)), color=LIGHT,
                     label="Placebo (games after interview)")
    _ = axes[0].hist(d_main, bins=bins, weights=np.full(len(d_main), 100 / len(d_main)), histtype="step",
                     color=BLUE, linewidth=1.8, label="Upset losses before interview")
    _ = axes[0].axvline(0, color=INK, linewidth=0.8)
    _ = axes[0].set_xlabel(r"$\Delta$: change in poor mental health days", fontsize=8.5)
    _ = axes[0].set_ylabel("Share of posterior draws (%)", fontsize=8.5)
    _ = axes[0].set_title("(a) Posterior of the average effect", fontsize=9, loc="left")
    _ = axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    style(axes[0])
    jitter = np.random.default_rng(1).uniform(-0.18, 0.18, len(null_share))
    _ = axes[1].scatter(100 * null_share, jitter, s=36, color=LIGHT, edgecolor="white", linewidth=1,
                        label="Re-simulated results")
    _ = axes[1].scatter([100 * real_share], [0], s=80, color=BLUE, edgecolor="white", linewidth=1.5,
                        label="Actual results", zorder=3)
    _ = axes[1].set_ylim(-0.5, 0.9)
    _ = axes[1].set_yticks([])
    _ = axes[1].set_xlabel("Share of BART splits on upset losses (%)", fontsize=8.5)
    _ = axes[1].set_title("(b) Randomization test", fontsize=9, loc="left")
    _ = axes[1].legend(fontsize=7, frameon=False, loc="upper center", ncol=2)
    style(axes[1])
    axes[1].grid(axis="y", visible=False)
    axes[1].grid(axis="x", color="#e5e5e5", linewidth=0.8)
    axes[1].spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_bart_tests.pdf", bbox_inches="tight")
    plt.close(fig)
figure_7(d_main, d_plac, null_share, real_share)
allrows = [("All respondents", summ(d_main))] + [(k, summ(v)) for k, v in d_groups.items()]
print("subgroup intervals excluding zero:", sum(1 for _, r in allrows[1:] if r[1] > 0 or r[2] < 0), "of", len(allrows) - 1)
def figure_8(allrows):
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i, (name, (m_, lo_, hi_, _)) in enumerate(allrows):
        yy = len(allrows) - 1 - i
        _ = ax.plot([lo_, hi_], [yy, yy], color=BLUE, linewidth=2, solid_capstyle="round")
        _ = ax.scatter([m_], [yy], s=40, color=BLUE if i else INK, edgecolor="white", linewidth=1.2, zorder=3)
    _ = ax.axvline(0, color=INK, linewidth=0.8)
    _ = ax.set_yticks(range(len(allrows)))
    _ = ax.set_yticklabels([r[0] for r in allrows][::-1], fontsize=8)
    _ = ax.set_xlabel(r"$\Delta$: change in poor mental health days (95% credible interval)", fontsize=8.5)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_subgroups.pdf", bbox_inches="tight")
    plt.close(fig)
figure_8(allrows)
print("9:1")