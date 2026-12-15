#

r0 = np.random.default_rng(0)
Xp = np.column_stack([r0.integers(0, 6, 400), r0.integers(0, 3, 400), r0.integers(0, 10, 400)])
mp = BayesianCART(Xp, r0.normal(size=400), min_leaf=20, prior_only=True)
direct = np.array([len(mp.leaves(simulate_prior_tree(mp, r0))) for _ in range(CFG["prior_draws"])])
sizes = []
for ch in range(4):
    _ = mp.run(CFG["prior_iter"], seed=ch, burn=2000, thin=5,
               callback=lambda t, k: sizes.append(len(mp.leaves(t))))
sizes = np.array(sizes)
top = max(direct.max(), sizes.max())
diff = max(abs((direct == L).mean() - (sizes == L).mean()) for L in range(1, top + 1))
yml = np.random.default_rng(5).normal(5, 2, 12)
mml = BayesianCART(np.arange(12)[:, None].astype(float), yml, a=0.5, nu=4, lam=3.0, mu_bar=4.0, min_leaf=3)
T1 = mml.root_tree()
T2 = mml._grow(T1, np.random.default_rng(1))[0]
def numeric_log_ml(tree):
    grid = np.linspace(np.log(1e-4), np.log(1e4), 200001)
    s2 = np.exp(grid)
    tot = np.zeros_like(s2)
    for k in mml.leaves(tree):
        yy = yml[tree[k]["idx"]]
        nn = len(yy)
        S = ((yy - mml.mu_bar) ** 2).sum() - ((yy - mml.mu_bar).sum()) ** 2 / (mml.a + nn)
        tot += -0.5 * nn * np.log(2 * np.pi * s2) + 0.5 * np.log(mml.a / (mml.a + nn)) - S / (2 * s2)
    tot += stats.invgamma(mml.nu / 2, scale=mml.nu * mml.lam / 2).logpdf(s2) + grid
    return logsumexp(tot) + np.log(grid[1] - grid[0])
r42 = np.random.default_rng(42)
Xs = np.column_stack([r42.integers(1, 9, 5000), r42.integers(1, 14, 5000), r42.integers(1, 5, 5000),
                      r42.integers(1, 3, 5000),
                      r42.choice([0, 1, 2, 3], 5000, p=[.72, .23, .04, .01])]).astype(float)
fs = np.where(Xs[:, 0] <= 7, np.where(Xs[:, 1] <= 6, 6.0, 3.0), np.where(Xs[:, 3] <= 1, 9.0, 13.0))
ms = BayesianCART(Xs, fs + r42.normal(0, 7.5, 5000), alpha=0.95, beta=1.0, min_leaf=25)
def add_split(tree, nid, var, val):
    node = tree[nid]
    c = int(np.searchsorted(ms.uniq[var], val))
    go = ms.codes[node["idx"], var] <= c
    lid = max(tree) + 1
    tree[nid] = dict(node, var=var, cut=c, left=lid, right=lid + 1)
    tree[lid] = ms._make_node(node["idx"][go], node["depth"] + 1, nid)
    tree[lid + 1] = ms._make_node(node["idx"][~go], node["depth"] + 1, nid)
    return lid, lid + 1
T = ms.root_tree()
l_, r_ = add_split(T, 0, 0, 7)
_ = add_split(T, l_, 1, 6)
_ = add_split(T, r_, 3, 1)
true_lp = ms.log_post(T)
traces, bests, found, uses_u = [], [], 0, 0
for ch in range(CFG["restarts"]):
    tr_ = ms.run(CFG["sim_iter"], seed=100 + ch)
    traces.append(tr_["log_post"])
    bests.append(tr_["best_log_post"])
    found += int(np.allclose(ms.predict(tr_["best_tree"], Xs), ms.predict(T, Xs)))
    uses_u += int(4 in ms.vars_used(tr_["best_tree"]))
def figure_4(traces, bests, true_lp):
    best = int(np.argmax(bests))
    step = max(1, CFG["sim_iter"] // 400)
    x = np.arange(1, CFG["sim_iter"] + 1)[::step]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for k, t in enumerate(traces):
        if k != best:
            _ = ax.plot(x, t[::step], color=LIGHT, linewidth=1)
    _ = ax.plot(x, traces[best][::step], color=BLUE, linewidth=1.4, label="Restart with the highest posterior")
    _ = ax.plot([], [], color=LIGHT, linewidth=1.5, label="Other restarts")
    _ = ax.axhline(true_lp, color=INK, linewidth=1, linestyle="--", label="True tree")
    lo = np.percentile(np.concatenate(traces), 5)
    _ = ax.set_ylim(lo, true_lp + 0.15 * (true_lp - lo))
    _ = ax.set_xlabel("Iteration", fontsize=8.5)
    _ = ax.set_ylabel("Log posterior", fontsize=8.5)
    style(ax)
    _ = ax.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_bcart_sim.pdf", bbox_inches="tight")
    plt.close(fig)
figure_4(traces, bests, true_lp)
print("6:1")