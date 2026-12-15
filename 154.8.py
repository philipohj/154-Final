
def draw_tree(model, tree, path):
    order, ypos = [], {}
    def walk(nid):
        v = tree[nid]
        if v["left"] is None:
            ypos[nid] = -len(order)
            order.append(nid)
        else:
            walk(v["left"])
            walk(v["right"])
            ypos[nid] = (ypos[v["left"]] + ypos[v["right"]]) / 2
    walk(0)
    means = model.leaf_means(tree)
    depth = {k: v["depth"] for k, v in tree.items()}
    D = max(depth.values())
    def text(k):
        v = tree[k]
        if v["left"] is None:
            return f"{means[k]:.1f} days\n$n$ = {v['n']:,}"
        return (f"{LABELS[model.names[v['var']]]} $\\leq$ {model.uniq[v['var']][v['cut']]:g}"
                f"\n$n$ = {v['n']:,}")
    row_h = 0.32
    fig = plt.figure(figsize=(7.2, row_h * len(order) + 0.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    txt = {}
    for k in tree:
        leaf = tree[k]["left"] is None
        txt[k] = ax.text(0, 0, text(k), fontsize=6.5, ha="left", va="center", linespacing=1.1,
                         bbox=dict(boxstyle="round,pad=0.25", fc="#eef3fb" if leaf else "white",
                                   ec="#7fa9e8" if leaf else "#b0b0b0", lw=0.6))
    fig.canvas.draw()
    inv = fig.dpi_scale_trans.inverted()
    width = {k: t.get_bbox_patch().get_window_extent().transformed(inv).width for k, t in txt.items()}
    colw = [max([width[k] for k in tree if depth[k] == d] + [0]) for d in range(D + 1)]
    gap = 0.22
    xcol = np.concatenate([[0.05], 0.05 + np.cumsum(np.array(colw) + gap)])
    W, H = xcol[-1], row_h * len(order) + 0.2
    ax.set_xlim(0, W)
    ax.set_ylim(-(len(order) - 1) * row_h - 0.1 - row_h / 2, 0.1 + row_h / 2)
    fig.set_size_inches(W, H)
    pad = 0.25 * 6.5 / 72
    for k, t in txt.items():
        t.set_position((xcol[depth[k]] + pad, ypos[k] * row_h))
    for k, v in tree.items():
        if v["left"] is None:
            continue
        x0 = xcol[depth[k]] + width[k]
        xm = xcol[depth[k] + 1] - gap / 2
        for c in (v["left"], v["right"]):
            ax.plot([x0, xm, xm, xcol[depth[k] + 1]],
                    [ypos[k] * row_h, ypos[k] * row_h, ypos[c] * row_h, ypos[c] * row_h],
                    color="#9c9c9c", linewidth=0.7, zorder=0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
s["upsets30_shuffled"] = rng.permutation(s["upsets30"].values)
feats = CONTROLS + ["games30", "favored30", "upsets30", "upsets30_shuffled"]
perm = rng.permutation(len(s))
tr_i, te_i = perm[:CFG["bc_n"]], perm[CFG["bc_n"]:2 * CFG["bc_n"]]
Xtr, ytr = s.loc[tr_i, feats].values.astype(float), s.loc[tr_i, "mh_days"].values.astype(float)
Xte, yte = s.loc[te_i, feats].values.astype(float), s.loc[te_i, "mh_days"].values.astype(float)
u, fv = feats.index("upsets30"), feats.index("favored30")
feas = Xte[:, fv] > Xte[:, u]
X1 = Xte[feas].copy()
X1[:, u] += 1
model = BayesianCART(Xtr, ytr, feature_names=feats, alpha=0.95, beta=1.0, min_leaf=25)
pred_sum = np.zeros(len(yte))
used, leaves, deltas, chain_used, bc_traces, bc_bests = [], [], [], [], [], []
for ch in range(CFG["restarts"]):
    ch_used = []
    def keep_draw(t, k):
        global pred_sum
        vu = model.vars_used(t)
        row = np.zeros(len(feats), bool)
        row[list(vu)] = True
        used.append(row)
        ch_used.append(u in vu)
        leaves.append(len(model.leaves(t)))
        pred_sum = pred_sum + model.predict(t, Xte)
        deltas.append(np.mean(model.predict(t, X1) - model.predict(t, Xte[feas])) if u in vu else 0.0)
    tr_ = model.run(CFG["bc_iter"], seed=1000 + ch, burn=CFG["bc_burn"], thin=CFG["bc_thin"], callback=keep_draw)
    bc_traces.append(tr_["log_post"])
    bc_bests.append((tr_["best_log_post"], tr_["best_tree"]))
    chain_used.append(np.mean(ch_used))
used, deltas = np.array(used), np.array(deltas)
best_lp, best_tree = max(bc_bests, key=lambda b: b[0])
share = used.mean(axis=0)
path_ = DecisionTreeRegressor(min_samples_leaf=25, random_state=0).cost_complexity_pruning_path(Xtr, ytr)
alphas = np.unique(np.quantile(path_.ccp_alphas, np.linspace(0, 0.995, 40)))
greedy = GridSearchCV(DecisionTreeRegressor(min_samples_leaf=25, random_state=0), {"ccp_alpha": alphas},
                      cv=5, scoring="neg_mean_squared_error").fit(Xtr, ytr).best_estimator_
forest = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
                               random_state=0).fit(Xtr, ytr)
bart5k = BARTModel()
bart5k.sample(X_train=Xtr, y_train=ytr, X_test=Xte, num_gfr=10, num_burnin=100,
              num_mcmc=CFG["bc_bart_mcmc"], general_params={"random_seed": 3})
rmse_ = lambda p_: np.sqrt(np.mean((yte - p_) ** 2))
def figure_5(bc_traces, bc_bests, share, feats):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    step = max(1, CFG["bc_iter"] // 400)
    x = np.arange(1, CFG["bc_iter"] + 1)[::step]
    best_k = int(np.argmax([b[0] for b in bc_bests]))
    for k, t in enumerate(bc_traces):
        if k != best_k:
            _ = axes[0].plot(x, t[::step], color=LIGHT, linewidth=0.9)
    _ = axes[0].plot(x, bc_traces[best_k][::step], color=BLUE, linewidth=1.3)
    lo = np.percentile(np.concatenate([t[CFG["bc_burn"]:] for t in bc_traces]), 1)
    hi = max(b[0] for b in bc_bests)
    _ = axes[0].set_ylim(lo - 0.3 * (hi - lo), hi + 0.15 * (hi - lo))
    _ = axes[0].set_xlabel("Iteration", fontsize=8.5)
    _ = axes[0].set_ylabel("Log posterior", fontsize=8.5)
    _ = axes[0].set_title("(a) Ten restarts of the sampler", fontsize=9, loc="left")
    style(axes[0])
    order = np.argsort(share)[::-1]
    names = [LABELS[feats[j]] for j in order][::-1]
    vals = (100 * share[order])[::-1]
    colors = [BLUE if nm == "Upset losses" else (GRAY if nm.endswith("shuffled") else LIGHT) for nm in names]
    _ = axes[1].barh(names, vals, color=colors, height=0.7)
    for yy, v in enumerate(vals):
        _ = axes[1].text(v + 1.5, yy, f"{v:.0f}%", va="center", fontsize=7, color="#444444")
    _ = axes[1].set_xlim(0, 115)
    _ = axes[1].set_xlabel("Share of posterior trees that split on it", fontsize=8.5)
    _ = axes[1].set_title("(b) Variables used by the trees", fontsize=9, loc="left")
    style(axes[1])
    axes[1].grid(axis="y", visible=False)
    axes[1].grid(axis="x", color="#e5e5e5", linewidth=0.8)
    axes[1].tick_params(axis="y", labelsize=7.5, length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_bcart_survey.pdf", bbox_inches="tight")
    plt.close(fig)
figure_5(bc_traces, bc_bests, share, feats)
draw_tree(model, best_tree, FIGURES / "fig_bcart_tree.pdf")
print("8:1")