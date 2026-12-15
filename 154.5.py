#This is the official BART code setup file. It basically sets up all the information necessary to generate visuals and whatnot. When it is finished running, 5:1 will appear and you can then run the next file.
#Even if no information appears, it still has made changes to the stored data in the directory. Do NOT spam run this file!
MOVE_PROBS = np.array([0.25, 0.25, 0.40, 0.10])
class BayesianCART:
    def __init__(self, X, y, feature_names=None, alpha=0.95, beta=1.0, a=1/3, nu=3.0,
                 lam=None, mu_bar=None, min_leaf=25, prior_only=False):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.n, self.p = self.X.shape
        self.names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(self.p)]
        self.alpha, self.beta, self.a, self.nu = alpha, beta, a, nu
        self.lam = float(np.var(self.y)) if lam is None else lam
        self.mu_bar = float(np.mean(self.y)) if mu_bar is None else mu_bar
        self.min_leaf, self.prior_only = min_leaf, prior_only
        self.uniq = [np.unique(self.X[:, j]) for j in range(self.p)]
        self.codes = np.column_stack([np.searchsorted(self.uniq[j], self.X[:, j])
                                      for j in range(self.p)]).astype(np.int64)
        self.K = np.array([len(u) for u in self.uniq])
        self.y2 = self.y ** 2
    def _make_node(self, idx, depth, parent):
        return {"idx": idx, "depth": depth, "parent": parent, "left": None, "right": None,
                "var": None, "cut": None, "n": len(idx), "sy": float(self.y[idx].sum()),
                "syy": float(self.y2[idx].sum())}
    def root_tree(self):
        return {0: self._make_node(np.arange(self.n), 0, None)}
    def _avail(self, node):
        if "avail" not in node:
            idx, vars_, cuts = node["idx"], [], []
            if len(idx) >= 2 * self.min_leaf:
                sub, n = self.codes[idx], len(idx)
                for j in range(self.p):
                    left = np.cumsum(np.bincount(sub[:, j], minlength=self.K[j]))[:-1]
                    ok = np.flatnonzero((left >= self.min_leaf) & (n - left >= self.min_leaf))
                    if ok.size:
                        vars_.append(j)
                        cuts.append(ok)
            node["avail"] = (vars_, cuts)
        return node["avail"]
    @staticmethod
    def leaves(tree):
        return [k for k, v in tree.items() if v["left"] is None]
    @staticmethod
    def internal(tree):
        return [k for k, v in tree.items() if v["left"] is not None]
    @staticmethod
    def nog(tree):
        return [k for k, v in tree.items() if v["left"] is not None
                and tree[v["left"]]["left"] is None and tree[v["right"]]["left"] is None]
    @staticmethod
    def pairs(tree):
        out = []
        for k, v in tree.items():
            if v["left"] is not None:
                for c in (v["left"], v["right"]):
                    if tree[c]["left"] is not None:
                        out.append((k, c))
        return out
    def log_lik(self, tree):
        if self.prior_only:
            return 0.0
        a, total, logdet = self.a, 0.0, 0.0
        for k in self.leaves(tree):
            v = tree[k]
            n, sy, syy = v["n"], v["sy"], v["syy"]
            ybar = sy / n
            total += syy - sy * ybar + n * a / (n + a) * (ybar - self.mu_bar) ** 2
            logdet += 0.5 * np.log(a / (a + n))
        return logdet - 0.5 * (self.n + self.nu) * np.log(total + self.nu * self.lam)
    def _p_split(self, depth):
        return self.alpha * (1.0 + depth) ** (-self.beta)
    def log_rule_prob(self, node, var, cut):
        vars_, cuts = self._avail(node)
        return -np.log(len(vars_)) - np.log(len(cuts[vars_.index(var)]))
    def log_prior(self, tree):
        lp = 0.0
        for v in tree.values():
            vars_, _ = self._avail(v)
            if v["left"] is not None:
                lp += np.log(self._p_split(v["depth"])) + self.log_rule_prob(v, v["var"], v["cut"])
            elif vars_:
                lp += np.log(1.0 - self._p_split(v["depth"]))
        return lp
    def log_post(self, tree):
        return self.log_lik(tree) + self.log_prior(tree)
    def _reassign(self, new, nid, idx):
        old = new[nid]
        node = self._make_node(idx, old["depth"], old["parent"])
        node.update(left=old["left"], right=old["right"], var=old["var"], cut=old["cut"])
        new[nid] = node
        if len(idx) < self.min_leaf:
            return False
        if node["left"] is not None:
            go_left = self.codes[idx, node["var"]] <= node["cut"]
            if not self._reassign(new, node["left"], idx[go_left]):
                return False
            if not self._reassign(new, node["right"], idx[~go_left]):
                return False
        return True
    def _grow(self, tree, rng):
        L = self.leaves(tree)
        nid = L[rng.integers(len(L))]
        node = tree[nid]
        vars_, cuts = self._avail(node)
        if not vars_:
            return None
        k = rng.integers(len(vars_))
        j, c = vars_[k], int(cuts[k][rng.integers(len(cuts[k]))])
        new = dict(tree)
        parent = dict(node, var=j, cut=c)
        go_left = self.codes[node["idx"], j] <= c
        lid = max(new) + 1
        rid = lid + 1
        parent["left"], parent["right"] = lid, rid
        new[nid] = parent
        new[lid] = self._make_node(node["idx"][go_left], node["depth"] + 1, nid)
        new[rid] = self._make_node(node["idx"][~go_left], node["depth"] + 1, nid)
        log_rule = -np.log(len(vars_)) - np.log(len(cuts[k]))
        lq_fwd = np.log(MOVE_PROBS[0]) - np.log(len(L)) + log_rule
        lq_bwd = np.log(MOVE_PROBS[1]) - np.log(len(self.nog(new)))
        return new, lq_fwd, lq_bwd
    def _prune(self, tree, rng):
        N = self.nog(tree)
        if not N:
            return None
        nid = N[rng.integers(len(N))]
        node = tree[nid]
        new = dict(tree)
        del new[node["left"]], new[node["right"]]
        leaf = dict(node, left=None, right=None, var=None, cut=None)
        new[nid] = leaf
        lq_fwd = np.log(MOVE_PROBS[1]) - np.log(len(N))
        lq_bwd = (np.log(MOVE_PROBS[0]) - np.log(len(self.leaves(new)))
                  + self.log_rule_prob(leaf, node["var"], node["cut"]))
        return new, lq_fwd, lq_bwd
    def _change(self, tree, rng):
        I = self.internal(tree)
        if not I:
            return None
        nid = I[rng.integers(len(I))]
        node = tree[nid]
        vars_, cuts = self._avail(node)
        k = rng.integers(len(vars_))
        j, c = vars_[k], int(cuts[k][rng.integers(len(cuts[k]))])
        if (j, c) == (node["var"], node["cut"]):
            return tree, 0.0, 0.0
        new = dict(tree)
        new[nid] = dict(node, var=j, cut=c)
        if not self._reassign(new, nid, node["idx"]):
            return None
        new[nid]["avail"] = node["avail"]
        lq_fwd = -np.log(len(I)) - np.log(len(vars_)) - np.log(len(cuts[k]))
        lq_bwd = -np.log(len(I)) + self.log_rule_prob(node, node["var"], node["cut"])
        return new, lq_fwd, lq_bwd
    def _swap(self, tree, rng):
        P = self.pairs(tree)
        if not P:
            return None
        pid, cid = P[rng.integers(len(P))]
        par, child = tree[pid], tree[cid]
        sib = par["right"] if par["left"] == cid else par["left"]
        new = dict(tree)
        new[pid] = dict(par, var=child["var"], cut=child["cut"])
        new[cid] = dict(child, var=par["var"], cut=par["cut"])
        s_ = tree[sib]
        if s_["left"] is not None and (s_["var"], s_["cut"]) == (child["var"], child["cut"]):
            new[sib] = dict(s_, var=par["var"], cut=par["cut"])
        if not self._reassign(new, pid, par["idx"]):
            return None
        new[pid]["avail"] = par["avail"] if "avail" in par else self._avail(par)
        return new, 0.0, 0.0
    def run(self, n_iter, seed=0, burn=0, thin=1, callback=None):
        rng = np.random.default_rng(seed)
        tree = self.root_tree()
        lp = self.log_post(tree)
        trace = {"n_leaves": np.zeros(n_iter, int), "log_post": np.zeros(n_iter)}
        proposed, accepted = np.zeros(4, int), np.zeros(4, int)
        best = (lp, tree)
        kept = 0
        for it in range(n_iter):
            m = rng.choice(4, p=MOVE_PROBS)
            prop = (self._grow, self._prune, self._change, self._swap)[m](tree, rng)
            proposed[m] += 1
            if prop is not None:
                new, lq_fwd, lq_bwd = prop
                lp_new = self.log_post(new)
                if np.log(rng.random()) < lp_new - lp + lq_bwd - lq_fwd:
                    tree, lp = new, lp_new
                    accepted[m] += 1
                    if lp > best[0]:
                        best = (lp, tree)
            trace["n_leaves"][it] = len(self.leaves(tree))
            trace["log_post"][it] = lp
            if it >= burn and (it - burn) % thin == 0:
                if callback is not None:
                    callback(tree, kept)
                kept += 1
        trace["accept_rate"] = accepted / np.maximum(proposed, 1)
        trace["best_tree"], trace["best_log_post"] = best[1], best[0]
        return trace
    def leaf_means(self, tree):
        return {k: (v["sy"] + self.a * self.mu_bar) / (v["n"] + self.a)
                for k, v in tree.items() if v["left"] is None}
    def predict(self, tree, Xnew):
        Xnew = np.asarray(Xnew, dtype=float)
        out = np.empty(len(Xnew))
        means = self.leaf_means(tree)
        stack = [(0, np.arange(len(Xnew)))]
        while stack:
            nid, rows_ = stack.pop()
            v = tree[nid]
            if v["left"] is None:
                out[rows_] = means[nid]
            else:
                go_left = Xnew[rows_, v["var"]] <= self.uniq[v["var"]][v["cut"]]
                stack.append((v["left"], rows_[go_left]))
                stack.append((v["right"], rows_[~go_left]))
        return out
    def vars_used(self, tree):
        return {v["var"] for v in tree.values() if v["left"] is not None}
def simulate_prior_tree(model, rng):
    tree = model.root_tree()
    stack = [0]
    while stack:
        nid = stack.pop()
        node = tree[nid]
        vars_, cuts = model._avail(node)
        if vars_ and rng.random() < model._p_split(node["depth"]):
            k = rng.integers(len(vars_))
            j, c = vars_[k], int(cuts[k][rng.integers(len(cuts[k]))])
            go_left = model.codes[node["idx"], j] <= c
            lid = max(tree) + 1
            rid = lid + 1
            tree[nid] = dict(node, var=j, cut=c, left=lid, right=rid)
            tree[lid] = model._make_node(node["idx"][go_left], node["depth"] + 1, nid)
            tree[rid] = model._make_node(node["idx"][~go_left], node["depth"] + 1, nid)
            stack += [lid, rid]
    return tree

print("5:1")