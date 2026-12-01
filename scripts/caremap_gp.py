"""CaReMap: catalyst-recipe decomposition as one structured Gaussian process.

lg(score) of a grown run with catalyst c, recipe x (six standardised levers) and experiment day d:

    y = m + a_c + f(x) + sum_r E[c, r] * h_r(x) + b_d + eps_c

    a_c   catalyst level                       k = s_a^2 * 1[c = c']
    f     process response shared by catalysts k = s_f^2 * SE_ARD(x, x'; l_f)
    h_r   R latent response modes; E[c, :] is the catalyst's coordinate ("trait") on them
                                               k = (E E^T)[c, c'] * SE_ARD(x, x'; l_g)
    b_d   experiment-day offset                k = s_d^2 * 1[d = d']   (optional; OFF in the final model)
    eps_c replicate noise, one variance per catalyst

Nearest existing methods: the latent-variable GP for qualitative factors (Zhang, Tao, Chen & Apley),
which places each categorical level in a low-dimensional latent space inside ONE product kernel, and
the intrinsic/linear coregionalisation multi-task GP.  Differences here: the additive split into
level + shared + low-rank interaction (so each share of variance is read off directly), a noise
variance per catalyst informed by replicates, a day term, and placement of an unseen catalyst from a
few of its own runs with all other hyperparameters frozen.

Switches (for ablation): interaction, hetero_noise, day, ard.
"""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def _se(X1, X2, ls):
    d = (X1[:, None, :] - X2[None, :, :]) / ls
    return torch.exp(-0.5 * (d ** 2).sum(-1))


class CaReMapGP:
    def __init__(self, n_cat, rank=2, interaction=True, hetero_noise=True, day=True, ard=True,
                 int_kernel="linear", steps=350, lr=0.05, seed=0, n_restarts=1, verbose=False,
                 prior_scale=1.0, init_jitter=0.0):
        # prior_scale multiplies the SD of every hyperparameter prior (1 = the model used in the paper);
        # init_jitter is the SD of Gaussian noise added to the log-scale starting values (0 = fixed start).
        # int_kernel: "linear" -> catalyst-specific SLOPES on the levers (bilinear, low-rank);
        #             "se"     -> catalyst-specific smooth functions (more flexible; over-fitted here)
        self.n_cat, self.rank = n_cat, rank
        self.interaction, self.hetero_noise, self.day, self.ard = interaction, hetero_noise, day, ard
        self.int_kernel, self.n_restarts = int_kernel, n_restarts
        self.steps, self.lr, self.seed, self.verbose = steps, lr, seed, verbose
        self.prior_scale, self.init_jitter = prior_scale, init_jitter

    # ------------------------------------------------------------------ parameters
    def _init(self, p, y, seed=None):
        g = torch.Generator().manual_seed(self.seed if seed is None else seed)
        sd = float(np.std(y))
        P = {
            "m": torch.tensor(float(np.mean(y))),
            "log_sa": torch.tensor(np.log(0.7 * sd)),
            "log_sf": torch.tensor(np.log(0.4 * sd)),
            "log_lf": torch.full((p if self.ard else 1,), np.log(2.0)),
            "log_lg": torch.full((p if self.ard else 1,), np.log(2.0)),
            "E": 0.25 * torch.randn(self.n_cat, self.rank, generator=g),
            "log_sd": torch.tensor(np.log(0.3 * sd)),
            "log_noise": torch.full((self.n_cat if self.hetero_noise else 1,), np.log(0.6 * sd)),
        }
        if self.init_jitter > 0:
            for k in ("log_sa", "log_sf", "log_lf", "log_lg", "log_noise"):
                P[k] = P[k] + self.init_jitter * torch.randn(P[k].shape, generator=g)
        for v in P.values():
            v.requires_grad_(True)
        return P

    def _noise(self, P, c):
        ln = P["log_noise"]
        return torch.exp(2 * (ln[c] if self.hetero_noise else ln.expand(len(c))))

    def _K(self, P, X1, c1, d1, X2, c2, d2, E1=None, E2=None, parts=False):
        same_c = (c1[:, None] == c2[None, :]).double()
        k_level = torch.exp(2 * P["log_sa"]) * same_c
        k_shared = torch.exp(2 * P["log_sf"]) * _se(X1, X2, torch.exp(P["log_lf"]))
        out = {"level": k_level, "shared": k_shared}
        if self.interaction:
            e1 = P["E"][c1] if E1 is None else E1
            e2 = P["E"][c2] if E2 is None else E2
            if self.int_kernel == "linear":
                w2 = torch.exp(-2 * P["log_lg"])                    # per-lever slope variance = 1 / l_g^2
                kx = (X1 * w2) @ X2.T
            else:
                kx = _se(X1, X2, torch.exp(P["log_lg"]))
            out["interaction"] = (e1 @ e2.T) * kx
        if self.day:
            out["day"] = torch.exp(2 * P["log_sd"]) * (d1[:, None] == d2[None, :]).double()
        return out if parts else sum(out.values())

    def _nll(self, P, X, c, d, y):
        K = self._K(P, X, c, d, X, c, d) + torch.diag(self._noise(P, c)) + 1e-6 * torch.eye(len(y))
        L = torch.linalg.cholesky(K)
        r = (y - P["m"])[:, None]
        a = torch.cholesky_solve(r, L)
        nll = 0.5 * (r * a).sum() + torch.log(torch.diagonal(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)
        # weak log-normal priors keep length scales and noise in a sensible range; ridge on the traits
        # log l_f ~ N(log 2.5, 0.5^2): the shared response is smooth on the scale of the explored range
        ps = self.prior_scale
        pri = 0.5 * ((P["log_lf"] - np.log(2.5)) ** 2).sum() / (0.5 * ps) ** 2
        pri = pri + 0.5 * ((P["log_lg"] - np.log(2.0)) ** 2).sum() / (0.7 * ps) ** 2
        pri = pri + 0.5 * (P["E"] ** 2).sum() / (0.5 * ps) ** 2 * (1.0 if self.interaction else 0.0)
        # catalysts without replicates cannot identify their own noise: shrink log-noise to the pooled value
        pri = pri + 0.5 * ((P["log_noise"] - P["log_noise"].mean()) ** 2).sum() / (0.3 * ps) ** 2
        return nll + pri

    # ------------------------------------------------------------------ fit / predict
    def fit(self, X, c, d, y):
        self.X = torch.as_tensor(np.asarray(X, float)); self.c = torch.as_tensor(np.asarray(c)).long()
        self.d = torch.as_tensor(np.asarray(d)).long(); self.y = torch.as_tensor(np.asarray(y, float))
        best = None
        for r in range(self.n_restarts):
            P = self._init(self.X.shape[1], np.asarray(y, float), seed=self.seed + 101 * r)
            # short Adam warm-up, then L-BFGS to convergence (the objective is smooth; ~40 parameters)
            opt = torch.optim.Adam(list(P.values()), lr=self.lr)
            for it in range(min(self.steps, 25)):
                opt.zero_grad(); loss = self._nll(P, self.X, self.c, self.d, self.y); loss.backward(); opt.step()
            lb = torch.optim.LBFGS(list(P.values()), lr=1.0, max_iter=max(self.steps - 25, 1) // 4, history_size=20,
                                   tolerance_grad=1e-5, tolerance_change=1e-8, line_search_fn="strong_wolfe")
            def closure():
                lb.zero_grad(); l = self._nll(P, self.X, self.c, self.d, self.y); l.backward(); return l
            try:
                lb.step(closure)
                obj = float(self._nll(P, self.X, self.c, self.d, self.y))
            except Exception:
                obj = np.inf
            if self.verbose:
                print("restart", r, "objective", obj)
            if best is None or obj < best[0]:
                best = (obj, {k: v.detach().clone() for k, v in P.items()})
        self.final_loss_, self.P = best
        self._cache()
        return self

    def _cache(self, E_extra=None):
        P = self.P
        K = self._K(P, self.X, self.c, self.d, self.X, self.c, self.d, E1=self._E(self.c, E_extra), E2=self._E(self.c, E_extra))
        K = K + torch.diag(self._noise_c(self.c)) + 1e-6 * torch.eye(len(self.y))
        self.L = torch.linalg.cholesky(K)
        self.alpha = torch.cholesky_solve((self.y - P["m"])[:, None], self.L)

    def _E(self, c, E_extra=None):
        """Trait rows; index n_cat refers to an unseen catalyst whose row is E_extra (zeros if None)."""
        E = self.P["E"]
        if E_extra is None:
            E_extra = getattr(self, "e_new", None)       # a model conditioned on an unseen catalyst keeps its row
        extra = torch.zeros(1, self.rank) if E_extra is None else E_extra.reshape(1, -1)
        return torch.cat([E, extra], 0)[c]

    def _noise_c(self, c, new_noise=None):
        ln = self.P["log_noise"]
        if not self.hetero_noise:
            return torch.exp(2 * ln.expand(len(c)))
        pooled = ln.mean() if new_noise is None else new_noise
        return torch.exp(2 * torch.cat([ln, pooled.reshape(1)])[c])

    def predict(self, Xs, cs, ds, latent=False, parts=False, E_extra=None, full_cov=False):
        """Predictive mean and variance.  latent=True drops day and replicate noise (the catalyst-recipe
        surface itself); otherwise an unseen day contributes its prior variance and noise is added."""
        P = self.P
        Xs = torch.as_tensor(np.asarray(Xs, float)); cs = torch.as_tensor(np.asarray(cs)).long(); ds = torch.as_tensor(np.asarray(ds)).long()
        Ks = self._K(P, Xs, cs, ds, self.X, self.c, self.d, E1=self._E(cs, E_extra), E2=self._E(self.c, E_extra), parts=True)
        Kss = self._K(P, Xs, cs, ds, Xs, cs, ds, E1=self._E(cs, E_extra), E2=self._E(cs, E_extra), parts=True)
        keys = [k for k in Ks if not (latent and k == "day")]
        Kst = sum(Ks[k] for k in keys); Ktt = sum(Kss[k] for k in keys)
        mu = P["m"] + (Kst @ self.alpha)[:, 0]
        v = torch.cholesky_solve(Kst.T, self.L)
        cov = Ktt - Kst @ v
        if not latent:
            cov = cov + torch.diag(self._noise_c(cs))
        out = [mu.numpy(), (cov.numpy() if full_cov else np.clip(torch.diagonal(cov).numpy(), 1e-9, None))]
        if parts:
            out.append({k: (Ks[k] @ self.alpha)[:, 0].numpy() for k in Ks})
        return tuple(out)

    # ------------------------------------------------------------------ unseen catalyst
    def condition_new_catalyst(self, Xk, dk, yk, fit_trait=True, steps=150):
        """Add k runs of an unseen catalyst (index n_cat).  Its level is inferred by the kernel itself;
        its trait row is the MAP estimate under a Gaussian prior with the spread of the fitted rows."""
        P = self.P; n0 = len(self.y)
        Xk = torch.as_tensor(np.asarray(Xk, float)); dk = torch.as_tensor(np.asarray(dk)).long(); yk = torch.as_tensor(np.asarray(yk, float))
        ck = torch.full((len(yk),), self.n_cat).long()
        X = torch.cat([self.X, Xk]); c = torch.cat([self.c, ck]); d = torch.cat([self.d, dk]); y = torch.cat([self.y, yk])
        e = torch.zeros(self.rank, requires_grad=True)
        prior_sd = float(P["E"].std()) + 1e-3
        if fit_trait and self.interaction and len(yk) >= 2:
            opt = torch.optim.Adam([e], lr=0.05)
            for _ in range(steps):
                opt.zero_grad()
                K = self._K(P, X, c, d, X, c, d, E1=self._E(c, e), E2=self._E(c, e)) + torch.diag(self._noise_c(c)) + 1e-6 * torch.eye(len(y))
                L = torch.linalg.cholesky(K); r = (y - P["m"])[:, None]
                loss = 0.5 * (r * torch.cholesky_solve(r, L)).sum() + torch.log(torch.diagonal(L)).sum() + 0.5 * (e ** 2).sum() / prior_sd ** 2
                loss.backward(); opt.step()
        e = e.detach()
        new = CaReMapGP(self.n_cat, self.rank, self.interaction, self.hetero_noise, self.day, self.ard, self.int_kernel)
        new.P = P; new.X, new.c, new.d, new.y = X, c, d, y
        new.e_new = e; new._cache()
        return new

    def loo_scale(self):
        """Closed-form leave-one-out residuals of the fitted GP (Rasmussen & Williams, eq. 5.12).
        Returns kappa = sqrt(mean(z_loo^2)); multiplying predictive sd by kappa makes the
        leave-one-out z-scores of the TRAINING runs have unit variance (one scalar, no test data)."""
        Kinv = torch.cholesky_inverse(self.L); dg = torch.diagonal(Kinv)
        z = (self.alpha[:, 0] / dg) * torch.sqrt(dg)
        return float(torch.sqrt((z ** 2).mean()))

    # ------------------------------------------------------------------ summaries
    def variance_shares(self):
        """Variance of each posterior-mean component over the training runs, plus mean noise variance."""
        _, _, parts = self.predict(self.X.numpy(), self.c.numpy(), self.d.numpy(), parts=True)
        v = {k: float(np.var(a)) for k, a in parts.items()}
        v["noise"] = float(self._noise_c(self.c).mean())
        tot = sum(v.values())
        return {k: x / tot for k, x in v.items()}, v

    def trait_similarity(self):
        E = self.P["E"].numpy()
        return E @ E.T
