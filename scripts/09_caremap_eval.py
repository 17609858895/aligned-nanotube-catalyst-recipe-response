"""CaReMap (structured GP) vs strong baselines on identical folds, with structural ablations.

Grown runs, lg(score).  Splits: 5-fold x 2 repeats (random) and 5-fold grouped by experiment day.
Metrics: R2, RMSE, Gaussian NLL, CRPS, coverage and width of the central 90% interval.
Baselines get an honest predictive sd from inner-CV residuals of the training fold
(global, or per catalyst shrunk to the global value).
Ablations remove one structural element at a time with everything else unchanged.
"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from scipy.stats import norm
from common import load, RESULTS, CATALYSTS
from caremap_gp import CaReMapGP
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, GroupKFold, KFold
from sklearn.metrics import r2_score

SEED = 0
df = load(); pos = df[df.score > 0].reset_index(drop=True)
tot = pos["H2"] + pos["real_EtOH"] + pos["Ar"]
F = np.column_stack([pos.temperature, np.log(tot), np.log(pos.pEtOH), np.log(pos.pH2),
                     np.log(pos["red time"]), np.log(pos["growth time"])])
c = pd.Categorical(pos.Catalyst, categories=CATALYSTS).codes
d = pos.day_idx.values; y = pos.lg.values
OH = np.eye(len(CATALYSTS))[c]


def crps_gauss(y, m, s):
    z = (y - m) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def score(name, split, fold, yt, m, s):
    return dict(model=name, split=split, fold=fold, r2=r2_score(yt, m), rmse=np.sqrt(np.mean((yt - m) ** 2)),
                nll=np.mean(-norm.logpdf(yt, m, s)), crps=np.mean(crps_gauss(yt, m, s)),
                cov90=np.mean(np.abs(yt - m) <= 1.645 * s), width90=np.mean(2 * 1.645 * s))


# Final CaReMap has no day term: adding one lowered held-out accuracy (it is kept below as "+ day term").
BASE = dict(day=False)
GP_VARIANTS = {
    "CaReMap": dict(),
    "- interaction": dict(interaction=False),
    "- catalyst-specific noise": dict(hetero_noise=False),
    "rank 1": dict(rank=1),
    "rank 3": dict(rank=3),
    "smooth (SE) interaction": dict(int_kernel="se"),
    "+ day term": dict(day=True),
}

if __name__ == "__main__":
    idx = np.arange(len(y)); rows = []; t0 = time.time()
    splits = [("random", k, tr, te) for k, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(idx))]
    splits += [("day-grouped", k, tr, te) for k, (tr, te) in enumerate(GroupKFold(5).split(idx, groups=d))]
    for split, k, tr, te in splits:
        mu, sd = F[tr].mean(0), F[tr].std(0); Z = (F - mu) / sd
        # ---- baselines
        Xb = np.column_stack([Z, OH])
        for nm, mk in (("GBR", lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, min_samples_leaf=4, random_state=SEED)),
                       ("Ridge", lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)))):
            res = np.zeros(len(tr))
            for a, b in KFold(5, shuffle=True, random_state=SEED).split(tr):
                res[b] = y[tr][b] - mk().fit(Xb[tr][a], y[tr][a]).predict(Xb[tr][b])
            m = mk().fit(Xb[tr], y[tr]).predict(Xb[te])
            s_g = np.sqrt(np.mean(res ** 2))
            v = pd.Series(res ** 2).groupby(c[tr]).agg(["mean", "size"]); vc = (v["mean"] * v["size"] + s_g ** 2 * 10) / (v["size"] + 10)
            s_c = np.sqrt(pd.Series(c[te]).map(vc).fillna(s_g ** 2).values)
            rows.append(score(f"{nm} + global sd", split, k, y[te], m, np.full(len(te), s_g)))
            rows.append(score(f"{nm} + catalyst sd", split, k, y[te], m, s_c))
        # ---- CaReMap and ablations (ablations only on the random folds of the first repeat + day folds)
        for nm, kw in GP_VARIANTS.items():
            g = CaReMapGP(len(CATALYSTS), seed=SEED, n_restarts=1, **{**BASE, **kw}).fit(Z[tr], c[tr], d[tr], y[tr])
            m, v = g.predict(Z[te], c[te], d[te])
            rows.append(score(nm, split, k, y[te], m, np.sqrt(v)))
            rows[-1]["kappa_loo"] = g.loo_scale()
        pd.DataFrame(rows).to_csv(RESULTS / "caremap_eval_folds.csv", index=False)
        print(split, k, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    S = R.groupby(["split", "model"]).agg(r2=("r2", "mean"), r2_sd=("r2", "std"), rmse=("rmse", "mean"), nll=("nll", "mean"),
                                          crps=("crps", "mean"), cov90=("cov90", "mean"), width90=("width90", "mean"), folds=("fold", "size"))
    S.to_csv(RESULTS / "caremap_eval_summary.csv")
    pd.set_option("display.width", 250); print(S.round(3).to_string())
