"""Which form of 'carbon supply' is catalyst-specific?  Raw-flow parametrisation of the recipe:
temperature, ln EtOH flow, ln H2 flow, ln Ar flow, ln reduction time, ln growth time.

(a) within-catalyst Spearman correlation of the composite outcome with EtOH flow, EtOH partial pressure,
    total flow and carbon dose (flow x growth time)
(b) Fe / TiPt / FePt composite outcome in EtOH-flow strata (model-free)
(c) permutation test of a catalyst-specific slope for each raw lever (same construction as 11_separability.py)
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import load, RESULTS, CATALYSTS
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score

SEED = 0; LOD = 0.28
df = load(); df["yc"] = np.where(df.score > 0, np.log10(df.score.clip(lower=LOD)), np.log10(LOD))
df["total"] = df["H2"] + df["real_EtOH"] + df["Ar"]
pd.set_option("display.width", 220)

if __name__ == "__main__":
    # ---- (a)
    rows = []
    for nm in CATALYSTS:
        d = df[df.Catalyst == nm]; r = dict(catalyst=nm, n=len(d))
        for lab, col in (("EtOH flow", "real_EtOH"), ("p(EtOH)", "pEtOH"), ("total flow", "total"), ("carbon dose", "int_C"), ("temperature", "temperature")):
            rho, p = spearmanr(d[col], d.yc); r[f"rho {lab}"] = rho; r[f"p {lab}"] = p
        rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(RESULTS / "carbon_feed_within_catalyst_spearman.csv", index=False)
    print(A[["catalyst", "n", "rho EtOH flow", "p EtOH flow", "rho p(EtOH)", "rho total flow", "rho carbon dose", "rho temperature"]].round(3).to_string())
    # ---- (b)
    sub = df[df.Catalyst.isin(["Fe", "TiPt", "FePt"])].copy()
    sub["flow_bin"] = pd.cut(sub.real_EtOH, [0, 5, 10, 20, 200], labels=["<5", "5-10", "10-20", ">20 sccm"])
    B = sub.groupby(["flow_bin", "Catalyst"]).agg(n=("ID", "size"), yc=("yc", "mean"), se=("yc", lambda s: s.std() / np.sqrt(len(s))),
                                                  grow=("grow", "mean"), days=("day_idx", "nunique")).round(2)
    B.to_csv(RESULTS / "carbon_feed_strata.csv"); print(B.unstack(1).to_string())
    # ---- (c) grown runs, raw-flow levers
    pos = df[df.score > 0].reset_index(drop=True)
    LEV = ["Temperature", "ln EtOH flow", "ln H2 flow", "ln Ar flow", "ln reduction time", "ln growth time"]
    F = np.column_stack([pos.temperature, np.log(pos.real_EtOH), np.log(pos.H2), np.log(pos.Ar), np.log(pos["red time"]), np.log(pos["growth time"])])
    c = pd.Categorical(pos.Catalyst, categories=CATALYSTS).codes; y = pos.lg.values; K = len(CATALYSTS); OH = np.eye(K)[c]
    AL = np.logspace(-2, 3, 16)
    def cv(splits, slope=(), perm=None):
        out = []
        for tr, te in splits:
            Z = StandardScaler().fit(F[tr]).transform(F); sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(Z[tr])
            cols = [OH, sp.transform(Z)] + [np.eye(K)[c if perm is None else perm] * Z[:, [j]] for j in slope]
            X = np.column_stack(cols); out.append(r2_score(y[te], RidgeCV(alphas=AL).fit(X[tr], y[tr]).predict(X[te])))
        return np.array(out)
    splits = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(np.arange(len(y)))); base = cv(splits)
    rng = np.random.RandomState(SEED); rows = []
    print("separable model, raw-flow levers: R2 %.3f" % base.mean(), flush=True)
    for j, lev in enumerate(LEV):
        gain = (cv(splits, [j]) - base).mean()
        null = np.array([(cv(splits, [j], perm=rng.permutation(c)) - base).mean() for _ in range(200)])
        rows.append(dict(lever=lev, gain_r2=gain, null_mean=null.mean(), null_q95=np.quantile(null, .95), gain_over_null=gain - null.mean(),
                         p_perm=float((np.sum(null >= gain) + 1) / (len(null) + 1))))
        print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "carbon_feed_lever_exceptions.csv", index=False)
