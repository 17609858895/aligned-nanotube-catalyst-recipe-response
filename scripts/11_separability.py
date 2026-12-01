"""Is array density separable into a catalyst prefactor and a recipe response shared by all catalysts?

    separable model      lg(score) = a_c + sum_j s_j(x_j)            (catalyst intercept + additive lever splines)
    lever-j exception    + b_cj * x_j                                 (catalyst-specific slope on ONE lever)

Sections (run all, or name some:  python 11_separability.py models collapse ea levers)
  models   held-out R2 of the separable model vs learners free to use any interaction (GBR, per-catalyst fits)
  collapse cross-fitted prefactor and shared response; per-catalyst calibration slope (1 = perfect collapse)
  ea       apparent activation energy from an Arrhenius term in the separable model
  levers   for each lever, gain in held-out R2 from a catalyst-specific slope, against a null in which the
           catalyst labels of the slope columns are permuted (main effects untouched)
Grown runs; identical repeated folds for every model; all preprocessing fitted on training folds.
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from common import load, RESULTS, CATALYSTS
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold, KFold
from sklearn.metrics import r2_score

SEED = 0
LEV = ["Temperature", "ln total flow", "ln p(EtOH)", "ln p(H2)", "ln reduction time", "ln growth time"]
df = load(); pos = df[df.score > 0].reset_index(drop=True)
tot = pos["H2"] + pos["real_EtOH"] + pos["Ar"]
F = np.column_stack([pos.temperature, np.log(tot), np.log(pos.pEtOH), np.log(pos.pH2), np.log(pos["red time"]), np.log(pos["growth time"])])
c = pd.Categorical(pos.Catalyst, categories=CATALYSTS).codes; y = pos.lg.values; n = len(y)
K = len(CATALYSTS); OH = np.eye(K)[c]
ALPHAS = np.logspace(-2, 3, 16)
SPLITS = list(RepeatedKFold(n_splits=5, n_repeats=4, random_state=SEED).split(np.arange(n)))
pd.set_option("display.width", 220)


def design(tr, te, slope_levers=(), perm=None):
    """Design matrices from training-fold statistics only.  perm: permuted catalyst codes for the slope columns."""
    sc = StandardScaler().fit(F[tr]); Z = sc.transform(F)
    sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(Z[tr])
    cols = [OH, sp.transform(Z)]
    cc = c if perm is None else perm
    for j in slope_levers:
        cols.append(np.eye(K)[cc] * Z[:, [j]])
    X = np.column_stack(cols)
    return X[tr], X[te]


def cv_r2(splits, slope_levers=(), perm=None):
    out = []
    for tr, te in splits:
        A, B = design(tr, te, slope_levers, perm)
        out.append(r2_score(y[te], RidgeCV(alphas=ALPHAS).fit(A, y[tr]).predict(B)))
    return np.array(out)


def part_models():
    base = cv_r2(SPLITS); gbr, percat, catonly = [], [], []
    for tr, te in SPLITS:
        sc = StandardScaler().fit(F[tr]); Z = sc.transform(F); Xg = np.column_stack([Z, OH])
        gbr.append(r2_score(y[te], GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                                                             min_samples_leaf=4, random_state=SEED).fit(Xg[tr], y[tr]).predict(Xg[te])))
        p = np.zeros(len(te))                              # one separate ridge-spline model per catalyst
        for k in range(K):
            a, b = tr[c[tr] == k], np.where(c[te] == k)[0]
            if len(b):
                sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(Z[a])
                p[b] = RidgeCV(alphas=ALPHAS).fit(sp.transform(Z[a]), y[a]).predict(sp.transform(Z[te][b]))
        percat.append(r2_score(y[te], p))
        mu = pd.Series(y[tr]).groupby(c[tr]).mean(); catonly.append(r2_score(y[te], pd.Series(c[te]).map(mu).values))
    gbr, percat, catonly = map(np.array, (gbr, percat, catonly)); allslopes = cv_r2(SPLITS, slope_levers=range(6))
    se = lambda d_: d_.std(ddof=1) / np.sqrt(len(d_))
    T1 = pd.DataFrame(dict(
        model=["catalyst prefactor only", "separable: prefactor + shared response", "separable + catalyst-specific slopes on all levers",
               "gradient boosting (free interactions)", "one model per catalyst (no sharing)"],
        r2=[catonly.mean(), base.mean(), allslopes.mean(), gbr.mean(), percat.mean()],
        r2_sd=[catonly.std(), base.std(), allslopes.std(), gbr.std(), percat.std()],
        diff_vs_separable=[(catonly - base).mean(), 0, (allslopes - base).mean(), (gbr - base).mean(), (percat - base).mean()],
        diff_se=[se(catonly - base), 0, se(allslopes - base), se(gbr - base), se(percat - base)]))
    T1.to_csv(RESULTS / "separability_models.csv", index=False); print(T1.round(3).to_string(), flush=True)


def part_collapse():
    rng = np.random.RandomState(SEED); a_hat = np.zeros(n); f_hat = np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)):
        A, B = design(tr, te); m = RidgeCV(alphas=ALPHAS).fit(A, y[tr])
        # the spline block is not centred, so the constant split between prefactor and shared response is
        # arbitrary and differs between folds; centre the shared response on its training-fold mean
        off = float((A[:, K:] @ m.coef_[K:]).mean())
        a_hat[te] = B[:, :K] @ m.coef_[:K] + m.intercept_ + off; f_hat[te] = B[:, K:] @ m.coef_[K:] - off
    C = pd.DataFrame(dict(ID=pos.ID, catalyst=pos.Catalyst, lg=y, prefactor=a_hat, shared=f_hat, collapsed=y - a_hat))
    C.to_csv(RESULTS / "separability_collapse.csv", index=False)
    rows = []
    for nm, g in C.groupby("catalyst"):
        xs, ys = g.shared.values, g.collapsed.values
        fit = lambda xx, yy: ((xx - xx.mean()) * (yy - yy.mean())).sum() / max(((xx - xx.mean()) ** 2).sum(), 1e-9)
        bs = [fit(xs[ii], ys[ii]) for ii in (rng.randint(0, len(g), len(g)) for _ in range(1000))]
        rows.append(dict(catalyst=nm, n=len(g), prefactor=float(g.prefactor.mean()), slope=float(fit(xs, ys)), lo=np.quantile(bs, .025),
                         hi=np.quantile(bs, .975), sd_shared=float(xs.std()), r_within=float(np.corrcoef(xs, ys)[0, 1])))
    S = pd.DataFrame(rows); S.to_csv(RESULTS / "separability_collapse_slopes.csv", index=False); print(S.round(2).to_string())
    print("variance of catalyst means before / after removing the prefactor: %.3f -> %.3f (total var %.3f)" % (
        C.groupby("catalyst").lg.mean().var(), C.groupby("catalyst").collapsed.mean().var(), y.var()))
    print("sd of shared response %.3f dex; pooled r(shared, collapsed) = %.3f; R2 of prefactor + shared = %.3f" % (
        C.shared.std(), np.corrcoef(C.shared, C.collapsed)[0, 1], r2_score(y, a_hat + f_hat)), flush=True)


def part_ea():
    rng = np.random.RandomState(SEED)
    kB = 8.617e-5; invT = 1.0 / (kB * (pos.temperature.values + 273.15))        # 1/(k_B T) in 1/eV
    def ea(idx):
        sc = StandardScaler().fit(F[idx][:, 1:]); Zr = sc.transform(F[:, 1:])
        sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(Zr[idx])
        X = np.column_stack([OH, sp.transform(Zr), (invT - invT.mean())])
        w = np.r_[np.full(X.shape[1] - 1, 1.0), 0.0]                              # no penalty on the Arrhenius slope
        A = X[idx]; beta = np.linalg.solve(A.T @ A + np.diag(w), A.T @ y[idx])
        return -beta[-1] * np.log(10)                                             # lg -> ln ; E_a in eV
    days = pos.day_idx.values
    fam = {"all": CATALYSTS, "Fe": ["Fe"], "TiPt": ["TiPt"], "Pt bimetals": ["TiPt", "FePt", "NiPt"],
           "Ru/Cu bimetals": ["CoRu", "NiRu", "CuRu", "CoCu"]}
    rows = []
    for nm, members in fam.items():
        idx = np.where(pos.Catalyst.isin(members))[0]; dd = days[idx]; u2 = np.unique(dd)
        bs = [ea(np.concatenate([idx[dd == d_] for d_ in rng.choice(u2, len(u2), replace=True)])) for _ in range(400)]
        Tm = pos.temperature.values[idx]
        rows.append(dict(group=nm, Ea_eV=ea(idx), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n=len(idx),
                         T_min=Tm.min(), T_max=Tm.max(), share_at_930C=float(np.mean(Tm == 930))))
    EA = pd.DataFrame(rows); EA.to_csv(RESULTS / "separability_activation_energy.csv", index=False); print(EA.round(2).to_string(), flush=True)


def part_levers():
    rng = np.random.RandomState(SEED); sub = SPLITS[:10]; base = cv_r2(sub); rows = []
    for j, lev in enumerate(LEV):
        gain = (cv_r2(sub, slope_levers=[j]) - base).mean()
        null = np.array([(cv_r2(sub, slope_levers=[j], perm=rng.permutation(c)) - base).mean() for _ in range(200)])
        rows.append(dict(lever=lev, gain_r2=gain, null_mean=null.mean(), null_q95=np.quantile(null, 0.95),
                         p_perm=float((np.sum(null >= gain) + 1) / (len(null) + 1))))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "separability_lever_exceptions.csv", index=False)


if __name__ == "__main__":
    PARTS = {"models": part_models, "collapse": part_collapse, "ea": part_ea, "levers": part_levers}
    for name in (sys.argv[1:] or list(PARTS)):
        print("=====", name, flush=True); PARTS[name]()
