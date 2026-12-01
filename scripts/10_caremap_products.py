"""CaReMap products on grown runs (lg score).  Run:  python 10_caremap_products.py [core|map|fewshot|design ...]

core    : fit on all grown runs; variance shares, noise per catalyst, trait rows, trait similarity,
          response fingerprint (slope of the catalyst-recipe surface per lever), day-jackknife uncertainty
map     : TiPt-vs-Fe dominance over temperature x ethanol partial pressure, winner map over all catalysts,
          probability of a dense array (>= 5 tubes/um) per catalyst
fewshot : leave-one-catalyst-out; place the unseen catalyst from k of its own runs
          (level only  vs  level + trait row)
design  : which additional Fe/TiPt runs shrink the uncertainty of the TiPt-Fe contrast fastest
          (greedy vs random); posterior variance of a GP does not depend on the unseen outcomes,
          so this is computed without new experiments
"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
from scipy.stats import norm
from common import load, RESULTS, CATALYSTS
from caremap_gp import CaReMapGP

SEED = 0
LEVERS = ["Temperature", "ln total flow", "ln p(EtOH)", "ln p(H2)", "ln reduction time", "ln growth time"]
df = load(); pos = df[df.score > 0].reset_index(drop=True)


def levers(d_):
    tot = d_["H2"] + d_["real_EtOH"] + d_["Ar"]
    return np.column_stack([d_.temperature, np.log(tot), np.log(d_.pEtOH), np.log(d_.pH2),
                            np.log(d_["red time"]), np.log(d_["growth time"])])


F = levers(pos); MU, SD = F.mean(0), F.std(0); Z = (F - MU) / SD
c = pd.Categorical(pos.Catalyst, categories=CATALYSTS).codes
d = pos.day_idx.values; y = pos.lg.values
NEW_DAY = 10_000                      # an index no training run has: prediction for a future day
GP_KW = dict(seed=SEED, n_restarts=3, day=False)   # final CaReMap: no day term (see 09_caremap_eval.py)


def fit_all(mask=None, **kw):
    m = np.ones(len(y), bool) if mask is None else mask
    return CaReMapGP(len(CATALYSTS), **{**GP_KW, **kw}).fit(Z[m], c[m], d[m], y[m])


def grid_TE(nT=41, nE=41):
    T = np.linspace(870, 990, nT); pE = np.exp(np.linspace(np.log(0.006), np.log(0.20), nE))
    TT, EE = np.meshgrid(T, pE, indexing="ij")
    ref = np.median(F, axis=0)
    G = np.tile(ref, (TT.size, 1)); G[:, 0] = TT.ravel(); G[:, 2] = np.log(EE.ravel())
    return TT.ravel(), EE.ravel(), (G - MU) / SD


def summaries(g):
    sh, _ = g.variance_shares()
    E = g.P["E"].numpy()
    out = dict(shares=sh, noise_sd=dict(zip(CATALYSTS, np.exp(g.P["log_noise"].numpy()).tolist())),
               sim=(E @ E.T).tolist())
    # response fingerprint: latent difference for +-0.5 SD of each lever at the median recipe
    x0 = (np.median(F, axis=0) - MU) / SD; fp = np.zeros((len(CATALYSTS), 6)); fz = np.zeros_like(fp)
    for ci in range(len(CATALYSTS)):
        Xq = np.vstack([x0 + 0.5 * np.eye(6)[j] for j in range(6)] + [x0 - 0.5 * np.eye(6)[j] for j in range(6)])
        m, C = g.predict(Xq, np.full(12, ci), np.full(12, NEW_DAY), latent=True, full_cov=True)
        for j in range(6):
            fp[ci, j] = m[j] - m[6 + j]
            fz[ci, j] = fp[ci, j] / np.sqrt(max(C[j, j] + C[6 + j, 6 + j] - 2 * C[j, 6 + j], 1e-9))
    out["fingerprint"] = fp.tolist(); out["fingerprint_z"] = fz.tolist()
    # TiPt - Fe contrast along p(EtOH) at 930 C, median other levers
    pE = np.exp(np.linspace(np.log(0.006), np.log(0.20), 60)); ref = np.median(F, axis=0)
    G = np.tile(ref, (60, 1)); G[:, 0] = 930; G[:, 2] = np.log(pE); Gz = (G - MU) / SD
    Xq = np.vstack([Gz, Gz]); cq = np.r_[np.full(60, CATALYSTS.index("TiPt")), np.full(60, CATALYSTS.index("Fe"))]
    m, C = g.predict(Xq, cq, np.full(120, NEW_DAY), latent=True, full_cov=True)
    diff = m[:60] - m[60:]; dv = np.diag(C)[:60] + np.diag(C)[60:] - 2 * np.diag(C[:60, 60:])
    out["contrast_pE"] = pE.tolist(); out["contrast_mean"] = diff.tolist(); out["contrast_sd"] = np.sqrt(np.clip(dv, 1e-9, None)).tolist()
    sgn = np.where(np.diff(np.sign(diff)) != 0)[0]
    out["crossover_pEtOH"] = float(np.exp(np.interp(0, [diff[sgn[0] + 1], diff[sgn[0]]], [np.log(pE[sgn[0] + 1]), np.log(pE[sgn[0]])]))) if len(sgn) else None
    return out


def run_core():
    t0 = time.time(); g = fit_all(); S = summaries(g)
    days = np.sort(np.unique(d)); blocks = np.array_split(np.random.RandomState(SEED).permutation(days), 10); jk = []
    for b in blocks:                                     # delete-a-group-of-days jackknife
        jk.append(summaries(fit_all(mask=~np.isin(d, b), n_restarts=2)))
        print("jackknife", len(jk), f"{time.time() - t0:.0f}s", flush=True)
    nj = len(jk); jse = lambda a: np.sqrt((nj - 1) / nj * ((a - a.mean(0)) ** 2).sum(0))
    rows = [dict(component=k, share=v, se=float(jse(np.array([j["shares"][k] for j in jk])))) for k, v in S["shares"].items()]
    pd.DataFrame(rows).to_csv(RESULTS / "caremap_variance_shares.csv", index=False)
    rep = pd.read_csv(RESULTS / "replicate_noise_by_catalyst.csv").set_index("catalyst")["pooled_sd"]
    pd.DataFrame([dict(catalyst=k, model_noise_sd=v, se=float(jse(np.array([j["noise_sd"][k] for j in jk]))),
                       replicate_sd=rep.get(k, np.nan)) for k, v in S["noise_sd"].items()]).to_csv(RESULTS / "caremap_noise_by_catalyst.csv", index=False)
    sim = np.array(S["sim"]); sim_se = jse(np.array([j["sim"] for j in jk]))
    pd.DataFrame(sim, index=CATALYSTS, columns=CATALYSTS).to_csv(RESULTS / "caremap_trait_similarity.csv")
    pd.DataFrame(sim_se, index=CATALYSTS, columns=CATALYSTS).to_csv(RESULTS / "caremap_trait_similarity_se.csv")
    pd.DataFrame(g.P["E"].numpy(), index=CATALYSTS, columns=[f"trait{r + 1}" for r in range(g.rank)]).to_csv(RESULTS / "caremap_traits.csv")
    fp = np.array(S["fingerprint"]); fp_se = jse(np.array([j["fingerprint"] for j in jk]))
    pd.DataFrame(fp, index=CATALYSTS, columns=LEVERS).to_csv(RESULTS / "caremap_fingerprint.csv")
    pd.DataFrame(fp / np.clip(fp_se, 1e-9, None), index=CATALYSTS, columns=LEVERS).to_csv(RESULTS / "caremap_fingerprint_jackknife_z.csv")
    pd.DataFrame(S["fingerprint_z"], index=CATALYSTS, columns=LEVERS).to_csv(RESULTS / "caremap_fingerprint_posterior_z.csv")
    cm = np.array([j["contrast_mean"] for j in jk])
    pd.DataFrame(dict(pEtOH=S["contrast_pE"], diff=S["contrast_mean"], post_sd=S["contrast_sd"], jk_se=jse(cm))).to_csv(RESULTS / "caremap_tipt_fe_contrast_930C.csv", index=False)
    cross = [j["crossover_pEtOH"] for j in jk]
    json.dump(dict(crossover_pEtOH=S["crossover_pEtOH"], jackknife=cross, lengthscale_shared=np.exp(g.P["log_lf"].numpy()).tolist(),
                   interaction_scale=np.exp(g.P["log_lg"].numpy()).tolist(), s_level=float(np.exp(g.P["log_sa"])),
                   s_shared=float(np.exp(g.P["log_sf"])), s_day=(float(np.exp(g.P["log_sd"])) if g.day else None), objective=g.final_loss_),
              open(RESULTS / "caremap_hyperparameters.json", "w"), indent=2)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string()); print(pd.read_csv(RESULTS / "caremap_noise_by_catalyst.csv").round(2).to_string())
    print("similarity"); print(pd.DataFrame(sim, index=CATALYSTS, columns=CATALYSTS).round(2).to_string())
    print("fingerprint (dex per 1 SD)"); print(pd.DataFrame(fp, index=CATALYSTS, columns=LEVERS).round(2).to_string())
    print("fingerprint jackknife z"); print(pd.DataFrame(fp / np.clip(fp_se, 1e-9, None), index=CATALYSTS, columns=LEVERS).round(1).to_string())
    print("crossover p(EtOH) at 930 C:", S["crossover_pEtOH"], "jackknife:", [None if v is None else round(v, 4) for v in cross])


def run_map():
    from sklearn.ensemble import GradientBoostingClassifier
    g = fit_all(); T, pE, Gz = grid_TE(); n = len(T)
    iT, iF = CATALYSTS.index("TiPt"), CATALYSTS.index("Fe")
    # joint latent posterior for all catalysts at each grid point, in chunks
    mean = np.zeros((n, len(CATALYSTS))); sdv = np.zeros_like(mean); p_best = np.zeros_like(mean); p_tipt = np.zeros(n); dmean = np.zeros(n); dsd = np.zeros(n)
    rng = np.random.RandomState(SEED)
    for i in range(n):
        Xq = np.tile(Gz[i], (len(CATALYSTS), 1))
        m, C = g.predict(Xq, np.arange(len(CATALYSTS)), np.full(len(CATALYSTS), NEW_DAY), latent=True, full_cov=True)
        mean[i] = m; sdv[i] = np.sqrt(np.clip(np.diag(C), 1e-9, None))
        dmean[i] = m[iT] - m[iF]; dsd[i] = np.sqrt(max(C[iT, iT] + C[iF, iF] - 2 * C[iT, iF], 1e-9))
        p_tipt[i] = norm.cdf(dmean[i] / dsd[i])
        smp = rng.multivariate_normal(m, C + 1e-8 * np.eye(len(m)), size=400)
        p_best[i] = np.bincount(smp.argmax(1), minlength=len(CATALYSTS)) / 400
    # support: distance (in SD units of T and ln pEtOH) to the nearest actual run of each catalyst
    zT, zE = (T - MU[0]) / SD[0], (np.log(pE) - MU[2]) / SD[2]
    def nn(ci):
        m_ = c == ci
        return np.sqrt((zT[:, None] - Z[m_, 0][None]) ** 2 + (zE[:, None] - Z[m_, 2][None]) ** 2).min(1)
    out = pd.DataFrame(dict(T=T, pEtOH=pE, diff_tipt_fe=dmean, diff_sd=dsd, p_tipt_gt_fe=p_tipt, nn_tipt=nn(iT), nn_fe=nn(iF),
                            winner=[CATALYSTS[k] for k in mean.argmax(1)], p_winner=p_best.max(1)))
    for k, nm in enumerate(CATALYSTS):
        out[f"mean_{nm}"] = mean[:, k]; out[f"sd_{nm}"] = sdv[:, k]; out[f"pbest_{nm}"] = p_best[:, k]; out[f"nn_{nm}"] = nn(k)
    # probability of a dense array (score >= 1000, i.e. >= 5 tubes/um) on a new day = P(grow) * P(lg >= 3 | grown)
    Fa = levers(df); Xa = np.column_stack([(Fa - MU) / SD, np.eye(len(CATALYSTS))[pd.Categorical(df.Catalyst, categories=CATALYSTS).codes]])
    clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8, min_samples_leaf=6, random_state=SEED).fit(Xa, df.grow.values)
    noise = np.exp(g.P["log_noise"].numpy()); s_day = float(np.exp(g.P["log_sd"])) if g.day else 0.0
    for k, nm in enumerate(CATALYSTS):
        pg = clf.predict_proba(np.column_stack([Gz, np.tile(np.eye(len(CATALYSTS))[k], (n, 1))]))[:, 1]
        sp = np.sqrt(sdv[:, k] ** 2 + noise[k] ** 2 + s_day ** 2)
        out[f"pgrow_{nm}"] = pg; out[f"pdense_{nm}"] = pg * (1 - norm.cdf((3.0 - mean[:, k]) / sp))
    out.to_csv(RESULTS / "caremap_dominance_grid.csv", index=False)
    ind = (out.nn_tipt < 0.75) & (out.nn_fe < 0.75)
    print("grid points:", n, " supported by both Fe and TiPt runs:", int(ind.sum()))
    print("supported region: P(TiPt>Fe)>0.9 in %.0f%%, <0.1 in %.0f%%, undecided %.0f%%" % (100 * (out.p_tipt_gt_fe[ind] > 0.9).mean(), 100 * (out.p_tipt_gt_fe[ind] < 0.1).mean(), 100 * ((out.p_tipt_gt_fe[ind] >= 0.1) & (out.p_tipt_gt_fe[ind] <= 0.9)).mean()))
    print("winner counts over the whole grid:", out.winner.value_counts().to_dict())
    best = {nm: (float(out[f"pdense_{nm}"].max()), float(out.loc[out[f"pdense_{nm}"].idxmax(), "T"]), float(out.loc[out[f"pdense_{nm}"].idxmax(), "pEtOH"])) for nm in CATALYSTS}
    print("max P(dense) and where (T, pEtOH):", {k: (round(v[0], 2), round(v[1]), round(v[2], 3)) for k, v in best.items()})


def run_fewshot():
    rows = []; t0 = time.time(); rng = np.random.RandomState(SEED)
    for ci, name in enumerate(CATALYSTS):
        te = np.where(c == ci)[0]; trm = c != ci
        g = CaReMapGP(len(CATALYSTS), **{**GP_KW, "n_restarts": 2}).fit(Z[trm], c[trm], d[trm], y[trm])
        new_c = np.full(len(te), len(CATALYSTS))
        m0, _ = g.predict(Z[te], new_c, d[te]); base = dict(catalyst=name, n=len(te), zero_shot_rmse=float(np.sqrt(np.mean((y[te] - m0) ** 2))))
        for k in (1, 2, 3, 5, 8, 12):
            if len(te) < k + 8:
                continue
            e_lvl, e_trt, e_mean = [], [], []
            for _ in range(6):
                ki = rng.choice(len(te), k, replace=False); ri = np.setdiff1d(np.arange(len(te)), ki)
                for store, ft in ((e_lvl, False), (e_trt, True)):
                    g2 = g.condition_new_catalyst(Z[te][ki], d[te][ki], y[te][ki], fit_trait=ft, steps=60)
                    mp, _ = g2.predict(Z[te][ri], new_c[ri], d[te][ri])
                    store.append(np.mean((y[te][ri] - mp) ** 2))
                e_mean.append(np.mean((y[te][ri] - y[te][ki].mean()) ** 2))
            rows.append({**base, "k": k, "rmse_level_only": float(np.sqrt(np.mean(e_lvl))), "rmse_level_plus_trait": float(np.sqrt(np.mean(e_trt))),
                         "rmse_mean_of_k": float(np.sqrt(np.mean(e_mean)))})
        pd.DataFrame(rows).to_csv(RESULTS / "caremap_fewshot.csv", index=False)
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); w = lambda g_, col: np.sqrt(np.average(g_[col] ** 2, weights=g_.n))
    S = R.groupby("k").apply(lambda g_: pd.Series({c_: w(g_, c_) for c_ in ("zero_shot_rmse", "rmse_level_only", "rmse_level_plus_trait", "rmse_mean_of_k")} | {"catalysts": len(g_)}))
    S.to_csv(RESULTS / "caremap_fewshot_summary.csv"); print(S.round(3).to_string())


def run_design():
    g = fit_all(); iT, iF = CATALYSTS.index("TiPt"), CATALYSTS.index("Fe"); ref = np.median(F, axis=0)
    def pts(Ts, pEs):
        TT, EE = np.meshgrid(Ts, pEs, indexing="ij"); G = np.tile(ref, (TT.size, 1)); G[:, 0] = TT.ravel(); G[:, 2] = np.log(EE.ravel())
        return TT.ravel(), EE.ravel(), (G - MU) / SD
    tT, tE, tZ = pts(np.linspace(900, 960, 7), np.exp(np.linspace(np.log(0.02), np.log(0.12), 7)))      # where the ranking is decided
    cT, cE, cZ = pts(np.array([890., 910., 930., 950., 970.]), np.array([0.01, 0.02, 0.04, 0.06, 0.09, 0.14]))
    nt, nc = len(tT), len(cT)
    Xq = np.vstack([tZ, tZ, cZ, cZ]); cq = np.r_[np.full(nt, iT), np.full(nt, iF), np.full(nc, iT), np.full(nc, iF)]
    _, C = g.predict(Xq, cq, np.full(len(cq), NEW_DAY), latent=True, full_cov=True)
    noise = np.exp(2 * g.P["log_noise"].numpy()); s_day2 = float(np.exp(2 * g.P["log_sd"])) if g.day else 0.0
    cand_noise = np.r_[np.full(nc, noise[iT]), np.full(nc, noise[iF])] + s_day2      # replicate noise of the catalyst (+ day variance if modelled)
    A = np.zeros((nt, len(cq))); A[np.arange(nt), np.arange(nt)] = 1; A[np.arange(nt), nt + np.arange(nt)] = -1
    obj = lambda C_: float(np.sqrt(np.mean(np.einsum("ij,jk,ik->i", A, C_, A))))
    upd = lambda C_, j: C_ - np.outer(C_[:, j], C_[j, :]) / (C_[j, j] + cand_noise[j - 2 * nt])
    cand = np.arange(2 * nt, 2 * nt + 2 * nc); N = 40
    Cg = C.copy(); greedy = [obj(Cg)]; picks = []
    for _ in range(N):
        j = min(cand, key=lambda jj: obj(upd(Cg, jj))); Cg = upd(Cg, j); greedy.append(obj(Cg)); picks.append(j)
    rng = np.random.RandomState(SEED); rnd = []
    for _ in range(200):
        Cr = C.copy(); tr = [obj(Cr)]
        for j in rng.choice(cand, N, replace=True):
            Cr = upd(Cr, j); tr.append(obj(Cr))
        rnd.append(tr)
    rnd = np.array(rnd)
    # one-recipe replication: all runs at the single most informative candidate pair (Fe and TiPt alternating)
    jb = picks[0]; pair = [jb, jb + nc if jb < 2 * nt + nc else jb - nc]; Cp = C.copy(); rep = [obj(Cp)]
    for i in range(N):
        Cp = upd(Cp, pair[i % 2]); rep.append(obj(Cp))
    pd.DataFrame(dict(n_added=np.arange(N + 1), greedy=greedy, random_median=np.median(rnd, 0), random_lo=np.percentile(rnd, 2.5, 0),
                      random_hi=np.percentile(rnd, 97.5, 0), single_recipe_replicates=rep)).to_csv(RESULTS / "caremap_design_gain.csv", index=False)
    lab = [("TiPt" if j < 2 * nt + nc else "Fe", float(np.r_[cT, cT][j - 2 * nt]), float(np.r_[cE, cE][j - 2 * nt])) for j in picks]
    P = pd.DataFrame(lab, columns=["catalyst", "T", "pEtOH"]); P["order"] = np.arange(1, N + 1); P.to_csv(RESULTS / "caremap_design_picks.csv", index=False)
    print("contrast sd (dex): now %.3f | +20 greedy %.3f, random %.3f [%.3f, %.3f], one-recipe %.3f | +40 greedy %.3f, random %.3f" % (
        greedy[0], greedy[20], np.median(rnd, 0)[20], np.percentile(rnd, 2.5, 0)[20], np.percentile(rnd, 97.5, 0)[20], rep[20], greedy[40], np.median(rnd, 0)[40]))
    need = lambda arr, target: int(np.argmax(np.array(arr) <= target)) if np.any(np.array(arr) <= target) else None
    print("runs needed to reach the sd that random reaches after 40:", need(greedy, np.median(rnd, 0)[40]))
    print(P.head(20).groupby(["catalyst", "T", "pEtOH"]).size().sort_values(ascending=False).head(12).to_string())


if __name__ == "__main__":
    for part in (sys.argv[1:] or ["core", "map", "fewshot", "design"]):
        print("=====", part, flush=True); {"core": run_core, "map": run_map, "fewshot": run_fewshot, "design": run_design}[part]()
