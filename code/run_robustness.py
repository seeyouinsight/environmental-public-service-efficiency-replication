from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
PANEL = ROOT / "inputs" / "sdm_covariates_294x21.csv"
SHP = ROOT / "inputs" / "China.shp"
OUTCOMES = {
    "EBS": ROOT / "inputs" / "GEE.xlsx",
    "EC": ROOT / "inputs" / "EC.xlsx",
    "TC": ROOT / "inputs" / "TC.xlsx",
}
XCOLS = ["lncc", "lnpk", "lnur", "lnjj", "lnpop"]


def read_outcome(path: Path, label: str) -> pd.DataFrame:
    z = pd.read_excel(path, index_col=0)
    z.index = z.index.astype(str).str.strip()
    z.columns = [int(c) for c in z.columns]
    return (
        z.rename_axis("city")
        .reset_index()
        .melt(id_vars="city", var_name="year", value_name=label)
        .assign(year=lambda q: q.year.astype(int))
    )


def row_standardize(a: np.ndarray) -> np.ndarray:
    a = a.astype(float)
    np.fill_diagonal(a, 0.0)
    rs = a.sum(axis=1)
    if np.any(rs == 0):
        raise ValueError(f"Spatial weights contain {int((rs == 0).sum())} isolates")
    return a / rs[:, None]


def build_weights(cities: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    g = gpd.read_file(SHP)
    g["city"] = g["地名"].astype(str).str.strip()
    g = g.drop_duplicates("city").set_index("city")
    missing = sorted(set(cities) - set(g.index))
    if missing:
        raise ValueError(f"Cities missing from shapefile: {missing}")
    g = g.loc[cities]
    n = len(g)

    queen = np.zeros((n, n), dtype=float)
    geoms = list(g.geometry)
    for i in range(n):
        gi = geoms[i]
        for j in range(i + 1, n):
            if gi.touches(geoms[j]):
                queen[i, j] = queen[j, i] = 1.0

    gp = g.to_crs("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs")
    xy = np.c_[gp.geometry.centroid.x.to_numpy(), gp.geometry.centroid.y.to_numpy()]
    dist = cdist(xy, xy)
    np.fill_diagonal(dist, np.inf)
    isolates = np.where(queen.sum(axis=1) == 0)[0]
    for i in isolates:
        j = int(np.argmin(dist[i]))
        queen[i, j] = queen[j, i] = 1.0

    knn = np.zeros((n, n), dtype=float)
    for i in range(n):
        js = np.argpartition(dist[i], 4)[:4]
        knn[i, js] = 1.0
    knn = np.maximum(knn, knn.T)
    return row_standardize(queen), row_standardize(knn), {
        "n": n,
        "queen_undirected_edges": int(queen.sum() / 2),
        "queen_isolates_repaired": int(len(isolates)),
        "knn_symmetrized_edges": int(knn.sum() / 2),
    }


def twoway_within(a: np.ndarray, n: int, t: int) -> np.ndarray:
    """Input is ordered year-major, then city."""
    if a.ndim == 1:
        a = a[:, None]
    q = a.reshape(t, n, a.shape[1])
    z = q - q.mean(axis=0, keepdims=True) - q.mean(axis=1, keepdims=True) + q.mean(axis=(0, 1), keepdims=True)
    return z.reshape(t * n, a.shape[1])


def sdm_fit(df: pd.DataFrame, ycol: str, W: np.ndarray, lag_x: bool = False) -> dict:
    d = df.copy().sort_values(["year", "city"]).reset_index(drop=True)
    cities = sorted(d.city.unique())
    years = sorted(d.year.unique())
    n, t = len(cities), len(years)
    expected = pd.MultiIndex.from_product([years, cities], names=["year", "city"])
    got = pd.MultiIndex.from_frame(d[["year", "city"]])
    if not expected.equals(got):
        raise ValueError("SDM input is not a balanced year-major panel")
    if W.shape != (n, n):
        raise ValueError(f"W shape {W.shape} != {(n,n)}")

    y = d[ycol].to_numpy(float)
    X = d[XCOLS].to_numpy(float)
    Wy = np.concatenate([W @ y[k * n:(k + 1) * n] for k in range(t)])
    WX = np.vstack([W @ X[k * n:(k + 1) * n] for k in range(t)])
    yw = twoway_within(y, n, t).ravel()
    wyw = twoway_within(Wy, n, t).ravel()
    Zw = twoway_within(np.c_[X, WX], n, t)
    ztz_inv = np.linalg.pinv(Zw.T @ Zw)
    eig = np.linalg.eigvals(W)

    def profile(rho: float):
        yr = yw - rho * wyw
        coef = ztz_inv @ (Zw.T @ yr)
        resid = yr - Zw @ coef
        sse = float(resid @ resid)
        sign, logdet = np.linalg.slogdet(np.eye(n) - rho * W)
        if sign == 0 or sse <= 0:
            return np.inf, coef, resid, np.nan
        ll = t * logdet - (n * t / 2.0) * (math.log(2 * math.pi) + 1.0 + math.log(sse / (n * t)))
        return -ll, coef, resid, sse

    opt = minimize_scalar(lambda r: profile(float(r))[0], bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-9})
    rho = float(opt.x)
    nll, coef, resid, sse = profile(rho)
    sigma2 = sse / (n * t)

    # Joint observed-information covariance for rho, beta, and theta. The
    # likelihood is concentrated over sigma2, and its numerical Hessian keeps
    # the rho-slope covariance needed for impact standard errors.
    def joint_nll(v):
        rr = float(v[0])
        cc = np.asarray(v[1:], float)
        ee = yw - rr * wyw - Zw @ cc
        ss = float(ee @ ee)
        ld = float(np.real(np.sum(np.log(1.0 - rr * eig))))
        if not np.isfinite(ld) or ss <= 0:
            return np.inf
        return -t * ld + (n * t / 2.0) * (math.log(2 * math.pi) + 1.0 + math.log(ss / (n * t)))

    v0 = np.r_[rho, coef]
    steps = 2e-5 * (1.0 + np.abs(v0))
    pnum = len(v0)
    H = np.zeros((pnum, pnum), float)
    f0 = joint_nll(v0)
    for i in range(pnum):
        ei = np.zeros(pnum); ei[i] = steps[i]
        H[i, i] = (joint_nll(v0 + ei) - 2 * f0 + joint_nll(v0 - ei)) / (steps[i] ** 2)
        for j in range(i + 1, pnum):
            ej = np.zeros(pnum); ej[j] = steps[j]
            hij = (joint_nll(v0 + ei + ej) - joint_nll(v0 + ei - ej) - joint_nll(v0 - ei + ej) + joint_nll(v0 - ei - ej)) / (4 * steps[i] * steps[j])
            H[i, j] = H[j, i] = hij
    cov_joint = np.linalg.pinv((H + H.T) / 2.0)
    var_rho = float(cov_joint[0, 0])
    cov_z = cov_joint[1:, 1:]

    rows = []
    S = np.linalg.inv(np.eye(n) - rho * W)
    for j, x in enumerate(XCOLS):
        beta, theta = float(coef[j]), float(coef[j + len(XCOLS)])
        total = (beta + theta) / (1 - rho)
        impact_matrix = S @ (beta * np.eye(n) + theta * W)
        direct = float(np.trace(impact_matrix) / n)
        indirect = float(total - direct)
        vb = cov_z[j, j]
        vt = cov_z[j + len(XCOLS), j + len(XCOLS)]
        cbt = cov_z[j, j + len(XCOLS)]
        deriv = (beta + theta) / ((1 - rho) ** 2)
        grad = np.zeros(1 + 2 * len(XCOLS))
        grad[0] = deriv
        grad[1 + j] = 1 / (1 - rho)
        grad[1 + j + len(XCOLS)] = 1 / (1 - rho)
        var_total = float(grad @ cov_joint @ grad)
        se = math.sqrt(max(var_total, 0.0))
        z = total / se if se > 0 else np.nan
        p = math.erfc(abs(z) / math.sqrt(2)) if np.isfinite(z) else np.nan
        beta_se, theta_se = math.sqrt(max(vb, 0.0)), math.sqrt(max(vt, 0.0))
        beta_p = math.erfc(abs(beta / beta_se) / math.sqrt(2)) if beta_se > 0 else np.nan
        theta_p = math.erfc(abs(theta / theta_se) / math.sqrt(2)) if theta_se > 0 else np.nan
        rows.append({
            "variable": x, "beta": beta, "beta_se": beta_se, "beta_p": beta_p,
            "theta": theta, "theta_se": theta_se, "theta_p": theta_p,
            "direct_effect": direct, "indirect_effect": indirect,
            "total_effect": total, "se": se, "p": p,
        })
    return {
        "rho": rho,
        "rho_se": math.sqrt(var_rho) if np.isfinite(var_rho) and var_rho >= 0 else np.nan,
        "n_cities": n,
        "n_years": t,
        "observations": n * t,
        "loglik": -nll,
        "within_r2": 1.0 - sse / float(np.sum((yw - yw.mean()) ** 2)),
        "impacts": rows,
        "optimizer_success": bool(opt.success),
    }


def classify(values: pd.DataFrame, fixed: bool) -> pd.DataFrame:
    long = values.copy()
    if fixed:
        cuts = np.quantile(long["value"].dropna(), [0.25, 0.5, 0.75])
        long["state"] = np.digitize(long.value, cuts, right=True) + 1
    else:
        long["state"] = long.groupby("year")["value"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
        )
    return long


def markov_metrics(values: pd.DataFrame, W: np.ndarray, cities: list[str], fixed: bool, a: int, b: int) -> dict:
    z = classify(values, fixed)
    piv = z.pivot(index="year", columns="city", values="state").loc[:, cities]
    raw = values.pivot(index="year", columns="city", values="value").loc[:, cities]
    lag_long = []
    for y in raw.index:
        lag_long.append(pd.DataFrame({"city": cities, "year": y, "value": W @ raw.loc[y].to_numpy(float)}))
    lag_state = classify(pd.concat(lag_long, ignore_index=True), fixed).pivot(index="year", columns="city", values="state").loc[:, cities]
    years = [y for y in range(a, b) if y in piv.index and y + 1 in piv.index]
    counts = np.zeros((4, 4, 4), dtype=int)  # neighbor state, origin, destination
    for y in years:
        s0 = piv.loc[y].to_numpy(int)
        s1 = piv.loc[y + 1].to_numpy(int)
        ns = lag_state.loc[y].to_numpy(int)
        for i in range(len(cities)):
            counts[ns[i] - 1, s0[i] - 1, s1[i] - 1] += 1

    total = counts.sum()
    persistence = sum(counts[k, i, i] for k in range(4) for i in range(4)) / total
    upward = sum(counts[k, i, j] for k in range(4) for i in range(4) for j in range(i + 1, 4)) / total
    low_num = sum(counts[0, i, j] for i in range(4) for j in range(i + 1, 4))
    low_den = counts[0].sum()
    high_num = sum(counts[3, i, j] for i in range(4) for j in range(i + 1, 4))
    high_den = counts[3].sum()

    # LR test: destination is conditionally independent of neighbor state given origin.
    lr = 0.0
    df_lr = 0
    for i in range(4):
        tab = counts[:, i, :]
        active_r = tab.sum(axis=1) > 0
        active_c = tab.sum(axis=0) > 0
        sub = tab[np.ix_(active_r, active_c)]
        if sub.shape[0] < 2 or sub.shape[1] < 2:
            continue
        exp = sub.sum(axis=1, keepdims=True) @ sub.sum(axis=0, keepdims=True) / sub.sum()
        mask = sub > 0
        lr += float(2 * np.sum(sub[mask] * np.log(sub[mask] / exp[mask])))
        df_lr += (sub.shape[0] - 1) * (sub.shape[1] - 1)
    p_lr = float(chi2.sf(lr, df_lr)) if df_lr > 0 else np.nan
    return {
        "period": f"{a}-{b}",
        "fixed_thresholds": fixed,
        "transitions": int(total),
        "persistence": persistence,
        "upward": upward,
        "upward_neighbor_low": low_num / low_den if low_den else np.nan,
        "upward_neighbor_high": high_num / high_den if high_den else np.nan,
        "lr_stat": lr,
        "lr_df": int(df_lr),
        "lr_p": p_lr,
    }


def main():
    panel = pd.read_csv(PANEL)
    for label, path in OUTCOMES.items():
        panel = panel.merge(read_outcome(path, label), on=["city", "year"], how="left", validate="one_to_one")

    base = panel[panel.reconstructed_4998_sample.astype(bool)].copy()
    cities = sorted(base.city.unique())
    base = base.sort_values(["year", "city"]).reset_index(drop=True)
    Wq, Wk, weight_audit = build_weights(cities)

    specs = []
    spec_frames = {
        "Baseline: queen, reconstructed balanced panel": (base, Wq),
        "Alternative W: symmetric 4-nearest-neighbor": (base, Wk),
    }
    lag = base.copy().sort_values(["city", "year"])
    lag[XCOLS] = lag.groupby("city")[XCOLS].shift(1)
    lag = lag.dropna(subset=XCOLS)
    lag = lag[lag.year >= 2001]
    spec_frames["Lagged X: one-year lag, queen"] = (lag, Wq)

    flags = ["cc_observed", "ur_observed", "jj_observed", "pop_observed", "engel_observed"]
    cc0 = base[(base.year >= 2012) & (base.year <= 2019)].copy()
    ok_city = cc0.groupby("city")[flags].all().all(axis=1)
    ccities = sorted(ok_city[ok_city].index)
    cc = cc0[cc0.city.isin(ccities)].copy()
    Wq_cc, _, cc_audit = build_weights(ccities)
    spec_frames["Complete case without interpolation: 2012-2019, queen"] = (cc, Wq_cc)

    for spec, (d, w) in spec_frames.items():
        for y in OUTCOMES:
            fit = sdm_fit(d, y, w)
            for imp in fit.pop("impacts"):
                specs.append({"specification": spec, "outcome": y, **fit, **imp})
            print(json.dumps({"done": spec, "outcome": y, "rho": fit["rho"]}, ensure_ascii=True), flush=True)
    sdm = pd.DataFrame(specs)
    sdm.to_csv(OUT / "robustness_sdm.csv", index=False, encoding="utf-8-sig")

    shape_names = set(gpd.read_file(SHP)["地名"].astype(str).str.strip())
    all_cities = sorted(set(panel.city.unique()) & shape_names)
    Wq_all, Wk_all, all_audit = build_weights(all_cities)
    ebs = panel[["city", "year", "EBS"]].rename(columns={"EBS": "value"})
    markov = []
    for wname, w in [("Queen", Wq_all), ("4NN", Wk_all)]:
        for fixed in [False, True]:
            for a, b in [(2000, 2010), (2011, 2020)]:
                markov.append({"weight": wname, **markov_metrics(ebs, w, all_cities, fixed, a, b)})
    pd.DataFrame(markov).to_csv(OUT / "robustness_markov.csv", index=False, encoding="utf-8-sig")

    audit = {
        "base_observations": int(len(base)),
        "base_cities": int(len(cities)),
        "base_years": [int(base.year.min()), int(base.year.max())],
        "complete_case_observations": int(len(cc)),
        "complete_case_cities": int(len(ccities)),
        "complete_case_years": [int(cc.year.min()), int(cc.year.max())],
        "complete_case_definition": "All five covariates observed without interpolation in every year 2012-2019. This is the longest contiguous eight-year window retaining more than 200 balanced cities; 2020 is excluded because population density was imputed for all sample cities.",
        "base_weights": weight_audit,
        "complete_case_weights": cc_audit,
        "all_city_weights": all_audit,
        "markov_robustness_cities": int(len(all_cities)),
        "markov_excluded_unmatched_legacy_city_count": int(panel.city.nunique() - len(all_cities)),
        "method_note": "Two-way fixed-effects SDM estimated by concentrated maximum likelihood. Total effect=(beta+theta)/(1-rho) for row-standardized W. Standard errors use the inverse numerical Hessian of the joint concentrated likelihood for rho, beta, and theta; impact standard errors use the full delta method.",
    }
    (OUT / "robustness_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
