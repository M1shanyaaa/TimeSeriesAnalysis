import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats
from scipy.optimize import minimize

SEED = 42
M, H = 12, 12
HERE = Path(__file__).resolve().parent
MAIN = "Inflation"
SERIES = {
    "Inflation": dict(file="cpi.csv", col="cpi", div=1, n0=84, refit=6, yoy=True,
                      title="Річна інфляція (до того ж місяця минулого року), %"),
    "Sales": dict(file="sales.csv", col="TOTAL", div=1000, n0=24, refit=3,
                  title="Місячні продажі, тис. од."),
    "CPI_mm": dict(file="cpi.csv", col="cpi", div=1, n0=96, refit=6,
                   title="ІСЦ (до попереднього місяця), %"),
}
INK, INK2, GRID, AXIS, GRAY = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#898781"
BLUE, ORANGE, VIOLET, GREEN = "#2a78d6", "#eb6834", "#6250d6", "#1baf7a"


def run_naive(y, p, m, h):
    return np.r_[y[0], y[:-1]], np.repeat(y[-1], h)


def run_snaive(y, p, m, h):
    return np.r_[y[:m], y[:-m]], y[-m:][np.arange(h) % m]


def design(t, m):
    w = 2 * np.pi * t / m
    return np.column_stack([np.ones(len(t)), t / m, np.sin(w), np.cos(w)])


def run_lsm(y, p, m, h):
    t = np.arange(len(y), dtype=float)
    beta = np.linalg.lstsq(design(t, m), y, rcond=None)[0]
    return design(t, m) @ beta, design(np.arange(len(y), len(y) + h, dtype=float), m) @ beta


def run_ses(y, p, m, h):
    a, level, fit = p[0], y[0], np.empty(len(y))
    for t, v in enumerate(y):
        fit[t] = level
        level += a * (v - level)
    return fit, np.full(h, level)


def run_brown(y, p, m, h):
    a, s1, s2, fit = p[0], y[0], y[0], np.empty(len(y))
    for t, v in enumerate(y):
        fit[t] = 2 * s1 - s2 + a / (1 - a) * (s1 - s2)
        s1 = a * v + (1 - a) * s1
        s2 = a * s1 + (1 - a) * s2
    return fit, 2 * s1 - s2 + a / (1 - a) * (s1 - s2) * np.arange(1, h + 1)


def run_holt(y, p, m, h):
    a, b = p[0], p[1]
    phi = p[2] if len(p) > 2 else 1.0
    k0 = min(m, len(y) - 1)
    level, trend, fit = y[0], (y[k0] - y[0]) / k0, np.empty(len(y))
    for t, v in enumerate(y):
        fit[t] = level + phi * trend
        new = a * v + (1 - a) * fit[t]
        trend = b * (new - level) + (1 - b) * phi * trend
        level = new
    return fit, level + np.cumsum(phi ** np.arange(1, h + 1)) * trend


def run_tl(y, p, m, h):
    phi, level, e_s, e_a, fit = p[0], y[0], 0.0, 0.0, np.empty(len(y))
    for t, v in enumerate(y):
        fit[t] = level
        e = v - level
        e_s, e_a = phi * e + (1 - phi) * e_s, phi * abs(e) + (1 - phi) * e_a
        level += float(np.clip(abs(e_s) / e_a if e_a > 0 else 0.1, 0.05, 0.95)) * e
    return fit, np.full(h, level)


def run_hw(y, p, m, h, mult=False):
    a, b, g = p
    n, l0 = len(y), y[:m].mean()
    trend = (y[m:2 * m].mean() - l0) / m
    level = l0 + trend * (m - 1) / 2
    s = (y[:m] / l0 if mult else y[:m] - l0).copy()
    fit = np.r_[y[:m], np.zeros(n - m)]
    for t in range(m, n):
        i, base, v = t % m, level + trend, y[t]
        fit[t] = base * s[i] if mult else base + s[i]
        new = a * (v / s[i] if mult else v - s[i]) + (1 - a) * base
        trend = b * (new - level) + (1 - b) * trend
        s[i] = g * (v / new if mult else v - new) + (1 - g) * s[i]
        level = new
    k = np.arange(1, h + 1)
    idx = (n + k - 1) % m
    return fit, ((level + k * trend) * s[idx] if mult else level + k * trend + s[idx])


def run_hwm(y, p, m, h):
    return run_hw(y, p, m, h, True)


def spec(run, bounds=(), starts=(), seasonal=False):
    return dict(run=run, bounds=list(bounds), starts=starts, seasonal=seasonal)


BASELINES = ("Naive", "SNaive", "LSM")
SPEC = {
    "Naive": spec(run_naive), "SNaive": spec(run_snaive), "LSM": spec(run_lsm),
    "SES": spec(run_ses, [(.01, 1)], [[.1], [.5], [.9]]),
    "Brown": spec(run_brown, [(.01, .99)], [[.1], [.4]]),
    "Holt": spec(run_holt, [(.01, 1), (0, 1)], [[.3, .1], [.7, .3]]),
    "Holt-damped": spec(run_holt, [(.01, 1), (0, 1), (.8, .995)],
                        [[.3, .1, .9], [.7, .3, .98]]),
    "Trigg-Leach": spec(run_tl, [(.05, .5)], [[.1], [.3]]),
    "HW-add": spec(run_hw, [(.01, 1), (0, 1), (0, 1)],
                   [[.3, .05, .2], [.6, .1, .5]], True),
    "HW-mul": spec(run_hwm, [(.01, 1), (0, 1), (0, 1)],
                   [[.3, .05, .2], [.6, .1, .5]], True),
}
SMOOTHERS = [k for k in SPEC if k not in BASELINES]
FAMILY = {k: "base" for k in BASELINES}
FAMILY.update({k: "smooth" for k in SMOOTHERS})


def fit_params(name, y):
    sp = SPEC[name]
    if not sp["bounds"]:
        return []
    burn = M if sp["seasonal"] else 1

    def loss(p):
        e = (y - sp["run"](y, p, M, 1)[0])[burn:]
        return float(e @ e)

    best = min((minimize(loss, x0, bounds=sp["bounds"], method="L-BFGS-B")
                for x0 in sp["starts"]), key=lambda r: r.fun)
    return list(best.x)


def forecast(name, y, p, h):
    return SPEC[name]["run"](y, p, M, h)[1]


def rolling(y, n_end, n0, refit):
    frames, params = [], {}
    for o in range(n0, n_end):
        if (o - n0) % refit == 0:
            params = {k: fit_params(k, y[:o]) for k in SPEC}
        hh, scale = min(H, n_end - o), np.abs(np.diff(y[:o])).mean()
        for k in SPEC:
            frames.append(pd.DataFrame({
                "method": k, "origin": o, "h": np.arange(1, hh + 1),
                "actual": y[o:o + hh], "fc": forecast(k, y[:o], params[k], hh),
                "scale": scale}))
    R = pd.concat(frames, ignore_index=True)
    R["err"] = R["actual"] - R["fc"]
    R["ae"], R["se"] = R["err"].abs(), R["err"] ** 2
    R["sae"] = R["ae"] / R["scale"]
    return R


def summarize(R):
    g = R.groupby("method")
    out = pd.DataFrame({"RMSE": np.sqrt(g["se"].mean()), "MAE": g["ae"].mean(),
                        "MASE": g["sae"].mean(), "Bias": g["err"].mean()})
    for b in BASELINES:
        out[f"Виграш vs {b}, %"] = 100 * (1 - out["RMSE"] / out.loc[b, "RMSE"])
    return out.sort_values("RMSE")


def dm_test(e1, e2, h):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n, dc = len(d), d - d.mean()
    var = (dc @ dc + 2 * sum(dc[k:] @ dc[:-k] for k in range(1, h))) / n / n
    if var <= 0:
        return np.nan, 1.0
    stat = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, float(2 * stats.t.sf(abs(stat), n - 1))


def dm_table(R, best):
    rows = []
    for h in (1, 3, 12):
        E = R[R["h"] == h].pivot(index="origin", columns="method", values="err")
        if len(E) < 5:
            continue
        for other in [b for b in BASELINES] + [m for m in SMOOTHERS if m != best]:
            stat, p = dm_test(E[best], E[other], h)
            rows.append({"h": h, "проти": other, "n": len(E), "DM": stat, "p-value": p})
    return pd.DataFrame(rows)


def bootstrap_ratio(R, best, others, B=2000, block=12):
    rng = np.random.default_rng(SEED)
    S = R.pivot_table(index="origin", columns="method", values="se", aggfunc="sum")
    n = len(S)
    block = min(block, max(2, n // 4))
    starts = rng.integers(0, n, size=(B, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]
    rows = []
    for o in others:
        ratio = np.sqrt(S[best].to_numpy()[idx].sum(1) / S[o].to_numpy()[idx].sum(1))
        point = np.sqrt(S[best].sum() / S[o].sum())
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        rows.append({"проти": o, "RMSE_ratio": point, "CI_low": lo, "CI_high": hi,
                     "P(ratio<1)": float((ratio < 1).mean())})
    return pd.DataFrame(rows)


def win_rate(R, best):
    S = R.groupby(["origin", "method"]).agg(se=("se", "mean"), n=("h", "size")).reset_index()
    P = S[S["n"] == H].pivot(index="origin", columns="method", values="se")
    if len(P) < 5:
        return pd.DataFrame(columns=["проти", "origin", "частка перемог, %"])
    return pd.DataFrame([{"проти": o, "origin": len(P), "частка перемог, %": 100 * float((P[best] < P[o]).mean())}
                         for o in P.columns if o != best])


def sigma_h(R, name):
    r = R[R["method"] == name]
    s1 = np.sqrt(r.loc[r["h"] == 1, "se"].mean())
    out = []
    for h in range(1, H + 1):
        e = r.loc[r["h"] == h, "se"]
        out.append(np.sqrt(e.mean()) if len(e) >= 8 else s1 * np.sqrt(h))
    return np.array(out)


def acf(x, nlags):
    x = np.asarray(x) - np.mean(x)
    d = x @ x
    return np.array([x[k:] @ x[:-k] / d for k in range(1, nlags + 1)])


def describe(y, dates):
    t = np.arange(len(y))
    lr = stats.linregress(t / 12, y)
    detr = y - (lr.intercept + lr.slope * t / 12)
    month = pd.Series(detr).groupby(dates.dt.month.to_numpy()).transform("mean").to_numpy()
    r = acf(y, 12)
    return {"n": len(y), "mean": y.mean(), "std": y.std(ddof=1), "min": y.min(),
            "max": y.max(), "CV, %": 100 * y.std(ddof=1) / abs(y.mean()),
            "skew": stats.skew(y), "kurt": stats.kurtosis(y),
            "тренд, од./рік": lr.slope, "p(тренд)": lr.pvalue,
            "сила сезонності": 1 - np.var(detr - month) / np.var(detr),
            "ACF(1)": r[0], "ACF(12)": r[11]}


def analyse(key, root):
    cfg = SERIES[key]
    df = pd.read_csv(root / "data" / cfg["file"], encoding="utf-8-sig", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    y, dates = df[cfg["col"]].to_numpy(float) / cfg["div"], df["date"]
    if cfg.get("yoy"):
        y = (pd.Series(y / 100).rolling(12).apply(np.prod, raw=True).dropna().to_numpy() - 1) * 100
        dates = dates.iloc[11:].reset_index(drop=True)
    if len(df) != len(pd.date_range(dates.iloc[0], periods=len(df), freq="MS")) or dates.duplicated().any():
        raise ValueError(f"Ряд {key} має пропуски або дублікати дат.")
    n, n_dev = len(y), len(y) - H
    R = rolling(y, n_dev, cfg["n0"], cfg["refit"])
    table = summarize(R)
    best = table.loc[SMOOTHERS].sort_values("RMSE").index[0]
    second = [m for m in table.index if m in SMOOTHERS and m != best][0]
    P_dev = {k: fit_params(k, y[:n_dev]) for k in SPEC}
    hold = {k: forecast(k, y[:n_dev], P_dev[k], H) for k in SPEC}
    scale = np.abs(np.diff(y[:n_dev])).mean()
    hold_tab = pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((y[n_dev:] - f) ** 2)),
                                 "MAE": np.mean(np.abs(y[n_dev:] - f)),
                                 "MASE": np.mean(np.abs(y[n_dev:] - f)) / scale}
                             for k, f in hold.items()}).T.sort_values("RMSE")
    sig = sigma_h(R, best)
    z = stats.norm.ppf(0.9)
    inside = float(np.mean(np.abs(y[n_dev:] - hold[best]) <= z * sig))
    P_full = {k: fit_params(k, y) for k in SPEC}
    fut = {k: forecast(k, y, P_full[k], H) for k in SPEC}
    fit = SPEC[best]["run"](y, P_full[best], M, 1)[0]
    burn = M if SPEC[best]["seasonal"] else 1
    res = (y - fit)[burn:]
    lb_q = len(res) * (len(res) + 2) * np.sum(acf(res, 12) ** 2 / (len(res) - np.arange(1, 13)))
    df_lb = max(12 - len(P_full[best]), 1)
    return dict(key=key, cfg=cfg, y=y, dates=dates, n=n, n_dev=n_dev, R=R, table=table,
                best=best, second=second, hold=hold, hold_tab=hold_tab, sig=sig,
                coverage=inside, P_full=P_full, fut=fut, res=res,
                lb=(lb_q, float(stats.chi2.sf(lb_q, df_lb))),
                jb=float(stats.jarque_bera(res).pvalue), desc=describe(y, dates),
                dm=dm_table(R, best), win=win_rate(R, best),
                boot=bootstrap_ratio(R, best, [b for b in BASELINES] + [second]),
                horizon=R.groupby(["method", "h"])["se"].mean().pipe(np.sqrt).unstack(0))


def set_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 7.5, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_data(r, path):
    y, d = r["y"], r["dates"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
    ax = axes[0, 0]
    ax.plot(d, y, color=GRAY, lw=1)
    ax.plot(d, pd.Series(y).rolling(12, center=True).mean(), color=BLUE, lw=2)
    ax.set_title("Ряд і ковзне середнє (12 міс.)")
    prof = pd.Series(y).groupby(d.dt.month.to_numpy()).agg(["mean", "std"])
    ax = axes[0, 1]
    ax.bar(prof.index, prof["mean"] - y.mean(), color=BLUE, width=0.6)
    ax.errorbar(prof.index, prof["mean"] - y.mean(), prof["std"] / np.sqrt(len(y) / 12), fmt="none", ecolor=INK2, lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_title("Сезонний профіль")
    ax = axes[1, 0]
    a = acf(y, 36)
    ax.bar(range(1, 37), a, color=BLUE, width=0.6)
    ax.axhline(1.96 / np.sqrt(len(y)), color=AXIS, lw=0.8)
    ax.axhline(-1.96 / np.sqrt(len(y)), color=AXIS, lw=0.8)
    ax.set_title("Автокореляція (ACF)")
    ax = axes[1, 1]
    ax.hist(y, bins=20, color=BLUE, edgecolor="white")
    ax.set_title("Розподіл значень")
    save(fig, path)


def plot_compare(r, path):
    t, R = r["table"], r["R"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained")
    ax = axes[0]
    t = t.sort_values("RMSE")
    col = [ORANGE if m == r["best"] else (GRAY if m in BASELINES else BLUE) for m in t.index]
    ax.barh(range(len(t)), t["RMSE"], color=col, height=0.62, edgecolor="white", linewidth=1.5)
    ax.set_yticks(range(len(t)), t.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(t["RMSE"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, t["RMSE"].max() * 1.18)
    ax.set_title("RMSE, rolling-origin (h = 1…12)")
    ax = axes[1]
    hz = r["horizon"]
    for m, c, ls in ((r["best"], ORANGE, "-"), (r["second"], BLUE, "-"), ("SNaive", GREEN, "--"),
                     ("LSM", VIOLET, "--"), ("Naive", GRAY, "--")):
        ax.plot(hz.index, hz[m], color=c, lw=1.8, ls=ls, marker="o", ms=3, label=m)
    ax.set_xticks(range(1, H + 1))
    ax.set_xlabel("Горизонт, міс.")
    ax.set_title("RMSE за горизонтом")
    ax.legend(loc="lower right", ncol=1)
    handles = [Line2D([], [], color=ORANGE, lw=6, label="найкращий"), Line2D([], [], color=BLUE, lw=6, label="рекурентні"),
               Line2D([], [], color=GRAY, lw=6, label="еталони")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    save(fig, path)


def plot_holdout(r, path):
    y, d, n_dev = r["y"], r["dates"], r["n_dev"]
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    lo = max(n_dev - 36, 0)
    ax.plot(d[lo:], y[lo:], color=INK, lw=2, marker="o", ms=3, label="Факт")
    x = d[n_dev - 1:].reset_index(drop=True)
    for m, c, ls, mk in ((r["best"], ORANGE, "-", "o"), (r["second"], BLUE, "-", "s"),
                         ("SNaive", GREEN, "--", "^"), ("LSM", VIOLET, "--", "D")):
        ax.plot(x, np.r_[y[n_dev - 1], r["hold"][m]], color=c, lw=1.6, ls=ls, marker=mk, ms=3.5, label=m)
    z = 1.2816 * r["sig"]
    ax.fill_between(x[1:], r["hold"][r["best"]] - z, r["hold"][r["best"]] + z, color=ORANGE, alpha=0.12, lw=0,
                    label="80% інтервал найкращого")
    ax.axvline(d[n_dev - 1], color=AXIS, lw=0.8)
    ax.set_ylabel(r["cfg"]["title"])
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="outside lower center")
    save(fig, path)


def plot_final(r, path, ax=None):
    y, d = r["y"], r["dates"]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    fut_d = pd.date_range(d.iloc[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
    lo = max(len(y) - 48, 0)
    ax.plot(d[lo:], y[lo:], color=INK, lw=2, label="Факт")
    xs = [d.iloc[-1]] + list(fut_d)
    ax.plot(xs, np.r_[y[-1], r["fut"][r["best"]]], color=ORANGE, lw=2, marker="o", ms=3.5, label=r["best"])
    ax.plot(xs, np.r_[y[-1], r["fut"][r["second"]]], color=BLUE, lw=1.6, marker="s", ms=3, label=r["second"])
    z = 1.2816 * r["sig"]
    ax.fill_between(fut_d, r["fut"][r["best"]] - z, r["fut"][r["best"]] + z, color=ORANGE, alpha=0.12, lw=0)
    ax.axvline(d.iloc[-1], color=AXIS, lw=0.8)
    ax.set_title(f"Прогноз на 12 міс.: {r['best']}")
    ax.legend(loc="best")
    if own:
        ax.set_ylabel(r["cfg"]["title"])
        save(fig, path)


def plot_diag(r, path):
    res = r["res"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
    axes[0, 0].plot(res, color=BLUE, lw=1)
    axes[0, 0].axhline(0, color=AXIS, lw=0.8)
    axes[0, 0].set_title(f"Залишки однокрокового прогнозу ({r['best']})")
    a = acf(res, 24)
    axes[0, 1].bar(range(1, 25), a, color=BLUE, width=0.6)
    for s in (1, -1):
        axes[0, 1].axhline(s * 1.96 / np.sqrt(len(res)), color=AXIS, lw=0.8)
    axes[0, 1].set_title(f"ACF залишків (Ljung–Box p = {r['lb'][1]:.2f})")
    (q, v), _ = stats.probplot(res, dist="norm")[:2], None
    axes[1, 0].scatter(q[0], q[1], s=8, color=BLUE)
    axes[1, 0].plot(q[0], q[0] * res.std() + res.mean(), color=GRAY, lw=1)
    axes[1, 0].set_title(f"Q–Q графік (Jarque–Bera p = {r['jb']:.2f})")
    b = r["boot"]
    ax = axes[1, 1]
    for i, row in b.reset_index(drop=True).iterrows():
        ax.plot([row["CI_low"], row["CI_high"]], [i, i], color=INK2, lw=1.5)
        ax.plot(row["RMSE_ratio"], i, "o", color=ORANGE, ms=5)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_yticks(range(len(b)), b["проти"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("RMSE найкращого / RMSE еталона (95% CI)")
    save(fig, path)


def plot_second(r, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), layout="constrained")
    t = r["table"].sort_values("RMSE")
    col = [ORANGE if m == r["best"] else (GRAY if m in BASELINES else BLUE) for m in t.index]
    axes[0].barh(range(len(t)), t["RMSE"], color=col, height=0.62, edgecolor="white", linewidth=1.5)
    axes[0].set_yticks(range(len(t)), t.index)
    axes[0].invert_yaxis()
    axes[0].grid(axis="y", visible=False)
    for i, v in enumerate(t["RMSE"]):
        axes[0].text(v, i, f" {v:.1f}", va="center", fontsize=6.5, color=INK2)
    axes[0].set_xlim(0, t["RMSE"].max() * 1.18)
    axes[0].set_title("Продажі: RMSE, rolling-origin")
    plot_final(r, None, axes[1])
    save(fig, path)


def self_test():
    rng = np.random.default_rng(SEED)
    y = 50 + rng.normal(size=60)
    np.testing.assert_allclose(run_ses(y, [1.0], M, 3)[0][1:], y[:-1])
    np.testing.assert_allclose(run_ses(y, [1.0], M, 3)[1], y[-1])
    season = np.tile(np.arange(12, dtype=float), 6) + 100
    np.testing.assert_allclose(run_hw(season, [0, 0, 0], M, 12)[1], season[:12], atol=1e-9)
    np.testing.assert_allclose(run_snaive(season, [], M, 5)[1], season[:5])
    t = np.arange(60.0)
    exact = 3 + 0.5 * t / M + 2 * np.sin(2 * np.pi * t / M)
    np.testing.assert_allclose(run_lsm(exact[:48], [], M, 12)[1], exact[48:], atol=1e-8)
    drift = 10 + 2.0 * np.arange(40)
    np.testing.assert_allclose(run_holt(drift, [.5, .5], M, 3)[1], drift[-1] + 2.0 * np.arange(1, 4), atol=1e-6)
    assert dm_test(y[:30], y[:30], 1)[1] == 1.0
    p = fit_params("SES", y)
    assert 0.01 <= p[0] <= 1
    R = rolling(y, 50, 40, 5)
    assert R["h"].max() <= H and R.groupby("method").size().nunique() == 1
    S = bootstrap_ratio(R, "SES", ["SES"], B=50)
    assert abs(S.loc[0, "RMSE_ratio"] - 1) < 1e-12


def main():
    parser = argparse.ArgumentParser(description="МКР, завдання 11: рекурентне згладжування.")
    parser.add_argument("--output", default=str(HERE / "results_mkr"))
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    self_test()
    res = {k: analyse(k, HERE) for k in SERIES}
    a, b = res[MAIN], res["Sales"]
    plot_data(a, out / "01_series_properties.png")
    plot_compare(a, out / "02_model_comparison.png")
    plot_holdout(a, out / "03_holdout_forecast.png")
    plot_final(a, out / "04_final_forecast.png")
    plot_diag(a, out / "05_diagnostics_proof.png")
    plot_second(b, out / "06_second_series.png")

    sheets = {}
    for k, r in res.items():
        sheets[f"{k}_властивості"] = pd.DataFrame([r["desc"]]).round(4)
        sheets[f"{k}_rolling"] = r["table"].round(4).reset_index(names="метод")
        sheets[f"{k}_горизонти"] = r["horizon"].round(4).reset_index()
        sheets[f"{k}_DM"] = r["dm"].round(4)
        sheets[f"{k}_bootstrap"] = r["boot"].round(4)
        sheets[f"{k}_перемоги"] = r["win"].round(2)
        sheets[f"{k}_holdout"] = r["hold_tab"].round(4).reset_index(names="метод")
        sheets[f"{k}_параметри"] = pd.DataFrame(
            [{"метод": m, "параметри": ", ".join(f"{v:.3f}" for v in p)} for m, p in r["P_full"].items()])
        fut_dates = pd.date_range(r["dates"].iloc[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
        sheets[f"{k}_прогноз"] = pd.DataFrame({"date": fut_dates.date, **{m: np.round(f, 3) for m, f in r["fut"].items()},
                                               "нижня80_best": np.round(r["fut"][r["best"]] - 1.2816 * r["sig"], 3),
                                               "верхня80_best": np.round(r["fut"][r["best"]] + 1.2816 * r["sig"], 3)})
    with pd.ExcelWriter(out / "mkr_results.xlsx", engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2, 40)

    lines = ["МОДУЛЬНА КОНТРОЛЬНА РОБОТА, ЗАВДАННЯ 11", "Прогнозування методами рекурентного згладжування", ""]
    for k, r in res.items():
        d = r["desc"]
        lines += [f"РЯД {k}: {r['cfg']['title']}; n = {r['n']} ({r['dates'].iloc[0]:%Y-%m}…{r['dates'].iloc[-1]:%Y-%m}).",
                  f"Розвиток: development {r['n_dev']}, holdout {H}; rolling-origin з n0 = {r['cfg']['n0']}, перенавчання кожні {r['cfg']['refit']} кроків.",
                  "Властивості: " + ", ".join(f"{m} = {v:.3f}" for m, v in d.items()) + ".",
                  f"Найкращий рекурентний метод: {r['best']} (параметри: {', '.join(f'{v:.3f}' for v in r['P_full'][r['best']])}); другий: {r['second']}.",
                  "Rolling-origin (pooled h=1..12):", r["table"].round(3).to_string(), "",
                  "Holdout (останні 12 міс.):", r["hold_tab"].round(3).to_string(),
                  f"Покриття 80% інтервалу на holdout: {100 * r['coverage']:.0f}%.",
                  f"Залишки {r['best']}: Ljung–Box Q = {r['lb'][0]:.2f}, p = {r['lb'][1]:.3f}; Jarque–Bera p = {r['jb']:.3f}.",
                  "Тест Діболда–Маріано (найкращий проти інших):", r["dm"].round(4).to_string(index=False),
                  "Блоковий bootstrap відношення RMSE:", r["boot"].round(3).to_string(index=False),
                  "Частка origin (повний горизонт 12), де найкращий метод має менший MSE:", r["win"].round(1).to_string(index=False), ""]
    lines += ["ОБМЕЖЕННЯ:", "Параметри оцінюються мінімізацією SSE однокрокових похибок; початкові стани евристичні.",
              "Holdout містить лише 12 точок, тож його оцінки грубі; основний доказ — rolling-origin.",
              "Інтервали прогнозу побудовано за емпіричними похибками rolling-origin без припущень про нормальність.",
              "p-значення Діболда–Маріано для перекривних origin наближені.", "",
              "ВЕРИФІКАЦІЯ:", "Програмні тести (self_test) пройдено."]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, np.linalg.LinAlgError) as error:
        raise SystemExit(f"Помилка: {error}") from error
