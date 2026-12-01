import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

SEED = 42
HERE = Path(__file__).resolve().parent
COUNTRY = "Україна"
C_IND, C_REG, C_CAT, C_BRK, C_LOC = (
    "Показник", "Територіальний розріз", "Категорія розрізу", "Розріз",
    "Тип місцевості",
)
INDICATORS = {
    "Кількість закладів дошкільної освіти": "ЗДО",
    "Кількість закладів загальної середньої освіти": "ЗЗСО",
    "Кількість закладів професійної (професійно-технічної) освіти": "ПТО",
    "Кількість закладів фахової передвищої освіти": "ЗФПО",
    "Кількість закладів вищої освіти": "ЗВО",
}
MERGE = {"ЗДО": "ЗДО", "ЗЗСО": "ЗЗСО", "ПТО": "ПТО",
         "ЗВО": "ЗВО+ЗФПО", "ЗФПО": "ЗВО+ЗФПО"}
GROUPS = ["ЗДО", "ЗЗСО", "ПТО", "ЗВО+ЗФПО"]
GROUP_NAMES = {
    "ЗДО": "заклади дошкільної освіти",
    "ЗЗСО": "заклади загальної середньої освіти",
    "ПТО": "професійно-технічні заклади",
    "ЗВО+ЗФПО": "вища та фахова передвища освіта",
}
MIN_TRAIN = 3
NONADD = ("ses", "ets", "gdrift")
LEVEL_SHORT = ["Країна", "Області", "Області×типи"]
FAMILY = {
    "BASE": "BASE", "BU": "BU", "TD-AHP": "TD", "TD-PHA": "TD",
    "TD-FP": "TD", "MO-AHP": "MO", "MO-PHA": "MO", "OLS": "REC",
    "WLS-struct": "REC", "WLS-var": "REC", "MinT-shrink": "REC",
}
FAM_NAME = {"REC": "Reconciliation", "BU": "Bottom-up", "TD": "Top-down",
            "MO": "Middle-out", "BASE": "Базові (неузгоджені)"}
BASE_LABEL = {
    "naive": "наївний", "drift": "дрейф", "gdrift": "геометричний дрейф",
    "ols": "лінійний тренд МНК", "ses": "SES", "ets": "Holt із загасанням",
}

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL = {"REC": "#2a78d6", "BU": "#eb6834", "TD": "#1baf7a", "MO": "#6250d6",
       "BASE": MUTED}
MARK = {"REC": "o", "BU": "s", "TD": "^", "MO": "D", "BASE": "x"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
       "#0d366b"]
DIV = ["#256abf", "#6da7ec", "#b7d3f6", "#f0efec", "#f6c9c8", "#ee8d8c",
       "#e34948"]


@dataclass
class Panel:
    years: list
    regions: list
    data: np.ndarray
    comp: dict
    national: dict
    empty: list
    log: pd.DataFrame
    mismatch_before: int
    mismatch_after: int


@dataclass
class Hierarchy:
    name: str
    nodes: list
    level: np.ndarray
    parent: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    bottom: np.ndarray
    years: list
    level_names: list


def fmt_int(value, _=None):
    return f"{value:,.0f}".replace(",", " ")


def load_dataset(path):
    raw = pd.read_excel(path, engine="openpyxl")
    missing = {C_IND, C_REG, C_CAT, C_BRK, C_LOC} - set(raw.columns)
    if missing:
        raise ValueError(f"У файлі немає колонок: {sorted(missing)}")
    years = sorted(int(c) for c in raw.columns if str(c).strip().isdigit())
    if len(years) < 5:
        raise ValueError("Потрібно щонайменше 5 річних спостережень.")
    raw = raw.rename(columns={c: int(c) for c in raw.columns
                              if str(c).strip().isdigit()})
    for year in years:
        raw[year] = pd.to_numeric(raw[year], errors="coerce")
    return raw, years


def select_totals(raw, years):
    mask = ((raw[C_CAT] == "Загалом") & (raw[C_BRK] == "Загалом")
            & raw[C_LOC].isin(["Загалом", "Не застосовується"]))
    out = {}
    for name, short in INDICATORS.items():
        sub = raw[mask & (raw[C_IND] == name)]
        if sub.empty or sub[C_REG].duplicated().any():
            raise ValueError(f"Некоректні ряди для показника: {name}")
        out[short] = sub.set_index(C_REG)[years]
    return out


def largest_remainder(total, weights):
    weights = np.asarray(weights, float)
    weights = (weights / weights.sum() if weights.sum() > 0
               else np.full(len(weights), 1.0 / len(weights)))
    raw = total * weights
    base = np.floor(raw).astype(int)
    extra = int(total) - int(base.sum())
    base[np.argsort(-(raw - base), kind="stable")[:max(extra, 0)]] += 1
    return base


def last_known(row, t):
    before, after = row[:t][~np.isnan(row[:t])], row[t + 1:][~np.isnan(row[t + 1:])]
    return before[-1] if before.size else (after[0] if after.size else 0.0)


def restore_confidential(M, national, label, regions, years, log):
    out = M.copy()
    present = ~np.isnan(M).all(axis=1)
    for t, year in enumerate(years):
        miss = np.flatnonzero(np.isnan(M[:, t]) & present)
        if miss.size == 0:
            continue
        if np.isnan(national[t]):
            values, why = np.zeros(miss.size, int), "тип закладів ще не виділявся"
        else:
            residual = max(national[t] - np.nansum(M[:, t]), 0)
            weights = [last_known(M[i], t) for i in miss]
            values = largest_remainder(int(round(residual)), weights)
            why = "конфіденційно: залишок до підсумку України"
        out[miss, t] = values
        log.extend({"тип": label, "область": regions[i], "рік": year,
                    "відновлено": int(v), "причина": why}
                   for i, v in zip(miss, values))
    out[~present] = 0.0
    return out


def build_panel(totals, years):
    names = [r for r in totals["ЗДО"].index if r != COUNTRY]
    log, comp, national, before, after = [], {}, {}, 0, 0
    for short, frame in totals.items():
        M = frame.reindex(names).to_numpy(float)
        nat = frame.loc[COUNTRY].to_numpy(float)
        known = ~np.isnan(nat)
        before += int((np.abs(np.nansum(M, axis=0) - nat)[known] > 0).sum())
        comp[short] = restore_confidential(M, nat, short, names, years, log)
        after += int((np.abs(comp[short].sum(axis=0) - nat)[known] > 0).sum())
        national[short] = nat
    empty = [r for r in names if all(
        frame.loc[r].isna().all() for frame in totals.values())]
    data = np.zeros((len(GROUPS), len(names), len(years)))
    for short, M in comp.items():
        data[GROUPS.index(MERGE[short])] += M
    order = [i for i in np.argsort(-data[:, :, -1].sum(axis=0), kind="stable")
             if names[i] not in empty]
    return Panel(years, [names[i] for i in order], data[:, order, :],
                 {k: v[order] for k, v in comp.items()}, national, empty,
                 pd.DataFrame(log, columns=["тип", "область", "рік", "відновлено", "причина"]),
                 before, after)


def describe_panel(raw, p):
    nat = {g: p.data[i].sum(axis=0) for i, g in enumerate(GROUPS)}
    total = p.data.sum(axis=(0, 1))
    table = pd.DataFrame(nat, index=p.years).T
    table.loc["Усього"] = total
    table["CAGR, %"] = 100 * ((table[p.years[-1]] / table[p.years[0]])
                              ** (1 / (len(p.years) - 1)) - 1)
    yoy = 100 * (total[1:] / total[:-1] - 1)
    reg = p.data.sum(axis=0)
    drop = 100 * (reg[:, 3] / reg[:, 2] - 1)
    worst = np.argsort(drop)[:4]
    lines = [
        f"Вихідна таблиця: {len(raw)} рядків × {raw.shape[1]} колонок; "
        f"показників: {raw[C_IND].nunique()}; територій: {raw[C_REG].nunique()}.",
        f"Роки: {p.years[0]}–{p.years[-1]} ({len(p.years)} спостережень на ряд).",
        "Відібрано 5 показників «Кількість закладів ...» "
        "(Категорія = Розріз = Загалом).",
        f"Території без жодних даних (виключено): {', '.join(p.empty)}.",
        f"Відновлено пропущених комірок: {len(p.log)} "
        f"(конфіденційні — {int((p.log['причина'].str.startswith('конф')).sum())}, "
        f"тип ще не існував — {int((p.log['причина'].str.startswith('тип')).sum())}).",
        f"Розбіжностей «сума областей ≠ Україна»: до обробки {p.mismatch_before}, "
        f"після {p.mismatch_after}.",
        "Річна зміна загальної кількості закладів, %: "
        + ", ".join(f"{y}: {v:+.1f}" for y, v in zip(p.years[1:], yoy)) + ".",
        "Найбільше падіння 2021→2022: "
        + "; ".join(f"{p.regions[i]} {drop[i]:+.0f}%" for i in worst) + ".",
        "Структурні зміни (війна, реформа ЗФПО) роблять ряди нестаціонарними.",
    ]
    return lines, table


def build_hierarchy(data, regions, years, kind):
    G, R, _ = data.shape
    if kind == "H2":
        B = data.sum(axis=0)
        nodes = [COUNTRY] + list(regions)
        level = [0] + [1] * R
        parent = [-1] + [0] * R
        S = np.vstack([np.ones((1, R)), np.eye(R)])
        names = ["Україна", "Область"]
    else:
        B = data.transpose(1, 0, 2).reshape(R * G, -1)
        nodes = ([COUNTRY] + list(regions)
                 + [f"{r} | {g}" for r in regions for g in GROUPS])
        level = [0] + [1] * R + [2] * (R * G)
        parent = [-1] + [0] * R + [1 + i for i in range(R) for _ in range(G)]
        S = np.vstack([np.ones((1, R * G)), np.kron(np.eye(R), np.ones((1, G))),
                       np.eye(R * G)])
        names = ["Україна", "Область", "Область × тип закладу"]
    level = np.array(level)
    return Hierarchy(kind, nodes, level, np.array(parent), S, S @ B,
                     np.flatnonzero(level == level.max()), list(years), names)


def m_naive(y, H):
    return np.repeat(y[-1], H), np.r_[np.nan, y[:-1]]


def m_drift(y, H):
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + slope * np.arange(1, H + 1), np.r_[np.nan, y[:-1] + slope]


def m_gdrift(y, H):
    g = (y[-1] / y[0]) ** (1 / (len(y) - 1)) if y[0] > 0 else 1.0
    return y[-1] * g ** np.arange(1, H + 1), np.r_[np.nan, y[:-1] * g]


def m_ols(y, H):
    t = np.arange(len(y))
    slope, icpt = np.polyfit(t, y, 1)
    return icpt + slope * np.arange(len(y), len(y) + H), icpt + slope * t


def smoothing(y, H, trend):
    alpha = np.linspace(0.1, 1.0, 10)
    beta = np.array([0.05, 0.1, 0.2, 0.4, 0.7, 1.0]) if trend else np.zeros(1)
    phi = np.array([0.8, 0.9, 0.95, 0.98]) if trend else np.zeros(1)
    A, B, P = (g.ravel() for g in np.meshgrid(alpha, beta, phi, indexing="ij"))
    level = np.full(A.shape, y[0], float)
    slope = np.full(A.shape, y[1] - y[0] if trend else 0.0)
    fits, sse = [np.full(A.shape, np.nan)], np.zeros(A.shape)
    for t in range(1, len(y)):
        fit = level + P * slope
        err = y[t] - fit
        fits.append(fit)
        sse += err ** 2
        level = fit + A * err
        slope = P * slope + A * B * err
    k = int(np.argmin(sse))
    damp = np.cumsum(P[k] ** np.arange(1, H + 1))
    return level[k] + damp * slope[k], np.array(fits)[:, k]


MODELS = {
    "naive": m_naive, "drift": m_drift, "gdrift": m_gdrift, "ols": m_ols,
    "ses": lambda y, H: smoothing(y, H, False),
    "ets": lambda y, H: smoothing(y, H, True),
}


def base_forecasts(Y, model, H):
    F, R = np.empty((len(Y), H)), np.empty((len(Y), Y.shape[1] - 1))
    for i, y in enumerate(Y):
        forecast, fitted = MODELS[model](y, H)
        F[i], R[i] = np.maximum(forecast, 0.0), y[1:] - fitted[1:]
    return F, R


def normalize_siblings(hr, p):
    p = p.copy()
    for par in np.unique(hr.parent[1:]):
        kids = np.flatnonzero(hr.parent == par)
        total = p[kids].sum()
        p[kids] = p[kids] / total if total > 0 else 1.0 / len(kids)
    return p


def hist_props(hr, Ytr, kind):
    p = np.ones(len(hr.nodes))
    for i in range(1, len(p)):
        par = hr.parent[i]
        if kind == "AHP":
            p[i] = np.divide(Ytr[i], Ytr[par], out=np.zeros(Ytr.shape[1]),
                             where=Ytr[par] > 0).mean()
        else:
            p[i] = Ytr[i].mean() / Ytr[par].mean() if Ytr[par].mean() > 0 else 0
    return normalize_siblings(hr, p)


def forecast_props(hr, F):
    P = np.ones_like(F)
    for par in np.unique(hr.parent[1:]):
        kids = np.flatnonzero(hr.parent == par)
        total = F[kids].sum(axis=0)
        P[kids] = np.where(total > 0, F[kids] / np.where(total > 0, total, 1),
                           1.0 / len(kids))
    return P


def project(hr, F, P, mid):
    B = np.empty((len(hr.bottom), F.shape[1]))
    for k, node in enumerate(hr.bottom):
        share = np.ones(F.shape[1])
        while hr.level[node] > mid:
            share, node = share * P[node], hr.parent[node]
        B[k] = share * F[node]
    return hr.S @ B


def reconcile(hr, F, W, clip=True):
    WiS = hr.S / W[:, None] if W.ndim == 1 else np.linalg.solve(W, hr.S)
    G = np.linalg.solve(hr.S.T @ WiS, WiS.T)
    B = G @ F
    return hr.S @ (np.maximum(B, 0.0) if clip else B)


def shrink_cov(R, floor=1.0):
    n, T = R.shape
    W = R @ R.T / T
    d = np.maximum(np.diag(W), floor)
    np.fill_diagonal(W, d)
    Z = R / np.sqrt(d)[:, None]
    r = Z @ Z.T / T
    var_r = np.maximum(T / (T - 1) ** 3 * ((Z ** 2) @ (Z ** 2).T - T * r ** 2), 0)
    off = ~np.eye(n, dtype=bool)
    denom = float((r[off] ** 2).sum())
    lam = float(np.clip(var_r[off].sum() / denom, 0, 1)) if denom > 0 else 1.0
    Wsh = lam * np.diag(d) + (1 - lam) * W
    return Wsh + 1e-9 * np.trace(Wsh) / n * np.eye(n), lam


def hierarchical_forecasts(hr, Ytr, F, R):
    H, L = F.shape[1], int(hr.level.max())
    tile = lambda p: np.tile(p[:, None], (1, H))
    ahp, pha = hist_props(hr, Ytr, "AHP"), hist_props(hr, Ytr, "PHA")
    out = {"BASE": F, "BU": project(hr, F, tile(ahp), L),
           "TD-AHP": project(hr, F, tile(ahp), 0),
           "TD-PHA": project(hr, F, tile(pha), 0),
           "TD-FP": project(hr, F, forecast_props(hr, F), 0)}
    if L >= 2:
        out["MO-AHP"] = project(hr, F, tile(ahp), 1)
        out["MO-PHA"] = project(hr, F, tile(pha), 1)
    W_mint, lam = shrink_cov(R)
    out["OLS"] = reconcile(hr, F, np.ones(len(hr.nodes)))
    out["WLS-struct"] = reconcile(hr, F, hr.S.sum(axis=1))
    out["WLS-var"] = reconcile(hr, F, np.maximum((R ** 2).mean(axis=1), 1.0))
    out["MinT-shrink"] = reconcile(hr, F, W_mint)
    return out, lam


def run_cv(hr):
    T, n, frames, lams = hr.Y.shape[1], len(hr.nodes), [], []
    for model in MODELS:
        for n_tr in range(MIN_TRAIN, T):
            Ytr, H = hr.Y[:, :n_tr], T - n_tr
            F, R = base_forecasts(Ytr, model, H)
            outs, lam = hierarchical_forecasts(hr, Ytr, F, R)
            lams.append({"base": model, "origin": hr.years[n_tr - 1], "lambda": lam})
            scale = np.maximum(np.abs(np.diff(Ytr, axis=1)).mean(axis=1), 1.0)
            actual = hr.Y[:, n_tr:]
            for method, Fm in outs.items():
                frames.append(pd.DataFrame({
                    "base": model, "method": method, "origin": hr.years[n_tr - 1],
                    "h": np.tile(np.arange(1, H + 1), n),
                    "node": np.repeat(np.arange(n), H),
                    "err": (actual - Fm).ravel(), "actual": actual.ravel(),
                    "scale": np.repeat(scale, H)}))
    cv = pd.concat(frames, ignore_index=True)
    cv["level"] = hr.level[cv["node"].to_numpy()]
    cv["ae"] = cv["err"].abs()
    cv["sae"] = cv["ae"] / cv["scale"]
    cv["se"] = cv["err"] ** 2
    return cv, pd.DataFrame(lams)


def level_metrics(cv, keys=("base", "method", "level")):
    g = cv.groupby(list(keys), sort=False).agg(
        MASE=("sae", "mean"), MAE=("ae", "mean"), MSE=("se", "mean"),
        abs_err=("ae", "sum"), actual=("actual", "sum")).reset_index()
    g["RMSE"] = np.sqrt(g["MSE"])
    g["wMAPE"] = 100 * g["abs_err"] / g["actual"].where(g["actual"] > 0)
    return g.drop(columns=["MSE", "abs_err", "actual"])


def best_by_family(scores, order=("REC", "BU", "TD", "MO")):
    out = {}
    for fam in order:
        cand = [m for m in scores.index if FAMILY[m] == fam]
        if cand:
            out[fam] = min(cand, key=lambda m: scores[m])
    return out


def forecast_all(hr, model, n_tr, H):
    F, R = base_forecasts(hr.Y[:, :n_tr], model, H)
    return hierarchical_forecasts(hr, hr.Y[:, :n_tr], F, R)[0]


def incoherence(hr, F):
    return float(np.abs(F - hr.S @ F[hr.bottom]).max())


def set_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 7.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "lines.solid_capstyle": "round",
    })


def save_fig(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fam_legend(fig, fam_best, extra=(), ncol=4):
    handles = [Line2D([], [], color=COL[f], marker=MARK[f], lw=1.6, ms=4,
                      label=f"{FAM_NAME[f]}: {m}") for f, m in fam_best.items()]
    fig.legend(handles=handles + list(extra), loc="outside lower center", ncol=ncol)


def line_key(label, color=INK, marker="o", ls="-"):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=1.8, ms=4, label=label)


def plot_national_types(p, path):
    yrs, nat = p.years, {k: v.sum(axis=0) for k, v in p.comp.items()}
    titles = {"ЗДО": "ЗДО — дошкільна освіта", "ЗЗСО": "ЗЗСО — загальна середня освіта",
              "ПТО": "ПТО — професійно-технічна освіта"}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), layout="constrained")
    for ax, key in zip(axes.flat, titles):
        ax.plot(yrs, nat[key], color=COL["REC"], lw=1.8, marker="o", ms=3.5)
        ax.set_title(titles[key])
        ax.annotate(fmt_int(nat[key][-1]), (yrs[-1], nat[key][-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7, color=INK2)
    ax = axes[1, 1]
    for key, color, mk in (("ЗВО", COL["BU"], "s"), ("ЗФПО", COL["MO"], "D")):
        ax.plot(yrs, nat[key], color=color, lw=1.8, marker=mk, ms=3.5, label=key)
    ax.plot(yrs, nat["ЗВО"] + nat["ЗФПО"], color=INK, lw=1.8, marker="o", ms=3.5,
            label="ЗВО + ЗФПО")
    ax.set_title("Реформа 2019 р.: ЗВО → ЗФПО")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.45), fontsize=7)
    for ax in axes.flat:
        ax.set_xticks(yrs)
        ax.margins(x=0.12)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    save_fig(fig, path)


def heatmap(ax, fig, data, cmap, vmin=None, vmax=None, label=""):
    im = ax.imshow(data, aspect="auto", vmin=vmin, vmax=vmax,
                   cmap=LinearSegmentedColormap.from_list("c", cmap))
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02).set_label(label, fontsize=7)


def plot_region_heatmaps(p, path):
    tot = p.data.sum(axis=0)
    yoy = 100 * (tot[:, 1:] / tot[:, :-1] - 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 6.2), layout="constrained",
                             gridspec_kw={"width_ratios": [6, 5]})
    heatmap(axes[0], fig, tot, SEQ, label="закладів, од.")
    heatmap(axes[1], fig, yoy, DIV, -25, 25, "%, шкала ±25")
    axes[0].set_xticks(range(len(p.years)), p.years)
    axes[0].set_yticks(range(len(p.regions)), p.regions, fontsize=6.5)
    axes[1].set_xticks(range(yoy.shape[1]), p.years[1:])
    axes[1].set_yticks(range(len(p.regions)), [""] * len(p.regions))
    axes[0].set_title("Усього закладів за областями")
    axes[1].set_title("Річна зміна, %")
    save_fig(fig, path)


def plot_cv(r, path):
    hr, lm, cv, base = r["hr"], r["lm"], r["cv"], r["base"]
    sub, n_lv = lm[lm["base"] == base], len(hr.level_names)
    shape, size = ((2, 2), (7.0, 5.9)) if n_lv == 3 else ((1, 3), (7.0, 3.1))
    fig, axes = plt.subplots(*shape, figsize=size, layout="constrained")
    axes = axes.ravel()
    for lv in range(n_lv):
        d = sub[sub["level"] == lv].sort_values("MASE")
        y = np.arange(len(d))
        axes[lv].barh(y, d["MASE"], height=0.62, edgecolor="white", linewidth=1.5,
                      color=[COL[FAMILY[m]] for m in d["method"]])
        axes[lv].set_yticks(y, d["method"])
        axes[lv].invert_yaxis()
        axes[lv].grid(axis="y", visible=False)
        for yi, v in zip(y, d["MASE"]):
            axes[lv].text(v, yi, f" {v:.2f}", va="center", fontsize=6.5, color=INK2)
        axes[lv].set_xlim(0, d["MASE"].max() * 1.2)
        axes[lv].set_title(f"{hr.level_names[lv]}: MASE")
    hz = (cv[cv["base"] == base].groupby(["method", "level", "h"])["sae"].mean()
          .groupby(["method", "h"]).mean())
    ax = axes[n_lv]
    for fam, m in r["fam"].items():
        ax.plot(hz[m].index, hz[m].values, color=COL[fam], marker=MARK[fam], lw=1.6, ms=4)
    ax.set_xticks(sorted(cv["h"].unique()))
    ax.set_xlabel("Горизонт, років")
    ax.set_title("MASE за горизонтом")
    fam_legend(fig, r["fam"], [line_key("Базові (BASE)", COL["BASE"], "x")], ncol=3)
    save_fig(fig, path)


def plot_country(r, path):
    hr, fam_best = r["hr"], r["fam"]
    yrs, y = hr.years, hr.Y[0] / 1000
    n_hold, H = r["hold"]["BU"].shape[1], r["final"]["BU"].shape[1]
    fut = [yrs[-1] + k for k in range(1, H + 1)]
    k0 = len(yrs) - n_hold - 1
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), layout="constrained")
    panels = ((axes[0], r["hold"], k0, yrs[k0 + 1:], f"Holdout: тест {yrs[k0 + 1]}–{yrs[-1]}"),
              (axes[1], r["final"], len(yrs) - 1, fut, f"Прогноз {fut[0]}–{fut[-1]}"))
    for ax, F, k, xs, title in panels:
        lo = max(k - 2, 0)
        ax.plot(yrs[lo:], y[lo:], color=INK, lw=2, marker="o", ms=3.5)
        ax.axvline(yrs[k], color=AXIS, lw=0.8)
        for fam, m in [("BASE", "BASE")] + list(fam_best.items()):
            ax.plot([yrs[k]] + list(xs), [y[k]] + list(F[m][0] / 1000), color=COL[fam],
                    marker=MARK[fam], lw=1.6, ms=4, ls="--" if fam == "BASE" else "-")
        ax.set_title(title)
        ax.set_xticks(sorted(set(yrs[lo:]) | set(xs)))
    axes[0].set_ylabel("Закладів освіти, тис.")
    fam_legend(fig, fam_best, [line_key("Факт"), line_key(
        f"Базові ({BASE_LABEL[r['base']]})", COL["BASE"], "x", "--")], ncol=3)
    save_fig(fig, path)


def plot_regions_holdout(r, path):
    hr, hold, yrs = r["hr"], r["hold"], r["hr"].years
    R, n_hold = int((hr.level == 1).sum()), hold["BU"].shape[1]
    change = np.abs(hr.Y[1:1 + R, -1] / hr.Y[1:1 + R, 2] - 1)
    chosen = list(range(3)) + [i for i in np.argsort(-change) if i >= 3][:3]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.3), layout="constrained")
    k = len(yrs) - n_hold - 1
    for ax, i in zip(axes.flat, chosen):
        node, y = 1 + i, hr.Y[1 + i]
        ax.plot(yrs, y, color=INK, lw=2, marker="o", ms=3)
        ax.axvline(yrs[k], color=AXIS, lw=0.8)
        for fam, m in r["fam"].items():
            ax.plot(yrs[k:], [y[k]] + list(hold[m][node]), color=COL[fam],
                    marker=MARK[fam], lw=1.5, ms=3.5)
        ax.set_title(hr.nodes[node])
        ax.set_xticks(yrs)
        ax.tick_params(axis="x", labelsize=6, rotation=45)
    fam_legend(fig, r["fam"], [line_key("Факт")], ncol=3)
    save_fig(fig, path)


def plot_regions_grid(r, path):
    hr, F, yrs = r["hr"], r["final"][r["best"]], r["hr"].years
    R, cols = int((hr.level == 1).sum()), 5
    fut = [yrs[-1] + k for k in range(1, F.shape[1] + 1)]
    fig, axes = plt.subplots(math.ceil(R / cols), cols, figsize=(7.0, 8.3),
                             layout="constrained", sharex=True)
    for ax in axes.flat[R:]:
        ax.axis("off")
    for ax, node in zip(axes.flat, range(1, R + 1)):
        ax.plot(yrs, hr.Y[node], color=INK, lw=1.3)
        ax.plot([yrs[-1]] + fut, [hr.Y[node, -1]] + list(F[node]), color=COL["REC"],
                lw=1.5, marker="o", ms=2)
        ax.axvspan(yrs[-1], fut[-1], color=COL["REC"], alpha=0.08, lw=0)
        change = 100 * (F[node, -1] / hr.Y[node, -1] - 1) if hr.Y[node, -1] else 0
        ax.set_title(f"{hr.nodes[node]}  {change:+.0f}%".replace("-0%", "0%").replace("+0%", "0%"),
                     fontsize=6.2)
        ax.tick_params(labelsize=5.5)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    axes.flat[0].set_xticks([yrs[0], yrs[-1], fut[-1]])
    fig.suptitle(f"Прогноз {fut[0]}–{fut[-1]}: {r['best']} (база: {BASE_LABEL[r['base']]}); "
                 f"у заголовках — зміна {fut[-1]} до {yrs[-1]}", fontsize=8.5,
                 fontweight="bold", x=0.01, ha="left")
    save_fig(fig, path)


def plot_error_heatmaps(r, path):
    hr, cv = r["hr"], r["cv"]
    methods = [m for m in FAMILY if m != "BASE" and m in set(cv["method"])]
    sub = cv[(cv["base"] == r["base"]) & (cv["level"] == 1)]
    mase = sub.groupby(["node", "method"])["sae"].mean().unstack()[methods]
    gain = 100 * (mase.div(mase["BU"], axis=0) - 1)
    labels = [hr.nodes[i] for i in mase.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 6.2), layout="constrained")
    heatmap(axes[0], fig, mase.to_numpy(), SEQ, 0, float(np.percentile(mase, 90)),
            "MASE (шкала до 90-го перцентиля)")
    heatmap(axes[1], fig, gain.to_numpy(), DIV, -60, 60, "% відносно BU")
    for ax, title in zip(axes, ("MASE за областями", "Зміна MASE відносно BU, %")):
        ax.set_xticks(range(len(methods)), methods, rotation=60, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [""] * len(labels),
                      fontsize=6.5)
        ax.set_title(title)
    save_fig(fig, path)


def frame_nodes(hr, level, F, fut):
    idx = np.flatnonzero(hr.level == level)
    hist, pred = pd.DataFrame(hr.Y[idx], columns=hr.years), pd.DataFrame(F[idx], columns=fut).round(1)
    out = pd.concat([pd.DataFrame({hr.level_names[level]: [hr.nodes[i] for i in idx]}),
                     hist, pred], axis=1)
    out["Зміна, %"] = (100 * (pred[fut[-1]] / hist[hr.years[-1]].where(
        hist[hr.years[-1]] > 0) - 1)).round(1)
    return out


def method_table(hr, F_by_method, years):
    return pd.DataFrame([{"ієрархія": hr.name, "метод": m, **{
        y: round(F[0, k], 1) for k, y in enumerate(years)}} for m, F in F_by_method.items()])


def save_excel(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 42)


def level_table(r):
    hr, lm = r["hr"], r["lm"][r["lm"]["base"] == r["base"]]
    cols = {}
    for lv in range(len(hr.level_names)):
        d = lm[lm["level"] == lv].set_index("method")
        cols[f"{LEVEL_SHORT[lv]} MASE"] = d["MASE"]
        if lv < 2:
            cols[f"{LEVEL_SHORT[lv]} RMSE"] = d["RMSE"]
            cols[f"{LEVEL_SHORT[lv]} wMAPE%"] = d["wMAPE"]
    tab = pd.DataFrame(cols)
    tab["Середній MASE"] = r["scores"]
    node = (r["cv"][r["cv"]["base"] == r["base"]].groupby(["method", "node"])["sae"]
            .mean().unstack(0))
    tab["Краще за BU,%"] = [np.nan if m in ("BU", "BASE") else
                            100 * (node[m] < node["BU"]).mean() for m in tab.index]
    return tab.sort_values("Середній MASE")


def pick_main(sc):
    pool = sc[sc["base"].isin(NONADD)].sort_values(["score", "base", "method"])
    return str(pool.iloc[0]["base"]), str(pool.iloc[0]["method"])


def coherence_gap(hr, horizon):
    out = {}
    for model in MODELS:
        F = base_forecasts(hr.Y, model, horizon)[0]
        out[model] = float((100 * np.abs(F[0] - F[hr.bottom].sum(axis=0)) / F[0]).mean())
    return out


def analyse(hr, horizon, n_hold):
    cv, lams = run_cv(hr)
    lm = level_metrics(cv)
    sc = (lm.groupby(["base", "method"], sort=False)["MASE"].mean()
          .rename("score").reset_index())
    base, best = pick_main(sc)
    T = hr.Y.shape[1]
    final = forecast_all(hr, base, T, horizon)
    assert all(incoherence(hr, F) < 1e-6 for m, F in final.items() if m != "BASE")
    scores = sc[sc["base"] == base].set_index("method")["score"]
    return {"hr": hr, "cv": cv, "lm": lm, "sc": sc, "base": base, "best": best,
            "scores": scores, "fam": best_by_family(scores),
            "lam": float(lams["lambda"].mean()), "final": final,
            "hold": forecast_all(hr, base, T - n_hold, n_hold),
            "gap": coherence_gap(hr, horizon)}


def stage(r, title):
    overall = r["sc"].sort_values("score").iloc[0]
    country = r["lm"][(r["lm"]["base"] == r["base"]) & (r["lm"]["level"] == 0)
                      ].set_index("method").loc[r["best"]]
    return [title,
            f"Основна база (найкраща серед неадитивних за tsCV): {BASE_LABEL[r['base']]}.",
            f"Найкращий підхід: {r['best']} — середній MASE {r['scores'][r['best']]:.3f} "
            f"(BU {r['scores']['BU']:.3f}, BASE {r['scores']['BASE']:.3f}).",
            f"Україна, {r['best']}: RMSE {country['RMSE']:.0f}, MAE {country['MAE']:.0f}, "
            f"wMAPE {country['wMAPE']:.2f}%.",
            f"Найкраща пара серед усіх баз: {overall['base']} + {overall['method']} "
            f"(MASE {overall['score']:.3f}).",
            level_table(r).round(2).to_string(na_rep="—")]


def verify_with_hts(hr, F):
    try:
        from types import SimpleNamespace
        from hts.functions import optimal_combination
    except Exception as error:
        return [f"scikit-hts недоступна ({type(error).__name__}): звірку пропущено."]
    forecasts = {name: SimpleNamespace(yhat=F[i]) for i, name in enumerate(hr.nodes)}
    lines = []
    for ours, theirs, weights in (("OLS", "OLS", np.ones(len(hr.nodes))),
                                  ("WLS-struct", "WLSS", hr.S.sum(axis=1))):
        reference = optimal_combination(forecasts, hr.S, theirs, {})
        mine = reconcile(hr, F, weights, clip=False).T
        lines.append(f"{ours} проти scikit-hts ({theirs}): "
                     f"max|Δ| = {np.abs(reference - mine).max():.2e}")
    return lines


def self_test():
    rng = np.random.default_rng(SEED)
    years, regions = list(range(2019, 2025)), [f"R{i}" for i in range(4)]
    data = rng.integers(2, 40, size=(len(GROUPS), 4, 6)).astype(float)
    for kind, n_nodes in (("H2", 5), ("H3", 1 + 4 + 16)):
        hr = build_hierarchy(data, regions, years, kind)
        assert len(hr.nodes) == n_nodes and hr.S.shape == (n_nodes, len(hr.bottom))
        np.testing.assert_allclose(hr.S @ hr.Y[hr.bottom], hr.Y)
        np.testing.assert_allclose(hr.Y[0], data.sum(axis=(0, 1)))
        for kindp in ("AHP", "PHA"):
            p = hist_props(hr, hr.Y[:, :4], kindp)
            for par in np.unique(hr.parent[1:]):
                assert abs(p[hr.parent == par].sum() - 1) < 1e-9
        for model in ("ets", "gdrift"):
            F, R = base_forecasts(hr.Y, model, 3)
            outs, lam = hierarchical_forecasts(hr, hr.Y, F, R)
            assert 0 <= lam <= 1
            for method, Fm in outs.items():
                if method != "BASE":
                    assert incoherence(hr, Fm) < 1e-7 and Fm.min() >= 0, method
        coherent = hr.S @ rng.uniform(1, 9, (len(hr.bottom), 2))
        np.testing.assert_allclose(
            reconcile(hr, coherent, np.ones(len(hr.nodes))), coherent, atol=1e-8)
        growing = hr.S @ np.cumsum(rng.uniform(1, 3, (len(hr.bottom), 6)), axis=1)
        assert incoherence(hr, base_forecasts(growing, "drift", 2)[0]) < 1e-8

    line = 10 + 2.0 * np.arange(6)
    for name in ("drift", "ols"):
        np.testing.assert_allclose(MODELS[name](line, 3)[0], [22, 24, 26])
    geo = 100 * 0.9 ** np.arange(6)
    np.testing.assert_allclose(MODELS["gdrift"](geo, 2)[0], geo[-1] * 0.9 ** np.arange(1, 3))
    for name in ("naive", "ses", "ets", "gdrift"):
        np.testing.assert_allclose(MODELS[name](np.full(6, 7.0), 3)[0], 7.0)

    M = np.array([[10, 12, 14], [5, np.nan, 6], [np.nan] * 3])
    log = []
    out = restore_confidential(M, np.array([15.0, 20, 20]), "T", list("abc"), [1, 2, 3], log)
    np.testing.assert_allclose(out.sum(axis=0), [15, 20, 20])
    assert out[1, 1] == 8 and (out[2] == 0).all() and len(log) == 1
    assert largest_remainder(7, [1, 1, 1]).sum() == 7

    W, lam = shrink_cov(rng.normal(size=(6, 4)) * 5)
    assert np.allclose(W, W.T) and np.linalg.eigvalsh(W).min() > 0 and 0 <= lam <= 1


def main():
    parser = argparse.ArgumentParser(
        description="Лабораторна №9: ієрархічне прогнозування (варіант 11).")
    parser.add_argument("--input", default=str(
        HERE / "data" / "5_dataset_EDUCATIONAL_INSTITUTIONS.xlsx"))
    parser.add_argument("--output", default=str(HERE / "results_lab9"))
    parser.add_argument("--verify-hts", action="store_true",
                        help="звірка узгодження зі scikit-hts (якщо встановлено)")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    self_test()

    raw, years = load_dataset(args.input)
    panel = build_panel(select_totals(raw, years), years)
    eda_lines, nat_table = describe_panel(raw, panel)
    horizon, n_hold = math.ceil(0.5 * len(years)), 2
    fut = [years[-1] + k for k in range(1, horizon + 1)]
    res = {k: analyse(build_hierarchy(panel.data, panel.regions, years, k), horizon, n_hold)
           for k in ("H2", "H3")}
    h2, h3 = res["H2"], res["H3"]
    hr3, best3 = h3["hr"], h3["best"]

    plot_national_types(panel, out / "01_data_national_types.png")
    plot_region_heatmaps(panel, out / "02_data_regions_heatmap.png")
    plot_cv(h3, out / "03_cv_three_levels.png")
    plot_cv(h2, out / "04_cv_two_levels.png")
    plot_country(h3, out / "05_country_forecasts.png")
    plot_regions_holdout(h3, out / "06_regions_holdout.png")
    plot_regions_grid(h3, out / "07_regions_forecast_grid.png")
    plot_error_heatmaps(h3, out / "08_regions_error_heatmap.png")

    data_long = pd.DataFrame(
        [{"тип": g, "область": r, **{y: int(panel.data[i, j, k]) for k, y in enumerate(years)}}
         for i, g in enumerate(GROUPS) for j, r in enumerate(panel.regions)])
    sens = pd.concat([r["sc"].assign(ієрархія=k) for k, r in res.items()]).pivot_table(
        index=["ієрархія", "method"], columns="base", values="score", sort=False
    ).round(3)[list(MODELS)].reset_index()
    gaps = pd.DataFrame({k: r["gap"] for k, r in res.items()}).round(3).rename_axis(
        "базова модель").reset_index()
    save_excel(out / "lab9_results.xlsx", {
        "Дані": data_long, "Журнал_обробки": panel.log,
        "CV_метрики": pd.concat([r["lm"].assign(ієрархія=k) for k, r in res.items()]).round(4),
        "CV_чутливість": sens, "Неузгодженість_base": gaps,
        "Прогноз_Україна": pd.concat([method_table(r["hr"], r["final"], fut) for r in res.values()]),
        "Holdout_Україна": pd.concat([method_table(r["hr"], r["hold"], years[-n_hold:])
                                      for r in res.values()]),
        "Прогноз_області": frame_nodes(hr3, 1, h3["final"][best3], fut),
        "Прогноз_область_тип": frame_nodes(hr3, 2, h3["final"][best3], fut),
        "Прогноз_області_H2": frame_nodes(h2["hr"], 1, h2["final"][h2["best"]], fut),
    })

    nat_best = pd.DataFrame({m: F[0] for m, F in h3["final"].items()}, index=fut).T.round(0)
    regions_tab = frame_nodes(hr3, 1, h3["final"][best3], fut).set_index("Область")
    summary = [
        "ЛАБОРАТОРНА РОБОТА №9", "Прогнозування ієрархічних структур Time Series",
        "Варіант 11: кількість закладів освіти за областями України", "",
        f"Вхідний файл: {args.input}", "ДАНІ ТА ОБРОБКА:", *eda_lines, "",
        "Кількість закладів за типами (після обробки):", nat_table.round(1).to_string(), "",
        f"Горизонт прогнозу: {horizon} роки ({fut[0]}–{fut[-1]}) = ceil(0.5 · {len(years)}).",
        f"Оцінювання: rolling-origin tsCV (навчання ≥ {MIN_TRAIN} років, origin "
        f"{years[MIN_TRAIN - 1]}–{years[-2]}); holdout = останні {n_hold} роки.",
        f"Базові моделі: {', '.join(MODELS)}; основну базу обирають серед неадитивних "
        f"({', '.join(NONADD)}).", "Метрики: MASE (головна), RMSE, MAE, wMAPE.",
        f"Середня інтенсивність shrinkage MinT: λ = {h3['lam']:.2f} (H3), {h2['lam']:.2f} (H2).",
        "Неузгодженість базових прогнозів (|Україна − Σ нижнього рівня|, % від прогнозу), H3: "
        + ", ".join(f"{m} {v:.2f}" for m, v in h3["gap"].items()) + ".", "",
        *stage(h2, "ДВОРІВНЕВА ІЄРАРХІЯ: Україна → область (MO ≡ BU, окремо не показано)"), "",
        *stage(h3, "ТРИРІВНЕВА ІЄРАРХІЯ: Україна → область → тип закладу"), "",
        "Найкращі варіанти за родинами (H3): "
        + ", ".join(f"{FAM_NAME[f]}={m}" for f, m in h3["fam"].items()) + ".", "",
        "Чутливість до базової моделі (середній MASE, H3):",
        sens[sens["ієрархія"] == "H3"].drop(columns="ієрархія").set_index("method").to_string(), "",
        f"ПРОГНОЗ УКРАЇНА ({best3}): {hr3.Y[0, -1]:.0f} у {years[-1]} → "
        + ", ".join(f"{y}: {h3['final'][best3][0, k]:.0f}" for k, y in enumerate(fut)),
        "Прогноз України за підходами (H3):", nat_best.to_string(), "",
        f"ПРОГНОЗ ПО ОБЛАСТЯХ ({best3}):", regions_tab.iloc[:, -(horizon + 2):].to_string(), "",
        "ОБМЕЖЕННЯ:",
        "6 річних точок на ряд: оцінки параметрів і порівняння методів дуже невизначені.",
        "Воєнний злам 2022 р. не передбачає жодна модель тренду; прогноз — сценарій «за інерцією».",
        "Відновлені конфіденційні значення — оцінки, а не офіційні дані.",
        "Інтервали прогнозу не розраховувалися.",
        "Для 2-рівневої ієрархії middle-out збігається з bottom-up.",
        "Невід'ємність: bottom-рівень обрізається до 0 і підсумовується (узгодженість зберігається).",
        "Для лінійних баз (naive, drift, МНК) підходи збігаються — вони лише еталон.", "",
        "ВЕРИФІКАЦІЯ:", "Програмні тести (self_test) пройдено.",
        "Усі підходи на фінальному прогнозі узгоджені: max|ỹ − S·b̃| < 1e-6.",
        "Роки тесту не використовувалися для підгонки базових моделей у відповідному origin.",
    ]
    if args.verify_hts:
        F, _ = base_forecasts(hr3.Y, h3["base"], horizon)
        summary += ["", "ЗВІРКА З scikit-hts (H3, ті самі базові прогнози):",
                    *verify_with_hts(hr3, F)]
    text = "\n".join(map(str, summary))
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nРезультати: {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, np.linalg.LinAlgError) as error:
        raise SystemExit(f"Помилка: {error}") from error
