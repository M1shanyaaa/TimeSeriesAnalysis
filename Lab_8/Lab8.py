"""
ЛР8: інтеграція апроксимації, статистичного та глибинного навчання.
За замовчуванням: тижневі TOTAL Sales і Profit; forecast = 26 тижнів.
Дати рядками: MM/DD/YYYY. Пропущені тижні в журналі = нуль операцій.
Потрібен повний Data_Set_11.xlsx, лист Orders.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEASON = 52
CLASSES = ["OLS", "Ridge", "LSTM"]
LOG, HISTORIES = [], []


def numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (series.astype(str).str.strip().str.strip('"')
               .str.replace("\u00a0", "", regex=False)
               .str.replace(" ", "", regex=False)
               .str.replace(",", ".", regex=False))
    return pd.to_numeric(cleaned, errors="coerce")


def load_data(args, out):
    raw = pd.read_excel(args.file, sheet_name=args.sheet)
    required = ["Order Date", "Region", "Sales", "Profit"]
    if not set(required).issubset(raw):
        raise ValueError(f"Потрібні колонки: {required}")
    d = raw[required].copy()
    if pd.api.types.is_datetime64_any_dtype(d["Order Date"]):
        d["date"] = d["Order Date"].dt.normalize()
    else:
        d["date"] = pd.to_datetime(
            d["Order Date"], format="%m/%d/%Y", errors="coerce").dt.normalize()
    for column in ["Sales", "Profit"]:
        d[column] = numeric(d[column])
    if d[["date", "Region", "Sales", "Profit"]].isna().any().any():
        raise ValueError("Некоректні дати, регіони або фінансові значення.")
    if not np.isfinite(d[["Sales", "Profit"]].to_numpy()).all():
        raise ValueError("Sales/Profit містять нескінченні значення.")
    d["Region"] = d.Region.astype(str).str.strip()
    if d.Region.eq("").any():
        raise ValueError("Порожня назва регіону.")
    if "Row ID" in raw and raw["Row ID"].duplicated().any():
        raise ValueError("Повторні Row ID: перевір дублікати, не видаляємо автоматично.")
    monthly = d.groupby(
        [pd.Grouper(key="date", freq="MS"), "Region"])[["Sales", "Profit"]].sum()
    monthly["margin_pct"] = 100 * monthly.Profit / monthly.Sales.replace(0, np.nan)
    regional = d.groupby("Region")[["Sales", "Profit"]].sum()
    regional["margin_pct"] = 100 * regional.Profit / regional.Sales.replace(0, np.nan)
    monthly.to_csv(out / "monthly_regions.csv", encoding="utf-8-sig")
    regional.to_csv(out / "regional_kpi.csv", encoding="utf-8-sig")
    start, end = d.date.min(), d.date.max()
    first_monday = start + pd.Timedelta(days=(-start.weekday()) % 7)
    last_sunday = end - pd.Timedelta(days=(end.weekday() + 1) % 7)
    if args.region != "TOTAL":
        if args.region not in d.Region.unique():
            raise ValueError(f"Немає регіону {args.region}")
        d = d[d.Region == args.region].copy()
    d = d[d.date.between(first_monday, last_sunday)]
    index = pd.date_range(first_monday + pd.Timedelta(days=6), last_sunday, freq="W-SUN")
    weekly = d.set_index("date")[["Sales", "Profit"]].resample("W-SUN").sum()
    weekly = weekly.reindex(index).fillna(0.0)
    weekly.index.name = "date"
    np.testing.assert_allclose(weekly.sum().to_numpy(), d[["Sales", "Profit"]].sum())
    weekly.to_csv(out / "weekly_data.csv", encoding="utf-8-sig")
    return weekly, monthly, regional


def calendar(t, harmonics=2):
    t = np.asarray(t, dtype=float)
    columns = []
    for k in range(1, harmonics + 1):
        columns += [np.sin(2 * np.pi * k * t / SEASON),
                    np.cos(2 * np.pi * k * t / SEASON)]
    return np.column_stack(columns)


def design(t, degree, harmonics):
    t = np.asarray(t, dtype=float)
    return np.column_stack([np.ones(len(t)),
                            *[(t / SEASON) ** k for k in range(1, degree + 1)],
                            calendar(t, harmonics)])


def lag_row(z, t, window):
    return np.r_[z[t - window:t], z[t - SEASON], t / SEASON, calendar([t])[0]]


def sequence(z, t, window):
    return np.column_stack([z[t - window:t], calendar(np.arange(t - window, t), 1)])


def forecast(y, horizon, cfg, epochs, stage, save=None):
    y = np.asarray(y, dtype=float)
    mean, scale = float(y.mean()), max(float(y.std()), 1.0)
    z, n = (y - mean) / scale, len(y)
    kind = cfg["kind"]
    started = time.perf_counter()
    fitted = np.full(n, np.nan)
    with warnings.catch_warnings(record=True) as caught:
        if kind == "OLS":
            X = design(np.arange(n + horizon), cfg["degree"], cfg["harmonics"])
            beta = np.linalg.lstsq(X[:n], z, rcond=None)[0]
            fitted = X[:n] @ beta * scale + mean
            prediction = X[n:] @ beta * scale + mean
            parameters = X.shape[1]
        elif kind == "Ridge":
            window = cfg["window"]
            origins = np.arange(max(SEASON, window), n)
            X = np.stack([lag_row(z, t, window) for t in origins])
            model = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"]))
            model.fit(X, z[origins])
            fitted[origins] = model.predict(X) * scale + mean
            history = list(z)
            for _ in range(horizon):
                x = lag_row(np.asarray(history), len(history), window)
                history.append(float(model.predict(x[None])[0]))
            prediction = np.asarray(history[n:]) * scale + mean
            parameters = X.shape[1] + 1
        else:
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            window = cfg["window"]
            origins = np.arange(window, n)
            X = np.stack([sequence(z, t, window) for t in origins]).astype("float32")
            model = keras.Sequential([
                keras.Input(shape=(window, 3)),
                layers.LSTM(cfg["units"]),
                layers.Dense(8, activation="relu"),
                layers.Dense(1)
            ], name="LSTM")
            model.compile(optimizer=keras.optimizers.Adam(0.001, clipnorm=1),
                          loss="mse", metrics=["mae"])
            history_fit = model.fit(
                X, z[origins].astype("float32"), epochs=epochs,
                batch_size=16, shuffle=False, verbose=0,
                callbacks=[keras.callbacks.TerminateOnNaN()])
            if not np.isfinite(history_fit.history["loss"]).all():
                raise RuntimeError("LSTM: навчання розійшлося.")
            for epoch, loss in enumerate(history_fit.history["loss"], 1):
                HISTORIES.append(dict(stage=stage, config=json.dumps(cfg),
                                      epoch=epoch, loss=loss))
            fitted[origins] = np.asarray(model(X, training=False)).ravel() * scale + mean
            history = list(z)
            for _ in range(horizon):
                x = sequence(np.asarray(history), len(history), window).astype("float32")
                history.append(float(np.asarray(model(x[None], training=False))[0, 0]))
            prediction = np.asarray(history[n:]) * scale + mean
            parameters = model.count_params()
            if save:
                model.save(save / "lstm.keras")
                (save / "lstm_scaler.json").write_text(
                    json.dumps(dict(mean=mean, scale=scale, **cfg)), encoding="utf-8")
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.axis("off")
                ax.text(0.5, 0.5,
                        f"Input ({window}, 3)\n↓\nLSTM ({cfg['units']})\n↓\n"
                        f"Dense (8, ReLU)\n↓\nDense (1)\nParameters: {parameters}",
                        ha="center", va="center", fontsize=13)
                fig.savefig(save / "architecture.png", dpi=150, bbox_inches="tight")
                plt.close(fig)
        for warning in caught:
            LOG.append(dict(stage=stage, message=str(warning.message)))
    if len(prediction) != horizon or not np.isfinite(prediction).all():
        raise ValueError(f"Некоректний прогноз {cfg}")
    return prediction, fitted, parameters, time.perf_counter() - started


def metrics(actual, predicted, reference):
    a, p, r = [np.asarray(v, dtype=float) for v in (actual, predicted, reference)]
    if a.shape != p.shape or not len(a) or not np.isfinite(p).all():
        raise ValueError("Некоректні розміри або значення прогнозу.")
    error = p - a
    denominator = np.abs(a) + np.abs(p)
    smape = np.divide(2 * np.abs(error), denominator,
                      out=np.zeros_like(error), where=denominator > 0)
    scale = np.mean(np.abs(r[SEASON:] - r[:-SEASON]))
    sst = np.sum((a - a.mean()) ** 2)
    return dict(MAE=np.abs(error).mean(), RMSE=np.sqrt(np.mean(error**2)),
                sMAPE=100 * smape.mean(), Bias=error.mean(),
                MASE=np.abs(error).mean() / scale if scale > 1e-12 else np.nan,
                R2=1 - np.sum(error**2) / sst if sst > 1e-12 else np.nan)


def configurations():
    return [
        *[dict(kind="OLS", degree=d, harmonics=k) for d in (1, 2) for k in (1, 2)],
        *[dict(kind="Ridge", window=w, alpha=a) for w in (13, 26) for a in (1., 10.)],
        *[dict(kind="LSTM", window=w, units=u) for w, u in ((13, 8), (26, 16))]
    ]


def tune(y, args, out):
    rows, scores = [], []
    h = args.cv_horizon
    origins = [len(y) - 2 * h, len(y) - h]
    for cfg in configurations():
        errors, durations, count = [], [], 0
        try:
            for origin in origins:
                p, _, count, seconds = forecast(
                    y[:origin], h, cfg, args.epochs, f"{out.name}:CV:{origin}")
                m = metrics(y[origin:origin + h], p, y[:origin])
                errors.append(m)
                durations.append(seconds)
                rows.append(dict(config=json.dumps(cfg), origin=origin, **m))
            scores.append(dict(
                config=json.dumps(cfg), kind=cfg["kind"], parameters=count,
                MAE=np.mean([m["MAE"] for m in errors]),
                RMSE=np.mean([m["RMSE"] for m in errors]),
                AbsBias=np.mean([abs(m["Bias"]) for m in errors]),
                Stability=np.std([m["MAE"] for m in errors]),
                Seconds=np.mean(durations)))
        except Exception as error:
            LOG.append(dict(stage=f"{out.name}:CV", message=f"{cfg}: {error}"))
    table = pd.DataFrame(scores)
    if table.empty or set(table.kind) != set(CLASSES):
        raise RuntimeError("Не всі три класи моделей успішні; див. issues.csv.")
    criteria = ["MAE", "RMSE", "AbsBias", "Stability"]
    normalized = (table[criteria] - table[criteria].min()).div(
        (table[criteria].max() - table[criteria].min()).replace(0, 1))
    table["score"] = normalized @ np.array([0.4, 0.35, 0.15, 0.1])
    chosen = {kind: json.loads(group.sort_values(["score", "parameters"]).iloc[0].config)
              for kind, group in table.groupby("kind")}
    pd.DataFrame(rows).to_csv(out / "cv_folds.csv", index=False)
    table.to_csv(out / "model_selection.csv", index=False)
    return chosen, table


def ensemble_weights(actual, predictions):
    scale = max(float(np.std(actual)), 1.0)
    P, y = predictions / scale, np.asarray(actual) / scale
    def objective(w):
        e = P @ w - y
        return np.mean(e**2) + 0.2 * np.mean(np.abs(e)) + 0.1 * np.mean(e)**2 + 0.02 * np.sum((w - 1/3)**2)
    result = minimize(objective, np.full(3, 1/3), method="SLSQP",
                      bounds=[(0.05, 0.9)] * 3,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError("Оптимізація ваг: " + result.message)
    w = result.x / result.x.sum()
    if np.min(w) < 0.0499:
        raise RuntimeError("Порушено обмеження ваг ансамблю.")
    return w


def properties(y, out):
    a = y.to_numpy()
    stl = STL(
        y,
        period=SEASON,
        seasonal=13,
        trend=105,
        low_pass=53,
        robust=True
    ).fit()
    row = dict(n=len(a), mean=a.mean(), std=a.std(), acf1=y.autocorr(1),
               acf52=y.autocorr(52), zero_share=np.mean(a == 0))
    denominator = np.var(stl.seasonal + stl.resid)
    row["season_strength"] = max(0, 1 - np.var(stl.resid) / denominator) if denominator else 0
    try:
        row["adf_p"] = adfuller(a)[1]
    except ValueError:
        row["adf_p"] = np.nan
    pd.DataFrame([row]).to_csv(out / "properties_train.csv", index=False)
    fig = stl.plot()
    fig.set_size_inches(11, 8)
    fig.savefig(out / "decomposition_train.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def experiment(y, args, out):
    out.mkdir(parents=True, exist_ok=True)
    a = y.to_numpy()
    cut = len(a) - args.test - args.calibration
    train, calibration, development = a[:cut], a[cut:-args.test], a[:-args.test]
    actual = a[-args.test:]
    properties(y.iloc[:cut], out)
    chosen, selection = tune(train, args, out)
    cal_pred = np.column_stack([
        forecast(train, len(calibration), chosen[k], args.epochs, f"{out.name}:cal")[0]
        for k in CLASSES])
    weights = ensemble_weights(calibration, cal_pred)
    rows, test, future, processing = [], {}, {}, {}
    for kind in CLASSES:
        p, fitted, count, seconds = forecast(
            development, args.test, chosen[kind], args.epochs, f"{out.name}:test")
        test[kind] = p
        processing[kind] = fitted
        rows.append(dict(model=kind, phase="test", parameters=count,
                         seconds=seconds, **metrics(actual, p, development)))
        common = np.arange(len(development)) >= SEASON
        rows.append(dict(model=kind, phase="in_sample", parameters=count, seconds=seconds,
                         **metrics(development[common], fitted[common], development)))
        future[kind] = forecast(a, args.future, chosen[kind], args.epochs,
                                f"{out.name}:future", save=out if kind == "LSTM" else None)[0]
    matrix = np.column_stack([test[k] for k in CLASSES])
    test["EqualMean"], test["Integrated"] = matrix.mean(axis=1), matrix @ weights
    test["Naive"] = np.repeat(development[-1], args.test)
    test["SeasonalNaive"] = np.resize(development[-SEASON:], args.test)
    for name in ("EqualMean", "Integrated", "Naive", "SeasonalNaive"):
        rows.append(dict(model=name, phase="test", **metrics(actual, test[name], development)))
    future["Integrated"] = np.column_stack([future[k] for k in CLASSES]) @ weights
    future["EqualMean"] = np.column_stack([future[k] for k in CLASSES]).mean(axis=1)
    score = pd.DataFrame(rows)
    tdf = pd.DataFrame(test, index=y.index[-args.test:]).assign(actual=actual)
    fdf = pd.DataFrame(future, index=pd.date_range(
        y.index[-1] + pd.Timedelta(weeks=1), periods=args.future, freq="W-SUN"))
    fitted_df = pd.DataFrame(processing, index=y.index[:-args.test])
    cdf = pd.DataFrame(cal_pred, index=y.index[cut:-args.test], columns=CLASSES)
    cdf["actual"] = calibration
    residual_corr = cdf[CLASSES].subtract(cdf.actual, axis=0).corr()
    wdf = pd.DataFrame({"class": CLASSES, "weight": weights})
    tables = dict(metrics=score, test=tdf, future=fdf, calibration=cdf,
                  weights=wdf, fitted=fitted_df, selection=selection, error_corr=residual_corr)
    with pd.ExcelWriter(out / "results.xlsx") as writer:
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", encoding="utf-8-sig")
            table.to_excel(writer, sheet_name=name)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(y.index, y, "k", label="Історія")
    for name in CLASSES + ["Integrated"]:
        axes[0, 0].plot(tdf.index, tdf[name], label=name)
        axes[0, 1].plot(fdf.index, fdf[name], label=name)
    axes[0, 0].axvline(tdf.index[0], color="gray", linestyle="--")
    axes[0, 0].set_title("Незалежний test")
    axes[0, 1].plot(y.index[-52:], y.iloc[-52:], "k", label="Історія")
    axes[0, 1].set_title("Прогноз поза історією")
    summary = score[score.phase == "test"]
    axes[1, 0].barh(summary.model, summary.MAE)
    axes[1, 0].set_title("Test MAE")
    axes[1, 1].bar(CLASSES, weights)
    axes[1, 1].set_title("Ваги ансамблю: тільки calibration")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    print(summary[["model", "MAE", "RMSE", "sMAPE", "MASE"]].to_string(index=False))
    best_single = summary[summary.model.isin(CLASSES)].MAE.min()
    integrated = summary.loc[summary.model == "Integrated", "MAE"].iloc[0]
    return dict(target=y.name, integrated_MAE=integrated, best_single_MAE=best_single,
                improvement_pct=100 * (best_single - integrated) / best_single
                if best_single > 0 else np.nan, weights=json.dumps(weights.tolist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="Data_Set_11.xlsx")
    parser.add_argument("--sheet", default="Orders")
    parser.add_argument("--region", default="TOTAL")
    parser.add_argument("--targets", nargs="+", choices=["Sales", "Profit"], default=["Sales", "Profit"])
    parser.add_argument("--test", type=int, default=26)
    parser.add_argument("--calibration", type=int, default=26)
    parser.add_argument("--cv-horizon", type=int, default=13)
    parser.add_argument("--future", type=int, default=26)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", default="results_lab8")
    args = parser.parse_args()
    if min(args.test, args.calibration, args.cv_horizon, args.future, args.epochs) < 1:
        parser.error("Розміри вибірок, горизонти та epochs мають бути додатними.")
    tf.config.experimental.enable_op_determinism()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.testing.assert_allclose(numeric(pd.Series(['"261,54"', "-213,25"])), [261.54, -213.25])
    assert metrics(np.arange(60.), np.arange(60.), np.arange(60.))["MAE"] == 0
    weekly, monthly, regional = load_data(args, out)
    cut = len(weekly) - args.test - args.calibration
    if cut - 2 * args.cv_horizon < 104:
        raise ValueError("Потрібно ≥104 тижні до першого CV-origin. Використай повний файл.")
    print(f"Тижнів: {len(weekly)}; tuning={cut}; calibration={args.calibration}; test={args.test}")
    summary = []
    try:
        for target in args.targets:
            print(f"\n=== {args.region}: {target} ===", flush=True)
            summary.append(experiment(weekly[target], args, out / target))
    finally:
        pd.DataFrame(LOG, columns=["stage", "message"]).to_csv(out / "issues.csv", index=False)
        pd.DataFrame(HISTORIES).to_csv(out / "learning_history.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    notes = [
        "OLS: апроксимація детермінованого тренду й Fourier-сезонності.",
        "Ridge: статистичне навчання на лагах, lag52 та часових ознаках.",
        "LSTM: глибинне навчання на вікнах та календарних ознаках.",
        "Поділ на класи операційний: усі три підходи математично пов'язані.",
        "Точність/зміщення/стабільність CV визначають score; час і параметри подано окремо.",
        "Ваги 0.40/0.35/0.15/0.10 задано до test; їхня оптимальність не доведена.",
        "Конфігурації обрано на ранніх CV-вікнах; ваги — на окремій calibration.",
        "Ансамбль: невід'ємні ваги, сума 1, кожен клас має щонайменше 5%.",
        "Ціль ваг: MSE + 0.2 MAE + 0.1 Bias² + штраф відхилення від рівних ваг.",
        "Незалежний test не використовується для підбору параметрів і ваг.",
        "Прогнози рекурсивні, фактичні test-лаги не підставляються.",
        "Future: ті самі параметри й ваги, переоцінювання моделей на всій історії.",
        "In-sample KPI оптимістичні; основне порівняння за незалежним test.",
        "Одна фіксована ініціалізація LSTM; невизначеність за seeds тут не оцінено.",
        "52 тижні — наближення річної сезонності; історія містить лише близько 4 років.",
        "Крайні календарно неповні тижні виключено за мінімальною/максимальною датами.",
        "Це не доводить повноти джерела; порожні тижні вважаються нульовими.",
        "Прибуток може бути від'ємним; логарифмування й обрізання не застосовуються.",
        "margin_pct = 100*Profit/Sales — маржа продажів, а не рентабельність витрат.",
        "Місячні й регіональні KPI описують історію; не використовуються як майбутні ознаки.",
        "Returns не враховано окремо: семантика повернень і їхнього впливу не задана.",
        "Прогноз не має майбутніх KPI без факту; перевага ансамблю не гарантується.",
        "Позитивне improvement_pct — виграш проти найкращої окремої моделі на test.",
        "Жодні дані клієнтів або назви товарів не експортуються.",
    ]
    (out / "methodology.txt").write_text("\n".join(notes), encoding="utf-8")
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print("\n", pd.DataFrame(summary).to_string(index=False))
    print(f"\nГотово: {out.resolve()}")


if __name__ == "__main__":
    main()