"""
ЛР7: MLP/CNN/LSTM; композитна втрата та багатокритеріальний вибір.
python lab7.py --file Data_Set_11.xlsx
python lab7.py --series "West" --epochs 150
Дані: лист Orders, колонки Order Date, Region, Sales.
Відсутність замовлень за місяць трактується як нуль продажів.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

PERIOD, SEEDS = 12, (42, 123)
LOG = []


def load_data(path, sheet, series):
    d = pd.read_excel(path, sheet_name=sheet)
    required = ["Order Date", "Region", "Sales"]
    if not set(required).issubset(d.columns):
        raise ValueError(f"Потрібні колонки: {required}")
    d = d[required].copy()
    d["Order Date"] = pd.to_datetime(d["Order Date"], errors="coerce")
    d["Sales"] = pd.to_numeric(d["Sales"], errors="coerce")
    if d.isna().any().any() or not np.isfinite(d.Sales).all():
        raise ValueError("Некоректні дати, регіони або продажі.")
    d["Region"] = d.Region.astype(str).str.strip()
    if d.Region.eq("").any() or d.Region.eq("TOTAL").any():
        raise ValueError("Порожня або зарезервована назва регіону.")
    d["month"] = d["Order Date"].dt.to_period("M").dt.to_timestamp()
    index = pd.date_range(d.month.min(), d.month.max(), freq="MS")
    df = d.groupby(["month", "Region"]).Sales.sum().unstack().reindex(index)
    missing = int(df.isna().sum().sum())
    df = df.fillna(0.0)
    df.insert(0, "TOTAL", df.sum(axis=1))
    np.testing.assert_allclose(df.TOTAL.sum(), d.Sales.sum())
    if series not in df:
        raise ValueError(f"Немає {series}. Доступні: {list(df.columns)}")
    y = df[series].astype(float)
    y.index.name = "date"
    return y, missing


@keras.utils.register_keras_serializable(package="Lab7")
def composite_loss(actual, predicted):
    mse = tf.reduce_mean(tf.square(actual - predicted), axis=-1)
    mae = tf.reduce_mean(tf.abs(actual - predicted), axis=-1)
    delta = (actual[:, 1:] - actual[:, :-1]) - (
        predicted[:, 1:] - predicted[:, :-1])
    shape_error = tf.reduce_mean(tf.abs(delta), axis=-1)
    return 0.5 * mse + 0.3 * mae + 0.2 * shape_error


def features(values):
    values = np.asarray(values, dtype=np.float32)
    t = np.arange(len(values))
    return np.column_stack([
        values, np.sin(2 * np.pi * t / PERIOD),
        np.cos(2 * np.pi * t / PERIOD)
    ]).astype(np.float32)


def windows(z, lookback, block, start=None, stop=None):
    start = max(lookback, lookback if start is None else start)
    stop = len(z) if stop is None else stop
    origins = np.arange(start, stop - block + 1)
    if len(origins) == 0:
        raise ValueError("Недостатньо даних для формування вікон.")
    f = features(z)
    x = np.stack([f[i - lookback:i] for i in origins])
    target = np.stack([z[i:i + block] for i in origins])
    return x, target.astype(np.float32), origins


def network(kind, width, lookback, block, loss):
    inputs = keras.Input(shape=(lookback, 3), name="history")
    if kind == "MLP":
        x = layers.Flatten()(inputs)
        x = layers.Dense(width * 2, activation="relu")(x)
        x = layers.Dense(width, activation="relu")(x)
    elif kind == "CNN":
        x = layers.Conv1D(width, 3, padding="causal", activation="relu")(inputs)
        x = layers.Conv1D(width, 3, padding="causal", activation="relu")(x)
        x = layers.Flatten()(x)
    else:
        x = layers.LSTM(width)(inputs)
    x = layers.Dense(8, activation="relu")(x)
    output = layers.Dense(block, name="forecast")(x)
    model = keras.Model(inputs, output, name=kind)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
        loss=composite_loss if loss == "Composite" else "mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def rollout(model, history, horizon, lookback):
    z = list(np.asarray(history, dtype=float))
    forecast = []
    while len(forecast) < horizon:
        x = features(z)[-lookback:][None]
        block = np.asarray(model(x, training=False))[0]
        take = min(len(block), horizon - len(forecast))
        forecast.extend(block[:take])
        z.extend(block[:take])
    result = np.asarray(forecast)
    if not np.isfinite(result).all():
        raise ValueError("Нейромережа повернула некоректний прогноз.")
    return result


def metrics(actual, predicted, reference):
    a, p, r = [np.asarray(v, dtype=float) for v in (actual, predicted, reference)]
    if a.shape != p.shape or len(a) == 0:
        raise ValueError("Різні розміри факту та прогнозу.")
    if not np.isfinite(p).all():
        raise ValueError("Прогноз містить NaN/Inf.")
    e = a - p
    denominator = np.abs(a) + np.abs(p)
    smape = np.divide(2 * np.abs(e), denominator, out=np.zeros_like(e),
                      where=denominator > 0)
    scale = np.mean(np.abs(r[PERIOD:] - r[:-PERIOD]))
    sst = np.sum((a - a.mean()) ** 2)
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e**2))),
                sMAPE=float(100 * smape.mean()),
                MASE=float(np.abs(e).mean() / scale) if scale > 1e-12 else np.nan,
                R2=float(1 - np.sum(e**2) / sst) if sst > 1e-12 else np.nan)


def train_model(history, cfg, args, seed, validation=None, epochs=None):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    mean, scale = float(np.mean(history)), max(float(np.std(history)), 1e-8)
    z = (np.asarray(history) - mean) / scale
    x, target, _ = windows(z, args.lookback, args.block)
    model = network(cfg["kind"], cfg["width"], args.lookback, args.block, cfg["loss"])
    callbacks = [keras.callbacks.TerminateOnNaN()]
    options = {}
    if validation is not None:
        combined = np.r_[z, (np.asarray(validation) - mean) / scale]
        vx, vy, _ = windows(combined, args.lookback, args.block, start=len(z))
        options["validation_data"] = (vx, vy)
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True))
    result = model.fit(
        x, target, epochs=args.epochs if epochs is None else epochs,
        batch_size=min(16, len(x)), shuffle=False, verbose=0,
        callbacks=callbacks, **options)
    if not np.isfinite(result.history["loss"]).all():
        raise RuntimeError("Навчання розійшлося.")
    if validation is not None and not np.isfinite(result.history["val_loss"]).all():
        raise RuntimeError("Некоректна validation loss.")
    best_epoch = (int(np.argmin(result.history["val_loss"])) + 1
                  if validation is not None else len(result.history["loss"]))
    return model, mean, scale, result.history, best_epoch


def architecture(model, path):
    descriptions = [
        f"{layer.name}: {layer.__class__.__name__}\noutput={tuple(layer.output.shape)}"
        for layer in model.layers
    ]
    fig, ax = plt.subplots(figsize=(9, max(5, len(descriptions) * 0.75)))
    ax.set(xlim=(0, 1), ylim=(0, len(descriptions)))
    ax.axis("off")
    for i, text in enumerate(descriptions):
        y = len(descriptions) - i - 0.5
        ax.text(0.5, y, text, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="#e2efff"))
        if i:
            ax.annotate("", xy=(0.5, y + 0.3), xytext=(0.5, y + 0.7),
                        arrowprops=dict(arrowstyle="->"))
    ax.set_title(f"{model.name}; parameters={model.count_params()}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diagnostics(train, out):
    a = train.to_numpy()
    row = dict(n=len(a), mean=a.mean(), std=a.std(), variance=a.var(),
               acf1=train.autocorr(1), acf12=train.autocorr(12))
    for name, test in [
        ("adf_p", lambda: adfuller(a)[1]),
        ("kpss_p", lambda: kpss(a, regression="c", nlags="auto")[1]),
    ]:
        try:
            with warnings.catch_warnings(record=True) as caught:
                row[name] = float(test())
            LOG.extend({"stage": name, "message": str(w.message)} for w in caught)
        except Exception as error:
            row[name] = np.nan
            LOG.append({"stage": name, "message": str(error)})
    stl = STL(a, period=PERIOD, robust=True).fit()
    for key, component in [("season_strength", stl.seasonal), ("trend_strength", stl.trend)]:
        den = np.var(component + stl.resid)
        row[key] = max(0, 1 - np.var(stl.resid) / den) if den else 0
    pd.DataFrame([row]).to_csv(out / "properties_train.csv", index=False)
    fig = stl.plot()
    fig.set_size_inches(11, 8)
    fig.tight_layout()
    fig.savefig(out / "decomposition_train.png", dpi=150)
    plt.close(fig)


def self_test():
    z = np.arange(30, dtype=float)
    x, target, origins = windows(z, 12, 3, start=24)
    assert x.shape == (4, 12, 3) and target.shape == (4, 3)
    np.testing.assert_array_equal(x[0, :, 0], z[12:24])
    np.testing.assert_array_equal(target[0], z[24:27])
    a = tf.constant([[1., 2., 3.]])
    assert float(composite_loss(a, a)[0]) == 0
    assert metrics(z, z, z)["MAE"] == 0
    assert origins[0] == 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="Data_Set_11.xlsx")
    parser.add_argument("--sheet", default="Orders")
    parser.add_argument("--series", default="TOTAL")
    parser.add_argument("--test", type=int, default=12)
    parser.add_argument("--val", type=int, default=6)
    parser.add_argument("--lookback", type=int, default=12)
    parser.add_argument("--block", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--future", type=int, default=None)
    parser.add_argument("--out", default="results_lab7")
    args = parser.parse_args()
    if args.block < 2 or args.val < args.block or min(args.test, args.epochs) < 1:
        parser.error("Потрібно block≥2, val≥block, test≥1, epochs≥1.")
    if args.lookback < 3:
        parser.error("lookback має бути ≥3.")
    tf.config.experimental.enable_op_determinism()
    self_test()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y, missing = load_data(args.file, args.sheet, args.series)
    ntrain = len(y) - args.test - args.val
    if ntrain < max(24, args.lookback + args.block + 5):
        raise ValueError("Замало train-даних. Зменш val/test/lookback або додай історію.")
    horizon = max(math.ceil(len(y) / 2), args.future or 0)
    train, valid, test = y.iloc[:ntrain], y.iloc[ntrain:-args.test], y.iloc[-args.test:]
    development = y.iloc[:-args.test]
    diagnostics(train, out)
    y.to_csv(out / "input_series.csv")
    configs, trials, histories = {}, [], []
    for kind in ("MLP", "CNN", "LSTM"):
        for width in (16, 32):
            for loss in ("MSE", "Composite"):
                name = f"{kind}_{width}_{loss}"
                cfg = dict(kind=kind, width=width, loss=loss)
                configs[name] = cfg
                for seed in SEEDS:
                    print(f"Validation: {name}, seed={seed}", flush=True)
                    started = time.perf_counter()
                    try:
                        model, mean, scale, hist, epoch = train_model(
                            train, cfg, args, seed, validation=valid)
                        pred = rollout(model, (train - mean) / scale,
                                       len(valid), args.lookback) * scale + mean
                        trials.append(dict(model=name, seed=seed, epoch=epoch,
                                           parameters=model.count_params(),
                                           seconds=time.perf_counter() - started,
                                           **metrics(valid, pred, train)))
                        for i in range(len(hist["loss"])):
                            histories.append(dict(model=name, seed=seed, epoch=i + 1,
                                                  **{k: v[i] for k, v in hist.items()}))
                    except Exception as error:
                        LOG.append({"stage": name, "message": str(error)})
    trial_df = pd.DataFrame(trials)
    pd.DataFrame(LOG, columns=["stage", "message"]).to_csv(out / "issues.csv", index=False)
    if trial_df.empty:
        raise RuntimeError("Жодна модель не навчилася. Див. issues.csv.")
    agg = trial_df.groupby("model").agg(
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), MAE_std=("MAE", "std"),
        parameters=("parameters", "first"), runs=("seed", "count"),
        epochs=("epoch", "median")).query("runs == 2").copy()
    if agg.empty:
        raise RuntimeError("Немає конфігурацій з двома успішними запусками.")
    for col in ("MAE", "RMSE", "parameters"):
        span = agg[col].max() - agg[col].min()
        agg[col + "_norm"] = (agg[col] - agg[col].min()) / span if span > 0 else 0
    agg["score"] = 0.45 * agg.MAE_norm + 0.45 * agg.RMSE_norm + 0.10 * agg.parameters_norm
    agg["kind"] = [configs[name]["kind"] for name in agg.index]
    agg["loss"] = [configs[name]["loss"] for name in agg.index]
    chosen = agg.groupby(["kind", "loss"]).score.idxmin().tolist()
    winners = agg.groupby("kind").score.idxmin().to_dict()
    if len(winners) != 3:
        raise RuntimeError("Не всі три архітектури успішні. Див. issues.csv.")
    winner = agg.score.idxmin()
    outputs, fits, rows, future = {}, {}, [], {}
    for name in chosen:
        print(f"Refit/test: {name}", flush=True)
        predictions, approximations = [], []
        epochs = max(1, int(round(agg.loc[name, "epochs"])))
        for seed in SEEDS:
            model, mean, scale, _, _ = train_model(
                development, configs[name], args, seed, epochs=epochs)
            z = (development.to_numpy() - mean) / scale
            predictions.append(rollout(model, z, len(test), args.lookback) * scale + mean)
            x, _, origins = windows(z, args.lookback, args.block)
            approximation = np.asarray(model(x, training=False))[:, 0] * scale + mean
            approximations.append(approximation)
            if seed == SEEDS[0]:
                architecture(model, out / f"architecture_{name}.png")
                model.summary(print_fn=lambda s: None)
        outputs[name] = np.mean(predictions, axis=0)
        fits[name] = np.mean(approximations, axis=0)
        for h in sorted(set([min(6, len(test)), len(test)])):
            rows.append(dict(model=name, split="test", horizon=h,
                             **metrics(test.iloc[:h], outputs[name][:h], development)))
        rows.append(dict(model=name, split="train_in_sample", horizon=len(origins),
                         **metrics(development.iloc[origins], fits[name], development)))
        if name in winners.values():
            future_predictions = []
            for seed in SEEDS:
                model, mean, scale, _, _ = train_model(
                    y, configs[name], args, seed, epochs=epochs)
                future_predictions.append(
                    rollout(model, (y - mean) / scale, horizon, args.lookback) * scale + mean)
                model.save(out / f"future_{name}_seed{seed}.keras")
                (out / f"scaler_{name}_seed{seed}.json").write_text(
                    json.dumps(dict(mean=mean, scale=scale, lookback=args.lookback,
                                    block=args.block)), encoding="utf-8")
            future[name] = np.mean(future_predictions, axis=0)
    for name, pred in {
        "Naive": np.repeat(development.iloc[-1], len(test)),
        "SeasonalNaive": np.resize(development.to_numpy()[-PERIOD:], len(test))
    }.items():
        outputs[name] = pred
        for h in sorted(set([min(6, len(test)), len(test)])):
            rows.append(dict(model=name, split="test", horizon=h,
                             **metrics(test.iloc[:h], pred[:h], development)))
    result = pd.DataFrame(rows)
    hist_df = pd.DataFrame(histories)
    predictions_df = pd.DataFrame(outputs, index=test.index).assign(actual=test)
    future_df = pd.DataFrame(future, index=pd.date_range(
        y.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq="MS"))
    fit_df = pd.DataFrame(fits, index=development.index[origins])
    tables = dict(validation=agg.reset_index(), trials=trial_df, metrics=result,
                  history=hist_df, test=predictions_df.reset_index(),
                  future=future_df.reset_index(), fitted=fit_df.reset_index())
    with pd.ExcelWriter(out / "lab7_results.xlsx") as writer:
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
            table.to_excel(writer, sheet_name=name, index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(y.index, y, "k", label="Факт")
    for name in winners.values():
        axes[0, 0].plot(test.index, outputs[name], label=name)
        axes[0, 1].plot(future_df.index, future_df[name], label=name)
    axes[0, 0].axvline(test.index[0], color="gray", linestyle="--")
    axes[0, 0].set_title("Незалежний test: рекурсивний блоковий прогноз")
    axes[0, 1].plot(y.index, y, "k", label="Історія")
    axes[0, 1].set_title(f"Екстраполяція на {horizon} місяців")
    for name in chosen:
        h = hist_df[(hist_df.model == name) & (hist_df.seed == SEEDS[0])]
        axes[1, 0].plot(h.epoch, h.val_mae, label=name)
    axes[1, 0].set_title("Validation MAE у масштабованих одиницях")
    final = result[(result.split == "test") & (result.horizon == len(test))]
    axes[1, 1].barh(final.model, final.MAE)
    axes[1, 1].set_title("Test MAE: мережі, функції втрат і baselines")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    for ax in axes.flat[:3]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)
    notes = [
        f"Series={args.series}; train={len(train)}, val={len(valid)}, test={len(test)}.",
        f"Прогноз={horizon} міс. ≥ половини {len(y)} місячних спостережень.",
        f"Обрано ДО test: {winner}; переможці архітектур: {winners}.",
        "Composite = 0.5*MSE + 0.3*MAE + 0.2*MAE різниць усередині прогнозного блоку.",
        "Різниці обчислюються за горизонтом, не між незалежними елементами batch.",
        "Вибір: 45% нормованого validation MAE + 45% RMSE + 10% кількості параметрів.",
        "Ваги евристичні; не підбиралися на test. MSE/Composite порівнюються в metrics.",
        "EarlyStopping використовує блоки з фактичною минулою validation-історією.",
        "Вибір моделей натомість оцінює validation рекурсивно, без підстановки її фактів.",
        "Test прогнозується з одного початку без використання фактичних test-значень.",
        "Масштабування лише на відповідній навчальній частині; STL лише для діагностики.",
        "Два seeds: середні прогнози, validation MAE_std не є довірчим інтервалом.",
        "Параметри та epochs зафіксовано до test; future перевчено на всій історії.",
        f"Нульове заповнення місяць/регіон: {missing}; перевір повноту журналу продажів.",
        "Короткий місячний ряд: висока невизначеність; перевага NN не гарантується.",
        "Майбутній прогноз не має фактичних KPI; негативні значення не обрізаються.",
        "Успіх на test не доводить надійності довгострокової екстраполяції.",
    ]
    (out / "analysis.txt").write_text("\n".join(notes), encoding="utf-8")
    print("\n", final[["model", "MAE", "RMSE", "sMAPE", "MASE"]].to_string(index=False))
    print(f"\nОбрано за validation: {winner}\nРезультати: {out.resolve()}")


if __name__ == "__main__":
    main()