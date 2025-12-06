import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")


DATA_PATH = os.path.join("data", "Oschadbank (USD).xls")
SERIES_COL = "Купівля"

PLOTS_DIR = "plots_l5"
RES_DIR = "results_l5"


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    eps = 1e-12
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def adf_pvalue(x):
    try:
        return float(adfuller(np.asarray(x, dtype=float), autolag="AIC")[1])
    except Exception:
        return float("nan")


def load_series(path_xls, col):
    df = pd.read_excel(path_xls)
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found. Columns: {list(df.columns)}")
    s = pd.to_numeric(df[col], errors="coerce").astype(float)
    s = s.interpolate(limit_direction="both")
    s = s.dropna()
    s.name = col
    s = s.reset_index(drop=True)
    return s


def moving_average_smooth(x, window):
    return pd.Series(x).rolling(window=window, min_periods=window).mean()


def moving_average_forecast(train, steps, window):
    train = np.asarray(train, dtype=float).tolist()
    preds = []
    for _ in range(steps):
        w = train[-window:] if len(train) >= window else train
        yhat = float(np.mean(w)) if len(w) else 0.0
        preds.append(yhat)
        train.append(yhat)
    return np.array(preds, dtype=float)


def fit_arima_best(train, test, p_grid=(0, 1, 2, 3), d_grid=(0, 1, 2), q_grid=(0, 1, 2, 3)):
    best = None
    best_pred = None
    y_train = np.asarray(train, dtype=float)

    for p in p_grid:
        for d in d_grid:
            for q in q_grid:
                if p == 0 and d == 0 and q == 0:
                    continue
                try:
                    model = ARIMA(y_train, order=(p, d, q))
                    fit = model.fit()
                    pred = fit.forecast(steps=len(test))
                    e = rmse(test, pred)
                    if (best is None) or (e < best["rmse"]):
                        best = {"p": p, "d": d, "q": q, "rmse": e}
                        best_pred = np.asarray(pred, dtype=float)
                except Exception:
                    pass

    if best is None:
        model = ARIMA(y_train, order=(1, 1, 1))
        fit = model.fit()
        best_pred = np.asarray(fit.forecast(steps=len(test)), dtype=float)
        best = {"p": 1, "d": 1, "q": 1, "rmse": rmse(test, best_pred)}

    return best, best_pred


def plot_series(x, title, out):
    plt.figure(figsize=(10, 5))
    plt.plot(x, label="series")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def plot_fit(train, test, pred, title, out):
    plt.figure(figsize=(10, 5))
    n_tr = len(train)
    plt.plot(range(n_tr), train, label="train")
    plt.plot(range(n_tr, n_tr + len(test)), test, label="test")
    plt.plot(range(n_tr, n_tr + len(test)), pred, label="pred")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def plot_forecast(full_series, forecast, title, out):
    plt.figure(figsize=(10, 5))
    n = len(full_series)
    plt.plot(range(n), full_series, label="history")
    plt.plot(range(n, n + len(forecast)), forecast, label="forecast")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def main():
    ensure_dir(PLOTS_DIR)
    ensure_dir(RES_DIR)

    s = load_series(DATA_PATH, SERIES_COL)
    n = len(s)
    test_frac = 0.30
    n_test = max(5, int(round(n * test_frac)))
    train = s.iloc[:-n_test].values
    test = s.iloc[-n_test:].values

    props = {
        "series": SERIES_COL,
        "n": n,
        "mean": float(np.mean(s.values)),
        "std": float(np.std(s.values)),
        "adf_p": adf_pvalue(s.values),
    }
    pd.DataFrame([props]).to_excel(os.path.join(RES_DIR, "series_properties.xlsx"), index=False)

    plot_series(s.values, f"Raw series: {SERIES_COL}", os.path.join(PLOTS_DIR, "01_raw.png"))

    best_ma = None
    best_ma_pred = None
    for w in [3, 5, 7, 10, 14]:
        if w >= len(train):
            continue
        pred = moving_average_forecast(train, steps=len(test), window=w)
        e = rmse(test, pred)
        if (best_ma is None) or (e < best_ma["rmse"]):
            best_ma = {"window": w, "rmse": e}
            best_ma_pred = pred

    ma_metrics = {
        "model": "MovingAverage",
        "param": f"window={best_ma['window']}",
        "rmse": rmse(test, best_ma_pred),
        "mape_%": mape(test, best_ma_pred),
    }
    plot_fit(train, test, best_ma_pred,
             f"MA fit on test ({ma_metrics['param']})",
             os.path.join(PLOTS_DIR, "02_ma_fit.png"))

    arima_best, arima_pred = fit_arima_best(train, test)
    arima_metrics = {
        "model": "ARIMA",
        "param": f"order=({arima_best['p']},{arima_best['d']},{arima_best['q']})",
        "rmse": rmse(test, arima_pred),
        "mape_%": mape(test, arima_pred),
    }
    plot_fit(train, test, arima_pred,
             f"ARIMA fit on test ({arima_metrics['param']})",
             os.path.join(PLOTS_DIR, "03_arima_fit.png"))

    metrics_df = pd.DataFrame([ma_metrics, arima_metrics]).sort_values("rmse")
    metrics_df.to_excel(os.path.join(RES_DIR, "metrics.xlsx"), index=False)

    best_model = metrics_df.iloc[0]["model"]
    horizons = [0.5, 1.0, 1.5, 2.0]
    horizons_steps = [max(1, int(round(n * h))) for h in horizons]

    full = s.values.astype(float)

    if best_model == "MovingAverage":
        w = best_ma["window"]
        fc_list = []
        for steps in horizons_steps:
            fc = moving_average_forecast(full, steps=steps, window=w)
            fc_list.append((steps, fc))
            plot_forecast(full, fc, f"Forecast MA (window={w}), horizon={steps}",
                          os.path.join(PLOTS_DIR, f"04_forecast_ma_{steps}.png"))
        summary = [{"model": "MovingAverage", "param": f"window={w}", "horizon_steps": steps} for steps, _ in fc_list]
    else:
        order = (int(arima_best["p"]), int(arima_best["d"]), int(arima_best["q"]))
        fit = ARIMA(full, order=order).fit()
        summary = []
        for steps in horizons_steps:
            fc = np.asarray(fit.forecast(steps=steps), dtype=float)
            plot_forecast(full, fc, f"Forecast ARIMA {order}, horizon={steps}",
                          os.path.join(PLOTS_DIR, f"04_forecast_arima_{steps}.png"))
            summary.append({"model": "ARIMA", "param": f"order={order}", "horizon_steps": steps})

    pd.DataFrame(summary).to_excel(os.path.join(RES_DIR, "forecast_horizons.xlsx"), index=False)

    print("DONE")
    print("Series:", SERIES_COL, "n=", n)
    print("Best by RMSE:", metrics_df.iloc[0].to_dict())
    print("Plots:", os.path.abspath(PLOTS_DIR))
    print("Results:", os.path.abspath(RES_DIR))


if __name__ == "__main__":
    main()
