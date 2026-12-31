
"""
Next-day OHLC prediction: LSTM, GRU, XGBoost, LightGBM, Random Forest.
Install:  pip install yfinance pandas numpy scikit-learn xgboost lightgbm tensorflow
Run:      python ohlc_models.py

Price target : next O/H/L/C relative to today's close (one model per field)
Class label  : 1 if tomorrow's X > today's X, else 0   (X = O, H, L or C)
"""
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, mean_absolute_error)

CANDIDATES = ["HINDUNILVR.NS", "NESTLEIND.NS", "ITC.NS", "BRITANNIA.NS",
              "DABUR.NS", "POWERGRID.NS", "TCS.NS", "HDFCBANK.NS"]
START = "2010-01-01"
LOOKBACK = 20
FIELDS = ["Open", "High", "Low", "Close"]
SEED = 42
tf.keras.utils.set_random_seed(SEED)


def load(ticker):
    df = yf.Ticker(ticker).history(start=START, end=str(dt.date.today()),
                                   auto_adjust=True)
    df = df[FIELDS + ["Volume"]].dropna()
    return df[(df.Volume > 0) & (df.High > df.Low)]   # drop holiday/bad rows


def pick_most_stable():
    data, vol = {}, {}
    for t in CANDIDATES:
        df = load(t)
        if len(df) < 2000:
            continue
        data[t] = df
        # volatility from the first 70% only, so the test period isn't used
        vol[t] = df.Close.iloc[:int(len(df) * 0.7)].pct_change().std() * np.sqrt(252)
    if not vol:
        raise SystemExit("No data downloaded. Check internet / yfinance version.")
    print("Annualised volatility:")
    print(pd.Series(vol).sort_values().round(3).to_string())
    best = min(vol, key=vol.get)
    print("\nSelected:", best)
    return best, data[best]


def make_features(df):
    o, h, l, c, v = (df[k] for k in FIELDS + ["Volume"])
    f = pd.DataFrame(index=df.index)
    rng = h - l
    f["close_pos"] = (c - l) / rng            # where the day closed in its range
    f["body"] = (c - o) / rng
    for name, s in zip("ohl", (o, h, l)):
        f[f"{name}_c"] = s / c - 1
    f["range"] = rng / c
    f["gap"] = o / c.shift() - 1
    ret = c.pct_change()
    for k in (0, 1, 2, 3, 5):
        f[f"ret_{k}"] = ret.shift(k)
    for n in (5, 10, 20, 50):
        f[f"sma_{n}"] = c / c.rolling(n).mean() - 1
    for n in (5, 20):
        f[f"std_{n}"] = ret.rolling(n).std()
    up = ret.clip(lower=0).rolling(14).mean()
    down = (-ret.clip(upper=0)).rolling(14).mean()
    f["rsi"] = up / (up + down)
    f["vol_ratio"] = v / v.rolling(20).mean()
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def rnn(layer, n_features):
    m = tf.keras.Sequential([
        tf.keras.Input((LOOKBACK, n_features)),
        layer(48),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    m.compile(tf.keras.optimizers.Adam(0.001), loss="huber")
    return m


def metrics(field, model, pred_ret, c_now, x_now, x_next):
    price = c_now * (1 + pred_ret)
    y, p = (x_next > x_now).astype(int), (price > x_now).astype(int)
    return dict(Field=field, Model=model,
                Accuracy=accuracy_score(y, p),
                Precision=precision_score(y, p, zero_division=0),
                Recall=recall_score(y, p, zero_division=0),
                F1=f1_score(y, p, zero_division=0),
                MAE=mean_absolute_error(x_next, price),
                MAPE_pct=np.mean(np.abs(price / x_next - 1)) * 100)


def main():
    ticker = "HDFCBANK.NS"
    df = load(ticker)
    feats = make_features(df)
    df = df.loc[feats.index]

    # last row has no "tomorrow": keep it aside for the live forecast
    n = len(df) - 1
    i_tr, i_va = int(n * 0.70), int(n * 0.85)
    tr = np.arange(LOOKBACK - 1, i_tr)
    va = np.arange(i_tr, i_va)
    te = np.arange(i_va, n)
    last = np.array([len(df) - 1])

    scaler = StandardScaler().fit(feats.iloc[:i_tr])   # train data only
    X = scaler.transform(feats).astype("float32")

    def seq(idx):
        return np.stack([X[i - LOOKBACK + 1:i + 1] for i in idx])

    S_tr, S_va, S_te, S_last = seq(tr), seq(va), seq(te), seq(last)
    close = df.Close.values
    results, forecast = [], {}

    for field in FIELDS:
        print(f"\nTraining models for {field} ...")
        now = df[field].values
        nxt = df[field].shift(-1).values
        y = nxt / close - 1
        mu, sd = y[tr].mean(), y[tr].std()
        z = ((y - mu) / sd).astype("float32")
        preds, nxt_preds = {}, {}

        rf = RandomForestRegressor(n_estimators=500, max_depth=8,
                                   min_samples_leaf=20, max_features=0.5,
                                   random_state=SEED, n_jobs=-1)
        rf.fit(X[tr], z[tr])

        xg = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.01, max_depth=3,
                              subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
                              early_stopping_rounds=100, random_state=SEED)
        xg.fit(X[tr], z[tr], eval_set=[(X[va], z[va])], verbose=False)

        lg = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.01, num_leaves=15,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=5,
                               random_state=SEED, verbose=-1)
        lg.fit(X[tr], z[tr], eval_set=[(X[va], z[va])],
               callbacks=[lgb.early_stopping(100, verbose=False)])

        for name, m in [("RandomForest", rf), ("XGBoost", xg), ("LightGBM", lg)]:
            preds[name] = m.predict(X[te])
            nxt_preds[name] = m.predict(X[last])

        for name, layer in [("LSTM", tf.keras.layers.LSTM),
                            ("GRU", tf.keras.layers.GRU)]:
            m = rnn(layer, X.shape[1])
            stop = tf.keras.callbacks.EarlyStopping(patience=10,
                                                    restore_best_weights=True)
            m.fit(S_tr, z[tr], validation_data=(S_va, z[va]), epochs=100,
                  batch_size=32, callbacks=[stop], verbose=0)
            preds[name] = m.predict(S_te, verbose=0).ravel()
            nxt_preds[name] = m.predict(S_last, verbose=0).ravel()

        args = (close[te], now[te], nxt[te])
        # baseline: no ML, just the average training-period gap from today's close
        results.append(metrics(field, "Baseline", np.full(len(te), mu), *args))
        for name in preds:
            results.append(metrics(field, name, preds[name] * sd + mu, *args))
            forecast.setdefault(name, {})[field] = (
                close[-1] * (1 + nxt_preds[name][0] * sd + mu))

    res = pd.DataFrame(results)
    res = res.sort_values("Accuracy", ascending=False).reset_index(drop=True)
    print(f"\n=== TEST RESULTS: {ticker}, "
          f"{df.index[te[0]].date()} to {df.index[te[-1] + 1].date()} ===")
    print(res.round(3).to_string(index=False))
    res.to_csv("results.csv", index=False)

    fc = pd.DataFrame(forecast).T[FIELDS]
    fc["High"] = fc[["Open", "High", "Close"]].max(axis=1)  # keep candle valid
    fc["Low"] = fc[["Open", "Low", "Close"]].min(axis=1)
    print(f"\n=== Forecast for the session after {df.index[-1].date()} ===")
    print(fc.round(2).to_string())


if __name__ == "__main__":
    main()





