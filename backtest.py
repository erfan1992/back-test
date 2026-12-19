# -*- coding: utf-8 -*-
"""
بک‌تست استراتژی ایچیموکو + RSI + ATR (منطق signal_bot.py) با قابلیت تست پارامترها

مثال:
    python backtest.py --symbols BTCUSDT ETHUSDT --days 730
    python backtest.py --sl 1.5 --tp 3 --tf 240
    python backtest.py --tf D --days 1500            (کندل روزانه)
    python backtest.py --grid                        (امتحان همه‌ی ترکیب‌های SL/TP)
    python backtest.py --csv-dir ./data              (فایل‌های SYMBOL.csv)

خروجی: summary.txt ، trades.csv ، و در حالت grid فایل grid.csv
"""
import argparse
import glob
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

NOBITEX_BASE = "https://apiv2.nobitex.ir"
TENKAN, KIJUN, SENKOU_B = 9, 26, 52
RSI_PERIOD, RSI_BUY, RSI_SELL = 14, 50, 50
ATR_PERIOD = 14

LOG = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    LOG.append(line)


# ---------- دریافت داده ----------
def fetch_history(symbol, days, tf_res, tf_min):
    end = int(datetime.now(timezone.utc).timestamp())
    start = end - days * 86400
    step = 500 * tf_min * 60
    frames, cur = [], start
    while cur < end:
        to = min(cur + step, end)
        try:
            r = requests.get(
                f"{NOBITEX_BASE}/market/udf/history",
                params={"symbol": symbol, "resolution": tf_res, "from": cur, "to": to},
                headers={"User-Agent": "Backtest/1.0"},
                timeout=30,
            )
            d = r.json() if r.status_code == 200 else {}
        except Exception as e:
            print(f"  [خطا] {symbol}: {e}")
            d = {}
        if d.get("s") == "ok":
            frames.append(pd.DataFrame({
                "time": pd.to_datetime(d["t"], unit="s"),
                "open": d["o"], "high": d["h"], "low": d["l"],
                "close": d["c"], "volume": d["v"],
            }))
        cur = to
        time.sleep(0.25)
    if not frames:
        return None
    df = pd.concat(frames).drop_duplicates("time").set_index("time").sort_index()
    return df.astype(float)


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = "time" if "time" in df.columns else df.columns[0]
    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t):
        df[tcol] = pd.to_datetime(t, unit="ms" if t.iloc[0] > 1e11 else "s")
    else:
        df[tcol] = pd.to_datetime(t)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df.set_index(tcol).sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


# ---------- اندیکاتورها (مثل ربات) ----------
def add_indicators(df):
    h, l, c = df["high"], df["low"], df["close"]
    df["tenkan"] = (h.rolling(TENKAN).max() + l.rolling(TENKAN).min()) / 2
    df["kijun"] = (h.rolling(KIJUN).max() + l.rolling(KIJUN).min()) / 2
    df["sa"] = ((df["tenkan"] + df["kijun"]) / 2).shift(KIJUN)
    df["sb"] = ((h.rolling(SENKOU_B).max() + l.rolling(SENKOU_B).min()) / 2).shift(KIJUN)

    d = c.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    al = (-d).clip(lower=0).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + ag / al.replace(0, np.nan))

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    top = df[["sa", "sb"]].max(axis=1)
    bot = df[["sa", "sb"]].min(axis=1)
    c26 = c.shift(KIJUN)
    buy = (df["tenkan"] > df["kijun"]) & (c > top) & (c > c26) & (df["rsi"] > RSI_BUY)
    sell = (df["tenkan"] < df["kijun"]) & (c < bot) & (c < c26) & (df["rsi"] < RSI_SELL)
    df["sig"] = np.where(buy, 1, np.where(sell, -1, 0))
    return df


# ---------- شبیه‌سازی ----------
def simulate(df, symbol, tp_mult, sl_mult, fee, slip, max_hold):
    idx = df.index
    sig = df["sig"].to_numpy()
    close, high, low, atr = (df[k].to_numpy() for k in ("close", "high", "low", "atr"))
    n = len(df)
    trades, busy_until = [], -1
    for i in range(1, n - 1):
        if i <= busy_until or sig[i] == 0 or sig[i] == sig[i - 1] or np.isnan(atr[i]):
            continue  # فقط سیگنال تازه
        d = int(sig[i])
        entry = close[i]
        tp = entry + d * tp_mult * atr[i]
        sl = entry - d * sl_mult * atr[i]
        last = min(i + max_hold, n - 1)
        exit_px, reason, j_exit = close[last], "time", last
        for j in range(i + 1, last + 1):
            hit_sl = low[j] <= sl if d == 1 else high[j] >= sl
            hit_tp = high[j] >= tp if d == 1 else low[j] <= tp
            if hit_sl:  # اگر هر دو در یک کندل لمس شد، محافظه‌کارانه SL
                exit_px, reason, j_exit = sl, "SL", j
                break
            if hit_tp:
                exit_px, reason, j_exit = tp, "TP", j
                break
        net = d * (exit_px / entry - 1) - 2 * (fee + slip)
        trades.append({
            "symbol": symbol, "side": "BUY" if d == 1 else "SELL",
            "entry_time": idx[i], "exit_time": idx[j_exit],
            "entry": entry, "exit": exit_px, "reason": reason,
            "net_pct": net * 100, "R": net / (sl_mult * atr[i] / entry),
        })
        busy_until = j_exit
    return trades


# ---------- آمار ----------
def metrics(t, risk):
    if t is None or len(t) == 0:
        return dict(n=0, win=np.nan, avgR=np.nan, pf=np.nan, ret=np.nan, dd=np.nan)
    t = t.sort_values("exit_time")
    wins, losses = t[t.R > 0], t[t.R <= 0]
    gl = abs(losses.R.sum())
    pf = wins.R.sum() / gl if gl > 0 else np.inf
    eq = (1 + risk * t.R).cumprod()
    return dict(n=len(t), win=len(wins) / len(t) * 100, avgR=t.R.mean(), pf=pf,
                ret=(eq.iloc[-1] - 1) * 100, dd=(eq / eq.cummax() - 1).min() * 100)


def print_block(t, risk, label):
    m = metrics(t, risk)
    log(f"\n===== {label} =====")
    if m["n"] == 0:
        log("معامله‌ای نبود.")
        return
    log(f"تعداد معاملات      : {m['n']}")
    log(f"Win rate           : {m['win']:.1f}%")
    log(f"میانگین R (خالص)   : {m['avgR']:.3f}")
    log(f"Profit factor      : {m['pf']:.2f}")
    log(f"بازده کل (ریسک {risk*100:.1f}%): {m['ret']:.1f}%")
    log(f"Max drawdown       : {m['dd']:.1f}%")
    log(f"خروج‌ها            : {t.reason.value_counts().to_dict()}")


def save_summary():
    with open("summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))


def run_combo(data, tp, sl, a):
    out = []
    for s, df in data.items():
        out += simulate(df, s, tp, sl, a.fee, a.slip, a.max_hold)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"])
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--tf", default="240", help="240 (4h) / 60 / D (روزانه)")
    ap.add_argument("--csv-dir")
    ap.add_argument("--tp", type=float, default=2.0, help="ضریب ATR برای حد سود")
    ap.add_argument("--sl", type=float, default=1.0, help="ضریب ATR برای حد ضرر")
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slip", type=float, default=0.0005)
    ap.add_argument("--risk", type=float, default=0.01)
    ap.add_argument("--max-hold", type=int, default=100)
    ap.add_argument("--split", type=float, default=0.7)
    ap.add_argument("--grid", action="store_true", help="امتحان ترکیب‌های مختلف SL/TP")
    a = ap.parse_args()

    tf_res = "D" if a.tf.upper() in ("D", "1D") else str(int(a.tf))
    tf_min = 1440 if tf_res == "D" else int(tf_res)

    raw = {}
    if a.csv_dir:
        for p in glob.glob(os.path.join(a.csv_dir, "*.csv")):
            raw[os.path.splitext(os.path.basename(p))[0].upper()] = load_csv(p)
    else:
        for s in a.symbols:
            print(f"دریافت {s} ...")
            df = fetch_history(s, a.days, tf_res, tf_min)
            if df is not None:
                raw[s] = df

    data = {}
    for s, df in raw.items():
        if len(df) < 120:
            log(f"{s}: داده کافی نیست ({len(df)} کندل)")
            continue
        data[s] = add_indicators(df.copy())
        log(f"{s}: {len(df)} کندل")
    if not data:
        log("داده‌ای دریافت نشد.")
        save_summary()
        return

    t0 = min(d.index[0] for d in data.values())
    t1 = max(d.index[-1] for d in data.values())
    cut = t0 + (t1 - t0) * a.split
    log(f"تایم‌فریم: {tf_res} | کارمزد هر طرف: {a.fee*100:.2f}% | اسلیپیج: {a.slip*100:.2f}%")
    log(f"آموزش تا {cut:%Y-%m-%d} | آزمایش (خارج از نمونه) بعد از آن")

    # ----- اجرای پارامتر اصلی -----
    t = run_combo(data, a.tp, a.sl, a)
    if t.empty:
        log("هیچ معامله‌ای ساخته نشد.")
        save_summary()
        return
    t = t.sort_values("entry_time")
    t.to_csv("trades.csv", index=False)
    log(f"\n######## SL={a.sl} ATR | TP={a.tp} ATR ########")
    print_block(t, a.risk, "کل داده")
    print_block(t[t.entry_time <= cut], a.risk, "آموزش")
    print_block(t[t.entry_time > cut], a.risk, "آزمایش (خارج از نمونه)")
    log("\nمیانگین R به ازای هر ارز:")
    log(t.groupby("symbol").R.agg(["count", "mean"]).round(3).to_string())

    # ----- جستجوی پارامتر -----
    if a.grid:
        rows = []
        for sl in (1.0, 1.5, 2.0, 3.0):
            for tp in (2.0, 3.0, 4.0, 6.0):
                g = run_combo(data, tp, sl, a)
                if g.empty:
                    continue
                m_all = metrics(g, a.risk)
                m_is = metrics(g[g.entry_time <= cut], a.risk)
                m_os = metrics(g[g.entry_time > cut], a.risk)
                rows.append(dict(
                    SL=sl, TP=tp, n=m_all["n"], win=round(m_all["win"], 1),
                    R_all=round(m_all["avgR"], 3), PF_all=round(m_all["pf"], 2),
                    R_is=round(m_is["avgR"], 3), R_oos=round(m_os["avgR"], 3),
                    PF_oos=round(m_os["pf"], 2), ret_oos=round(m_os["ret"], 1),
                    dd_oos=round(m_os["dd"], 1)))
        gdf = pd.DataFrame(rows).sort_values("R_oos", ascending=False)
        gdf.to_csv("grid.csv", index=False)
        log("\n######## جدول ترکیب‌های SL/TP (مرتب‌شده بر اساس R خارج از نمونه) ########")
        log("R_is = میانگین R آموزش | R_oos = میانگین R آزمایش | PF_oos = profit factor آزمایش")
        log(gdf.to_string(index=False))
        good = gdf[(gdf.R_is > 0) & (gdf.R_oos > 0)]
        log(f"\nترکیب‌هایی که هم آموزش و هم آزمایش مثبت‌ان: {len(good)} از {len(gdf)}")
        log("هشدار: هر چه ترکیب بیشتری امتحان کنی، شانس پیدا کردن یک نتیجه‌ی خوشبینانه‌ی اتفاقی بیشتره.")

    save_summary()


if __name__ == "__main__":
    main()
