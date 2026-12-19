# -*- coding: utf-8 -*-
"""
بک‌تست استراتژی ایچیموکو + RSI + ATR (همان منطق signal_bot.py)

نصب:   pip install pandas numpy requests
اجرا:
    python backtest.py --symbols BTCUSDT ETHUSDT SOLUSDT --days 730
    python backtest.py --csv-dir ./data            (فایل‌های SYMBOL.csv با ستون‌های time,open,high,low,close,volume)
گزینه‌ها:
    --fee 0.001       کارمزد هر طرف معامله (۰٫۱٪)
    --slip 0.0005     اسلیپیج هر طرف (۰٫۰۵٪)
    --risk 0.01       ریسک هر معامله از سرمایه (برای منحنی سرمایه)
    --max-hold 100    حداکثر تعداد کندل نگهداری (بعدش خروج با close)
    --split 0.7       نسبت بازه‌ی آموزش به آزمایش (بر اساس زمان ورود)
خروجی: آمار در ترمینال + فایل trades.csv
خلاصه در summary.txt هم ذخیره می‌شود (تلگرام فقط اگر توکن تنظیم باشد، اختیاری).
"""
import argparse
import glob
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests


LOG = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    LOG.append(line)


def send_telegram():
    """خلاصه و فایل trades.csv را به تلگرام می‌فرستد (اگر توکن تنظیم شده باشد)."""
    with open("summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    text = "\n".join(LOG)[-3900:]
    base = f"https://api.telegram.org/bot{token}"
    requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)
    if os.path.exists("trades.csv"):
        with open("trades.csv", "rb") as f:
            requests.post(f"{base}/sendDocument", data={"chat_id": chat},
                          files={"document": f}, timeout=60)


NOBITEX_BASE = "https://apiv2.nobitex.ir"
TF_MIN = 240
TENKAN, KIJUN, SENKOU_B = 9, 26, 52
RSI_PERIOD, RSI_BUY, RSI_SELL = 14, 50, 50
ATR_PERIOD, TP_MULT, SL_MULT = 14, 2.0, 1.0


# ---------- دریافت داده ----------
def fetch_history(symbol, days):
    """کندل‌های ۴ ساعته را تکه‌تکه (۵۰۰ تایی) از نوبیتکس می‌گیرد."""
    end = int(datetime.now(timezone.utc).timestamp())
    start = end - days * 86400
    step = 500 * TF_MIN * 60
    frames, cur = [], start
    while cur < end:
        to = min(cur + step, end)
        try:
            r = requests.get(
                f"{NOBITEX_BASE}/market/udf/history",
                params={"symbol": symbol, "resolution": str(TF_MIN), "from": cur, "to": to},
                headers={"User-Agent": "Backtest/1.0"},
                timeout=30,
            )
            d = r.json() if r.status_code == 200 else {}
        except Exception as e:
            log(f"  [خطا] {symbol}: {e}")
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
        unit = "ms" if t.iloc[0] > 1e11 else "s"
        df[tcol] = pd.to_datetime(t, unit=unit)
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
def simulate(df, symbol, fee, slip, max_hold):
    o = df.to_dict("list")
    idx = df.index
    sig, close, high, low, atr = (np.asarray(o[k]) for k in ("sig", "close", "high", "low", "atr"))
    n = len(df)
    trades, busy_until = [], -1
    for i in range(1, n - 1):
        if i <= busy_until or sig[i] == 0 or sig[i] == sig[i - 1] or np.isnan(atr[i]):
            continue  # فقط سیگنال تازه
        d = int(sig[i])
        entry = close[i]
        tp = entry + d * TP_MULT * atr[i]
        sl = entry - d * SL_MULT * atr[i]
        exit_px, reason, j_exit = close[min(i + max_hold, n - 1)], "time", min(i + max_hold, n - 1)
        for j in range(i + 1, min(i + max_hold, n - 1) + 1):
            hit_sl = low[j] <= sl if d == 1 else high[j] >= sl
            hit_tp = high[j] >= tp if d == 1 else low[j] <= tp
            if hit_sl:  # اگر هر دو در یک کندل لمس شد، محافظه‌کارانه SL
                exit_px, reason, j_exit = sl, "SL", j
                break
            if hit_tp:
                exit_px, reason, j_exit = tp, "TP", j
                break
        gross = d * (exit_px / entry - 1)
        net = gross - 2 * (fee + slip)
        sl_pct = SL_MULT * atr[i] / entry
        trades.append({
            "symbol": symbol, "side": "BUY" if d == 1 else "SELL",
            "entry_time": idx[i], "exit_time": idx[j_exit],
            "entry": entry, "exit": exit_px, "reason": reason,
            "net_pct": net * 100, "R": net / sl_pct,
        })
        busy_until = j_exit
    return trades


# ---------- آمار ----------
def stats(t, risk, label):
    if t.empty:
        log(f"\n[{label}] معامله‌ای نبود.")
        return
    t = t.sort_values("exit_time")
    wins, losses = t[t.R > 0], t[t.R <= 0]
    pf = wins.R.sum() / abs(losses.R.sum()) if len(losses) and losses.R.sum() != 0 else float("inf")
    eq = (1 + risk * t.R).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    log(f"\n===== {label} =====")
    log(f"تعداد معاملات      : {len(t)}")
    log(f"Win rate           : {len(wins) / len(t) * 100:.1f}%")
    log(f"میانگین R (خالص)   : {t.R.mean():.3f}")
    log(f"Profit factor      : {pf:.2f}")
    log(f"بازده کل (ریسک {risk*100:.1f}%): {(eq.iloc[-1] - 1) * 100:.1f}%")
    log(f"Max drawdown       : {dd * 100:.1f}%")
    log(f"خروج‌ها            : {t.reason.value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"])
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--csv-dir")
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slip", type=float, default=0.0005)
    ap.add_argument("--risk", type=float, default=0.01)
    ap.add_argument("--max-hold", type=int, default=100)
    ap.add_argument("--split", type=float, default=0.7)
    a = ap.parse_args()

    data = {}
    if a.csv_dir:
        for p in glob.glob(os.path.join(a.csv_dir, "*.csv")):
            data[os.path.splitext(os.path.basename(p))[0].upper()] = load_csv(p)
    else:
        for s in a.symbols:
            log(f"دریافت {s} ...")
            df = fetch_history(s, a.days)
            if df is not None:
                data[s] = df

    all_trades = []
    for s, df in data.items():
        if len(df) < 120:
            log(f"{s}: داده کافی نیست ({len(df)} کندل)")
            continue
        tr = simulate(add_indicators(df.copy()), s, a.fee, a.slip, a.max_hold)
        log(f"{s}: {len(df)} کندل، {len(tr)} معامله")
        all_trades += tr

    if not all_trades:
        log("هیچ معامله‌ای ساخته نشد.")
        send_telegram()
        return
    t = pd.DataFrame(all_trades).sort_values("entry_time")
    t.to_csv("trades.csv", index=False)

    stats(t, a.risk, "کل داده")
    cut = t.entry_time.quantile(a.split)
    stats(t[t.entry_time <= cut], a.risk, f"آموزش (تا {cut:%Y-%m-%d})")
    stats(t[t.entry_time > cut], a.risk, "آزمایش (خارج از نمونه)")
    log("\nنتیجه به ازای هر ارز (میانگین R):")
    log(t.groupby("symbol").R.agg(["count", "mean"]).round(3).to_string())
    log("\nلیست کامل معاملات در trades.csv ذخیره شد.")
    send_telegram()


if __name__ == "__main__":
    main()
