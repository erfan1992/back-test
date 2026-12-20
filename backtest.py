"""
Backtest for Smart Radar bot with fixed risk:reward (default 1:2).

Usage (put next to your bot file):
    python backtest.py <bot_module_name> [SYMBOL1,SYMBOL2,...]
Example:
    python backtest.py smart_radar
    python backtest.py smart_radar XAUUSD,EURUSD,BTCUSD

Logic: replays the bot's own functions bar by bar (breakout -> new extreme ->
first confirmed opposite pivot = signal). Entry = open of the bar after the
signal. SL = confirming pivot (or ATR). TP = RR x risk.
If SL and TP are both touched in the same bar, SL is assumed (conservative).
"""
import sys
import importlib
import logging
import numpy as np
import pandas as pd
import yfinance as yf

def find_bot_module():
    """Find the .py file in this folder that holds the bot (has confirmed_pivots)."""
    from pathlib import Path
    here = Path(__file__).resolve().parent
    for f in sorted(here.glob("*.py")):
        if f.name == Path(__file__).name:
            continue
        try:
            if "def confirmed_pivots" in f.read_text(encoding="utf-8"):
                return f.stem
        except Exception:
            pass
    raise SystemExit("Bot file not found next to backtest.py")


_arg1 = sys.argv[1].strip() if len(sys.argv) > 1 else ""
BOT_MODULE = _arg1 if _arg1 and _arg1 != "auto" else find_bot_module()
ONLY = ([s.strip() for s in sys.argv[2].split(",") if s.strip()] or None) if len(sys.argv) > 2 else None

RR = 2.0
SL_MODE = "pivot"        # "pivot" = confirming swing pivot, "atr" = ATR based
ATR_SL_MULT = 1.5        # used only when SL_MODE == "atr"
MAX_HOLD_BARS = 200      # ~2 days on 15m, then close at market
WINDOW = 400             # bars given to pivot/structure detection each step
MIN_RISK_ATR = 0.2       # skip trades with absurdly tight/wide stops
MAX_RISK_ATR = 4.0

logging.disable(logging.CRITICAL)
bot = importlib.import_module(BOT_MODULE)


def clean(df):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in cols):
        return None
    df = df[cols].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated(keep="last")].sort_index()


def download(ticker, period, interval):
    return clean(yf.download(ticker, period=period, interval=interval,
                             auto_adjust=False, progress=False, threads=False))


def htf_frame(ticker):
    df = download(ticker, "730d", "1h")
    if df is None:
        return None
    return df.resample("4h", label="left", closed="left").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum"}).dropna(subset=["Open", "High", "Low", "Close"])


def sr_from(df4):
    if df4 is None or len(df4) < 30:
        return None
    highs, lows = bot.confirmed_pivots(df4, left=2, right=2)
    if len(highs) < 3 or len(lows) < 3:
        return None
    hs, ls = highs[-3:], lows[-3:]
    return {
        "timeframe": "4h",
        "res_high": float(np.max([p["price"] for p in hs])),
        "res_low": float(np.min([p["price"] for p in hs])),
        "sup_high": float(np.max([p["price"] for p in ls])),
        "sup_low": float(np.min([p["price"] for p in ls])),
    }


def simulate(df, start, direction, entry, sl, tp):
    risk = abs(entry - sl)
    end = min(start + MAX_HOLD_BARS, len(df))
    for k in range(start, end):
        hi, lo = float(df["High"].iloc[k]), float(df["Low"].iloc[k])
        if direction == "BUY":
            if lo <= sl:
                return -1.0, k, "SL"
            if hi >= tp:
                return RR, k, "TP"
        else:
            if hi >= sl:
                return -1.0, k, "SL"
            if lo <= tp:
                return RR, k, "TP"
    k = end - 1
    close = float(df["Close"].iloc[k])
    r = (close - entry) / risk if direction == "BUY" else (entry - close) / risk
    return r, k, "TIMEOUT"


def advance(setup, highs, lows):
    """Same state machine as the bot. Returns (side, pivot) when confirmed."""
    if setup["direction"] == "LONG":
        if setup["phase"] == "WAIT_HIGHER_HIGH":
            c = [p for p in bot.get_pivots_after(highs, setup["breakout_time"])
                 if p["price"] > setup["breakout_close"]]
            if c:
                setup["phase"] = "WAIT_FIRST_CONFIRMED_LOW"
                setup["extreme_time"] = c[-1]["time"]
        else:
            nl = bot.get_pivots_after(lows, setup["extreme_time"])
            if nl:
                return "BUY", nl[0]
    else:
        if setup["phase"] == "WAIT_LOWER_LOW":
            c = [p for p in bot.get_pivots_after(lows, setup["breakout_time"])
                 if p["price"] < setup["breakout_close"]]
            if c:
                setup["phase"] = "WAIT_FIRST_CONFIRMED_HIGH"
                setup["extreme_time"] = c[-1]["time"]
        else:
            nh = bot.get_pivots_after(highs, setup["extreme_time"])
            if nh:
                return "SELL", nh[0]
    return None


def backtest_symbol(symbol, ticker):
    df = download(ticker, "60d", bot.INTERVAL)      # yfinance limit for 15m
    df4 = htf_frame(ticker)
    if df is None or len(df) < bot.MIN_BARS + 10:
        print(f"{symbol}: no data")
        return []
    df = bot.add_indicators(df)
    ends = (df4.index + pd.Timedelta(hours=4)) if df4 is not None else None
    sr_cache = {}
    bar_td = df.index[1] - df.index[0]

    trades, setup, busy_until, used = [], None, -1, set()
    for i in range(bot.MIN_BARS, len(df) - 1):
        if i <= busy_until:
            continue
        now = df.index[i]
        w = df.iloc[max(0, i - WINDOW + 1): i + 1]
        highs, lows = bot.confirmed_pivots(w)

        if setup and (now - setup["t0"]).total_seconds() > bot.MAX_SETUP_AGE_HOURS * 3600:
            setup = None

        if setup:
            res = advance(setup, highs, lows)
            if not res:
                continue
            side, pivot = res
            setup = None
            entry = float(df["Open"].iloc[i + 1])
            atr = float(df["ATR"].iloc[i])
            if SL_MODE == "pivot":
                sl = float(pivot["price"])
            else:
                sl = entry - ATR_SL_MULT * atr if side == "BUY" else entry + ATR_SL_MULT * atr
            risk = entry - sl if side == "BUY" else sl - entry
            if not np.isfinite(atr) or risk <= 0 or not (MIN_RISK_ATR * atr <= risk <= MAX_RISK_ATR * atr):
                continue
            tp = entry + RR * risk if side == "BUY" else entry - RR * risk
            r, k, why = simulate(df, i + 1, side, entry, sl, tp)
            busy_until = k
            trades.append({"symbol": symbol, "side": side, "time": df.index[i + 1],
                           "entry": entry, "sl": sl, "tp": tp, "R": r, "exit": why})
            continue

        sr = None
        if ends is not None:
            pos = int(ends.searchsorted(now + bar_td, side="right"))
            if pos not in sr_cache:
                sr_cache[pos] = sr_from(df4.iloc[max(0, pos - 150):pos])
            sr = sr_cache[pos]
        structure = bot.detect_structure(w, highs, lows, sr)
        new = bot.find_new_breakout(w, structure)
        if new:
            key = (new["direction"], new["breakout_time"])
            if key not in used:
                used.add(key)
                new["t0"] = now
                setup = new
    print(f"{symbol}: {len(trades)} trades")
    return trades


def stats(tr):
    if tr.empty:
        return {"trades": 0}
    r = tr["R"].to_numpy()
    eq = np.cumsum(r)
    dd = (np.maximum.accumulate(eq) - eq).max()
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": len(r), "win%": round(100 * (r > 0).mean(), 1),
            "avgR": round(r.mean(), 3), "totalR": round(r.sum(), 2),
            "PF": round(pos / neg, 2) if neg > 0 else np.inf,
            "maxDD_R": round(dd, 2)}


def main():
    all_tr = []
    for symbol, ticker in bot.SYMBOLS.items():
        if ONLY and symbol not in ONLY:
            continue
        try:
            all_tr += backtest_symbol(symbol, ticker)
        except Exception as exc:
            print(f"{symbol}: error {exc}")
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("No trades.")
        return
    tr.to_csv("trades.csv", index=False)
    print("\n=== Overall (RR 1:%g, break-even win rate %.1f%%) ===" % (RR, 100 / (1 + RR)))
    print(stats(tr))
    print("\n=== Per symbol ===")
    print(pd.DataFrame({s: stats(g) for s, g in tr.groupby("symbol")}).T.to_string())
    print("\n=== Per side ===")
    print(pd.DataFrame({s: stats(g) for s, g in tr.groupby("side")}).T.to_string())
    print("\nTrades saved to trades.csv")


if __name__ == "__main__":
    main()
