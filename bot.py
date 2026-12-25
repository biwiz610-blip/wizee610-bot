import os
import json
import math
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# ==========================================
# CONFIGURATION (Matches Pine Script Inputs)
# ==========================================
SYMBOL = os.getenv("SYMBOL", "GC=F")          # GC=F (Gold Futures), EURUSD=X, BTC-USD, etc.
DISPLAY_NAME = os.getenv("DISPLAY_NAME", "XAUUSD")
ASSET_TYPE = os.getenv("ASSET_TYPE", "gold")  # "gold", "forex", or "crypto"
MINTICK = float(os.getenv("MINTICK", "0.01"))

BALANCE = float(os.getenv("BALANCE", "1000.0"))
RISK_PCT = float(os.getenv("RISK_PCT", "1.0"))
COST_TICKS = float(os.getenv("COST_TICKS", "0.0"))

# Strategy Settings
MODE = "Trend flip"          # "Both", "Trend flip", "Liquidity sweep"
ONE_PER_TREND = True
GAP_SKIP = True
ATR_LEN = 10
SWEEP_LEN = 5
MS_LEN = 3
EMA_LEN = 50
DELTA_LEN = 5
VOL_LEN = 20
DBL_TOL = 0.3
DBL_LIFE = 30
HUGE_MULT = 2.0

SL_BUF = 0.15
MIN_RISK = 0.5
MAX_RISK = 3.0
USE_BE = True
REV_EXIT = True
USE_TRAIL_SL = True
TRAIL_MULT = 2.0
USE_RE = True
PB_LEN = 20
USE_SR = True
SR_LEN = 10
SR_DIST = 1.0
USE_LOCK = True

STATE_FILE = "state.json"
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def send_telegram(text: str):
    if not TG_TOKEN or not TG_CHAT_ID:
        print(f"[TELEGRAM DRY RUN]\n{text}\n")
        return
    url = f"https://telegram.org{TG_TOKEN}/sendMessage"
    payload = {"chat_id": TG_CHAT_ID, "text": text}
    try:
        r = requests.post(url, json=payload, timeout=15)
        r.raise_for_status()
    except Exception as e:
        print(f"Telegram error: {e}")


def round_mintick(val: float) -> float:
    return round(round(val / MINTICK) * MINTICK, 6)


def fmt_px(val: float) -> str:
    decimals = max(0, -int(math.floor(math.log10(MINTICK)))) if MINTICK < 1 else 2
    return f"{val:.{decimals}f}"


def calc_lots(dist: float) -> str:
    if dist <= 0:
        return "-"
    lot_units = 100.0 if ASSET_TYPE == "gold" else 100000.0 if ASSET_TYPE == "forex" else 1.0
    raw = (BALANCE * (RISK_PCT / 100.0)) / (dist * lot_units)
    lots = math.floor(raw * 100) / 100
    return "Below 0.01, skip" if lots < 0.01 else f"{lots:.2f}"


def compute_rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def compute_atr(df: pd.DataFrame, length: int) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    return compute_rma(tr, length)


def compute_adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = compute_atr(df, length)
    plus_di = 100 * compute_rma(pd.Series(plus_dm, index=df.index), length) / atr
    minus_di = 100 * compute_rma(pd.Series(minus_dm, index=df.index), length) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return compute_rma(dx.fillna(0), length)


def compute_ratchet_trail(df: pd.DataFrame, length: int, mult: float):
    atr = compute_atr(df, length).values
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    hl2 = (high + low) / 2.0

    n = len(df)
    t_line = np.full(n, np.nan)
    t_dir = np.ones(n, dtype=int)

    up = np.nan
    dn = np.nan
    direction = 1

    for i in range(n):
        if np.isnan(atr[i]):
            continue
        u = hl2[i] - mult * atr[i]
        d = hl2[i] + mult * atr[i]
        if i > 0 and not np.isnan(up) and close[i - 1] > up:
            u = max(u, up)
        if i > 0 and not np.isnan(dn) and close[i - 1] < dn:
            d = min(d, dn)

        if direction == 1 and close[i] < u:
            direction = -1
        elif direction == -1 and close[i] > d:
            direction = 1

        up = u
        dn = d
        t_line[i] = u if direction == 1 else d
        t_dir[i] = direction

    return pd.Series(t_line, index=df.index), pd.Series(t_dir, index=df.index)


def fetch_candles(tf_minutes: int) -> pd.DataFrame:
    if tf_minutes == 5:
        df = yf.download(SYMBOL, period="5d", interval="5m", progress=False)
    elif tf_minutes == 15:
        df = yf.download(SYMBOL, period="10d", interval="15m", progress=False)
    elif tf_minutes == 60:
        df = yf.download(SYMBOL, period="30d", interval="60m", progress=False)
    else:
        df = yf.download(SYMBOL, period="60d", interval="60m", progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    # Drop currently forming (unconfirmed) bar
    now_utc = datetime.now(timezone.utc)
    if len(df) > 1:
        last_ts = df.index[-1]
        if (now_utc - last_ts).total_seconds() < tf_minutes * 60:
            df = df.iloc[:-1]

    if tf_minutes == 240:
        df = df.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()

    return df


def resample_htf(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return df.resample(rule).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()


# ==========================================
# CORE PINE SCRIPT ENGINE PER TIMEFRAME
# ==========================================
def evaluate_timeframe(tf_label: str, tf_min: int, state: dict) -> dict:
    # Intraday Preset Overrides (5m vs 15m)
    is5 = (tf_min == 5)
    min_score = 4 if is5 else 3
    cooldown = 6 if is5 else 3
    atr_mult = 3.0 if is5 else 2.5
    adx_min = 20.0
    max_dist = 2.5
    rr1, rr2, rr3 = 1.0, 1.5, 2.5
    htf_rule = "20min" if is5 else "60min"
    lock_min = 60 if is5 else 240
    use_sess = (ASSET_TYPE != "crypto")

    df = fetch_candles(tf_min)
    if len(df) < 120:
        print(f"[{tf_label}] Not enough candles.")
        return state

    # Indicators
    df["atr14"] = compute_atr(df, 14)
    df["ema"] = df["Close"].ewm(span=EMA_LEN, adjust=False).mean()
    df["pb_ema"] = df["Close"].ewm(span=PB_LEN, adjust=False).mean()
    df["adx"] = compute_adx(df, 14)
    df["tLine"], df["tDir"] = compute_ratchet_trail(df, ATR_LEN, atr_mult)

    # Non-repainting HTF Trail (4x chart)
    df_htf = resample_htf(df, htf_rule)
    h_line, h_dir = compute_ratchet_trail(df_htf, ATR_LEN, atr_mult)
    df_htf["hDir_shifted"] = h_dir.shift(1)
    df["hDir"] = df_htf["hDir_shifted"].reindex(df.index, method="ffill")

    # Non-repainting Lock TF Trail (60m for 5m, 240m for 15m)
    df_lock = fetch_candles(lock_min)
    _, l_dir = compute_ratchet_trail(df_lock, ATR_LEN, atr_mult)
    df_lock["lDir_shifted"] = l_dir.shift(1)
    df["lockDir"] = df_lock["lDir_shifted"].reindex(df.index, method="ffill")

    # Delta & Volume
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    clv = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / rng).fillna(0.0)
    vol = df["Volume"].fillna(0.0)
    eff_vol = np.where(vol > 0, vol, 1.0)
    df["delta"] = pd.Series(clv * eff_vol, index=df.index).ewm(span=DELTA_LEN, adjust=False).mean()
    df["volAvg"] = vol.rolling(VOL_LEN).mean()

    # Run bar-by-bar state machine over recent history to align pivots & structure
    n = len(df)
    sweep_hi_levels, sweep_lo_levels = [], []
    sr_hi_levels, sr_lo_levels = [], []
    last_ph, last_pl, ms_trend = np.nan, np.nan, 0
    prev_sph, prev_spl = np.nan, np.nan
    dbl_top_bar, dbl_bot_bar = -999, -999

    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values
    closes = df["Close"].values
    atrs = df["atr14"].values
    emas = df["ema"].values
    pb_emas = df["pb_ema"].values
    adxs = df["adx"].values
    t_lines = df["tLine"].values
    t_dirs = df["tDir"].values
    h_dirs = df["hDir"].values
    lock_dirs = df["lockDir"].values
    deltas = df["delta"].values
    vols = vol.values
    vol_avgs = df["volAvg"].values
    times = df.index

    # Restore trade state from JSON
    pos = state.get("pos", 0)
    entry = state.get("entry", 0.0)
    sl = state.get("sl", 0.0)
    risk = state.get("risk", 0.0)
    tp1 = state.get("tp1", 0.0)
    tp2 = state.get("tp2", 0.0)
    tp3 = state.get("tp3", 0.0)
    hits = state.get("hits", 0)
    banked = state.get("banked", 0.0)
    lots = state.get("lots", "-")
    sent_sl = state.get("sent_sl", 0.0)
    last_sig = state.get("last_sig", 0)
    armed = state.get("armed", 0)
    re_used = state.get("re_used", False)
    bars_since_entry = state.get("bars_since_entry", 999)
    bars_since_arm = state.get("bars_since_arm", 999)
    last_processed_ts = state.get("last_processed_ts", "")

    # Warm up historical pivots/structure up to the last confirmed bar
    start_idx = max(EMA_LEN, VOL_LEN, 20)
    for i in range(start_idx, n):
        is_latest_bar = (i == n - 1)
        bar_ts_str = times[i].isoformat()

        # Skip if we already processed this exact bar in a previous GitHub Actions run
        if is_latest_bar and bar_ts_str == last_processed_ts:
            print(f"[{tf_label}] Bar {bar_ts_str} already processed. Skipping.")
            return state

        # 1. Liquidity Sweeps
        sweep_high = False
        for lv in sweep_hi_levels[:]:
            if highs[i] > lv:
                sweep_hi_levels.remove(lv)
                if opens[i] <= lv and closes[i] < lv:
