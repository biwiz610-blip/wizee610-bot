import os
import json
import math
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

BALANCE = float(os.getenv("BALANCE", "1000.0"))
RISK_PCT = float(os.getenv("RISK_PCT", "1.0"))
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "-5037599791")
FORCE_PING = os.getenv("FORCE_PING", "false").lower() == "true"
STATE_FILE = "state.json"

PAIRS = [
    {"yf": "GC=F",     "name": "XAUUSD", "type": "gold",   "mintick": 0.01,    "contract": 100.0},
    {"yf": "BTC-USD",  "name": "BTCUSD", "type": "crypto", "mintick": 0.01,    "contract": 1.0},
    {"yf": "EURUSD=X", "name": "EURUSD", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
    {"yf": "GBPUSD=X", "name": "GBPUSD", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
    {"yf": "USDJPY=X", "name": "USDJPY", "type": "forex",  "mintick": 0.001,   "contract": 100000.0},
    {"yf": "USDCHF=X", "name": "USDCHF", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
    {"yf": "AUDUSD=X", "name": "AUDUSD", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
    {"yf": "USDCAD=X", "name": "USDCAD", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
    {"yf": "NZDUSD=X", "name": "NZDUSD", "type": "forex",  "mintick": 0.00001, "contract": 100000.0},
]

MODE = "Trend flip"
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
def send_telegram(text: str):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("Missing TG_TOKEN or TG_CHAT_ID")
        return
    url = "https://" + "api.telegram.org/bot" + TG_TOKEN.strip() + "/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID.strip(), "text": text}, timeout=15)
        if not r.ok:
            print("Telegram API response:", r.text)
        r.raise_for_status()
        print("Telegram alert sent!")
    except Exception as e:
        print("Telegram error:", e)

    except Exception as e:
        print("Telegram error:", e)

def round_mintick(val: float, mintick: float) -> float:
    return round(round(val / mintick) * mintick, 6)

def fmt_px(val: float, mintick: float) -> str:
    decimals = max(0, -int(math.floor(math.log10(mintick)))) if mintick < 1 else 2
    return f"{val:.{decimals}f}"

def calc_lots(dist: float, contract: float, pair_name: str, close_px: float) -> str:
    if dist <= 0:
        return "-"
    fx_to_usd = (1.0 / close_px) if (pair_name.startswith("USD") and close_px > 0) else 1.0
    raw = (BALANCE * (RISK_PCT / 100.0)) / (dist * contract * fx_to_usd)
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
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    hl2 = (high + low) / 2.0
    n = len(df)
    t_line, t_dir = np.full(n, np.nan), np.ones(n, dtype=int)
    up, dn, direction = np.nan, np.nan, 1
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
        up, dn = u, d
        t_line[i] = u if direction == 1 else d
        t_dir[i] = direction
    return pd.Series(t_line, index=df.index), pd.Series(t_dir, index=df.index)

def fetch_candles(yf_symbol: str, tf_minutes: int) -> pd.DataFrame:
    try:
        p = "5d" if tf_minutes == 5 else ("10d" if tf_minutes == 15 else ("30d" if tf_minutes == 60 else "60d"))
        iv = "5m" if tf_minutes == 5 else ("15m" if tf_minutes == 15 else "60m")
        df = yf.download(yf_symbol, period=p, interval=iv, progress=False)
    except Exception as e:
        print(f"[{yf_symbol} {tf_minutes}m] Download error:", e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    if len(df) > 1 and (datetime.now(timezone.utc) - df.index[-1]).total_seconds() < tf_minutes * 60:
        df = df.iloc[:-1]
    if tf_minutes == 240 and not df.empty:
        df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return df

def resample_htf(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()

def evaluate_pair_timeframe(pair: dict, tf_label: str, tf_min: int, state: dict) -> dict:
    yf_sym, disp_name, asset_type = pair["yf"], pair["name"], pair["type"]
    mintick, contract = pair["mintick"], pair["contract"]
    is5 = (tf_min == 5)
    min_score, cooldown, atr_mult = (4, 6, 3.0) if is5 else (3, 3, 2.5)
    adx_min, max_dist = 20.0, 2.5
    rr1, rr2, rr3 = 1.0, 1.5, 2.5
    htf_rule = "20min" if is5 else "60min"
    lock_min = 60 if is5 else 240
    use_sess = (asset_type != "crypto")

    df = fetch_candles(yf_sym, tf_min)
    if len(df) < 120:
        print(f"[{disp_name} {tf_label}] Not enough candles ({len(df)}).")
        return state

    df["atr14"] = compute_atr(df, 14)
    df["ema"] = df["Close"].ewm(span=EMA_LEN, adjust=False).mean()
    df["pb_ema"] = df["Close"].ewm(span=PB_LEN, adjust=False).mean()
    df["adx"] = compute_adx(df, 14)
    df["tLine"], df["tDir"] = compute_ratchet_trail(df, ATR_LEN, atr_mult)

    df_htf = resample_htf(df, htf_rule)
    _, h_dir = compute_ratchet_trail(df_htf, ATR_LEN, atr_mult)
    df["hDir"] = h_dir.shift(1).reindex(df.index, method="ffill")

    df_lock = fetch_candles(yf_sym, lock_min)
    if not df_lock.empty:
        _, l_dir = compute_ratchet_trail(df_lock, ATR_LEN, atr_mult)
        df["lockDir"] = l_dir.shift(1).reindex(df.index, method="ffill")
    else:
        df["lockDir"] = 0

    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    clv = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / rng).fillna(0.0)
    vol = df["Volume"].fillna(0.0)
    df["delta"] = pd.Series(clv * np.where(vol > 0, vol, 1.0), index=df.index).ewm(span=DELTA_LEN, adjust=False).mean()
    df["volAvg"] = vol.rolling(VOL_LEN).mean()

    n = len(df)
    sweep_hi, sweep_lo, sr_hi, sr_lo = [], [], [], []
    last_ph, last_pl, ms_trend = np.nan, np.nan, 0
    prev_sph, prev_spl = np.nan, np.nan
    dbl_top_bar, dbl_bot_bar = -999, -999

    highs, lows, opens, closes = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    atrs, emas, pb_emas, adxs = df["atr14"].values, df["ema"].values, df["pb_ema"].values, df["adx"].values
    t_lines, t_dirs, h_dirs, lock_dirs = df["tLine"].values, df["tDir"].values, df["hDir"].values, df["lockDir"].values
    deltas, vols, vol_avgs, times = df["delta"].values, vol.values, df["volAvg"].values, df.index

    pos = state.get("pos", 0)
    entry, sl, risk = state.get("entry", 0.0), state.get("sl", 0.0), state.get("risk", 0.0)
    tp1, tp2, tp3 = state.get("tp1", 0.0), state.get("tp2", 0.0), state.get("tp3", 0.0)
    hits, banked = state.get("hits", 0), state.get("banked", 0.0)
    lots, sent_sl = state.get("lots", "-"), state.get("sent_sl", 0.0)
    last_sig, armed, re_used = state.get("last_sig", 0), state.get("armed", 0), state.get("re_used", False)
    bars_since_entry, bars_since_arm = state.get("bars_since_entry", 999), state.get("bars_since_arm", 999)
    last_processed_ts = state.get("last_processed_ts", "")

    for i in range(max(EMA_LEN, VOL_LEN, 20), n):
        is_latest = (i == n - 1)
        bar_ts = times[i].isoformat()
        if is_latest and bar_ts == last_processed_ts:
            print(f"[{disp_name} {tf_label}] Bar {bar_ts} already processed.")
            return state

        s_hi = False
        for lv in sweep_hi[:]:
            if highs[i] > lv:
                sweep_hi.remove(lv)
                if opens[i] <= lv and closes[i] < lv:
                    s_hi = True
        s_lo = False
        for lv in sweep_lo[:]:
            if lows[i] < lv:
                sweep_lo.remove(lv)
                if opens[i] >= lv and closes[i] > lv:
                    s_lo = True

        sph, spl = np.nan, np.nan
        if i >= 2 * SWEEP_LEN:
            c = i - SWEEP_LEN
            wh = highs[c - SWEEP_LEN : i + 1]
            if highs[c] == np.max(wh) and np.sum(wh == highs[c]) == 1:
                sph = highs[c]
                sweep_hi.append(sph)
                if len(sweep_hi) > 50: sweep_hi.pop(0)
            wl = lows[c - SWEEP_LEN : i + 1]
            if lows[c] == np.min(wl) and np.sum(wl == lows[c]) == 1:
                spl = lows[c]
                sweep_lo.append(spl)
                if len(sweep_lo) > 50: sweep_lo.pop(0)

        if i >= 2 * MS_LEN:
            c = i - MS_LEN
            if highs[c] == np.max(highs[c - MS_LEN : i + 1]): last_ph = highs[c]
            if lows[c] == np.min(lows[c - MS_LEN : i + 1]): last_pl = lows[c]
        if not np.isnan(last_ph) and closes[i] > last_ph:
            ms_trend, last_ph = 1, np.nan
        if not np.isnan(last_pl) and closes[i] < last_pl:
            ms_trend, last_pl = -1, np.nan

        if not np.isnan(sph):
            if not np.isnan(prev_sph) and abs(sph - prev_sph) <= DBL_TOL * atrs[i]: dbl_top_bar = i
            prev_sph = sph
        if not np.isnan(spl):
            if not np.isnan(prev_spl) and abs(spl - prev_spl) <= DBL_TOL * atrs[i]: dbl_bot_bar = i
            prev_spl = spl
        dbl_top, dbl_bot = (i - dbl_top_bar) <= DBL_LIFE, (i - dbl_bot_bar) <= DBL_LIFE

        room_up, room_dn = True, True
        for lv in sr_hi[:]:
            if closes[i] > lv: sr_hi.remove(lv)
            elif abs(lv - closes[i]) < SR_DIST * atrs[i]: room_up = False
        for lv in sr_lo[:]:
            if closes[i] < lv: sr_lo.remove(lv)
            elif abs(lv - closes[i]) < SR_DIST * atrs[i]: room_dn = False
        if i >= 2 * SR_LEN:
            c = i - SR_LEN
            if highs[c] == np.max(highs[c - SR_LEN : i + 1]):
                sr_hi.append(highs[c])
                if len(sr_hi) > 30: sr_hi.pop(0)
            if lows[c] == np.min(lows[c - SR_LEN : i + 1]):
                sr_lo.append(lows[c])
                if len(sr_lo) > 30: sr_lo.pop(0)

        if not is_latest:
            continue

        bars_since_entry += 1
        bars_since_arm += 1
        lagos_dt = times[i].astimezone(ZoneInfo("Africa/Lagos"))
        filters_ok = (adxs[i] >= adx_min) and (abs(closes[i] - emas[i]) <= max_dist * atrs[i]) and ((highs[i] - lows[i]) <= atrs[i - 1] * HUGE_MULT) and ((not use_sess) or (9 <= lagos_dt.hour < 18))
        allow_l = (not USE_SR or room_up) and (not USE_LOCK or lock_dirs[i] == 1)
        allow_s = (not USE_SR or room_dn) and (not USE_LOCK or lock_dirs[i] == -1)

        vol_ok = vol_avgs[i] > 0 and vols[i] > vol_avgs[i]
        score_l = (1 if h_dirs[i] == 1 else 0) + (1 if ms_trend == 1 else 0) + (1 if closes[i] > emas[i] else 0) + (1 if deltas[i] > 0 else 0) + (1 if vol_ok else 0) + (1 if dbl_bot else 0)
        score_s = (1 if h_dirs[i] == -1 else 0) + (1 if ms_trend == -1 else 0) + (1 if closes[i] < emas[i] else 0) + (1 if deltas[i] < 0 else 0) + (1 if vol_ok else 0) + (1 if dbl_top else 0)

        use_flip, use_sweep = (MODE != "Liquidity sweep"), (MODE != "Trend flip")
        raw_l = (use_flip and (t_dirs[i] == 1 if ONE_PER_TREND else (t_dirs[i] == 1 and t_dirs[i - 1] == -1))) or (use_sweep and s_lo)
        raw_s = (use_flip and (t_dirs[i] == -1 if ONE_PER_TREND else (t_dirs[i] == -1 and t_dirs[i - 1] == 1))) or (use_sweep and s_hi)
        hold = GAP_SKIP and (asset_type != "crypto") and ((times[i] - times[i - 1]).total_seconds() > (tf_min * 60 + 1800))

        if last_sig != 0 and t_dirs[i] != t_dirs[i - 1] and t_dirs[i] == -last_sig:
            last_sig = 0

        ready = filters_ok and (not hold) and (bars_since_entry > cooldown)
        sig_l = ready and raw_l and (not raw_s) and (score_l >= min_score) and allow_l and (not ONE_PER_TREND or last_sig != 1)
        sig_s = ready and raw_s and (not raw_l) and (score_s >= min_score) and allow_s and (not ONE_PER_TREND or last_sig != -1)

        ev_buy = ev_sell = ev_tp1 = ev_tp2 = ev_tp3 = ev_sl = ev_be = ev_flip = False

        if pos != 0 and bars_since_entry > 0:
            if (lows[i] <= sl) if pos == 1 else (highs[i] >= sl):
                ev_be = USE_BE and hits > 0
                ev_sl = not ev_be
                if USE_RE and (not re_used) and t_dirs[i] == pos:
                    armed, bars_since_arm = pos, 0
                pos = 0
            else:
                best = highs[i] if pos == 1 else lows[i]
                if hits == 0 and pos * (best - tp1) >= 0:
                    hits, banked, ev_tp1 = 1, banked + rr1 / 3.0, True
                    if USE_BE: sl = entry
                if hits == 1 and pos * (best - tp2) >= 0:
                    hits, banked, ev_tp2 = 2, banked + rr2 / 3.0, True
                if hits == 2 and pos * (best - tp3) >= 0:
                    hits, banked, ev_tp3, pos = 3, banked + rr3 / 3.0, True, 0

        if USE_TRAIL_SL and pos != 0 and hits >= 2:
            cand = closes[i] - pos * TRAIL_MULT * atrs[i]
            if pos == 1:
                sl = max(sl, round_mintick(min(max(cand, tp1), closes[i] - mintick), mintick))
            else:
                sl = min(sl, round_mintick(max(min(cand, tp1), closes[i] + mintick), mintick))

        if t_dirs[i] != t_dirs[i - 1]:
            re_used, armed = False, 0

        if REV_EXIT and ONE_PER_TREND and MODE == "Trend flip" and pos != 0 and t_dirs[i] != t_dirs[i - 1] and t_dirs[i] == -pos:
            ev_flip, pos = True, 0

        can_re = ready and pos == 0 and armed != 0 and t_dirs[i] == armed and bars_since_arm > 0
        re_l = can_re and armed == 1 and lows[i] <= pb_emas[i] and closes[i] > pb_emas[i] and closes[i] > opens[i] and score_l >= min_score and allow_l
        re_s = can_re and armed == -1 and highs[i] >= pb_emas[i] and closes[i] < pb_emas[i] and closes[i] < opens[i] and score_s >= min_score and allow_s

        want = 1 if sig_l else (-1 if sig_s else (1 if re_l else (-1 if re_s else 0)))
        is_re = (not sig_l) and (not sig_s) and (re_l or re_s)

        if want != 0:
            stop_ref = (lows[i] - SL_BUF * atrs[i] if (s_lo and use_sweep) else t_lines[i]) if want == 1 else (highs[i] + SL_BUF * atrs[i] if (s_hi and use_sweep) else t_lines[i])
            if want * (closes[i] - stop_ref) <= MAX_RISK * atrs[i] and (pos == 0 or (REV_EXIT and want != pos)):
                entry = closes[i]
                risk = max(round_mintick(max(want * (closes[i] - stop_ref), MIN_RISK * atrs[i], mintick), mintick), mintick)
                sl = entry - want * risk
                tp1, tp2, tp3 = entry + want * risk * rr1, entry + want * risk * rr2, entry + want * risk * rr3
                pos, hits, banked, bars_since_entry, armed, last_sig = want, 0, 0.0, 0, 0, want
                lots = calc_lots(risk, contract, disp_name, closes[i])
                if is_re: re_used = True
                ev_buy, ev_sell = (want == 1), (want == -1)

        head = f"{disp_name} [{tf_label}]"
        msgs = []
        if ev_tp1: msgs.append(f"✅ TP1 hit on {head}\nClose 1/3" + (" and move SL to entry" if USE_BE else ""))
        if ev_tp2: msgs.append(f"✅ TP2 hit on {head}\nClose another 1/3")
        if ev_tp3: msgs.append(f"🏆 TP3 hit on {head}\nClose the rest")
        if ev_sl: msgs.append(f"❌ Stop loss hit on {head}")
        if ev_be: msgs.append(f"🛡 Protected stop hit on {head}\nTrade closed")
        if ev_flip: msgs.append(f"🔄 Trend flipped on {head}\nClose the open trade")

        if ev_buy or ev_sell:
            sc = score_l if ev_buy else score_s
            side = f"🟢 {'RE-' if is_re else ''}BUY" if ev_buy else f"🔴 {'RE-' if is_re else ''}SELL"
            msgs.append(f"{side} {head} ({sc}/6)\nTimeframe: {tf_label}\nEntry: {fmt_px(entry, mintick)}\nSL: {fmt_px(sl, mintick)}\nTP1: {fmt_px(tp1, mintick)}\nTP2: {fmt_px(tp2, mintick)}\nTP3: {fmt_px(tp3, mintick)}\nLot size: {lots}")
            sent_sl = sl
        elif pos != 0 and hits >= 2 and USE_TRAIL_SL and sl != sent_sl:
            msgs.append(f"📈 Move SL to {fmt_px(sl, mintick)} on {head}")
            sent_sl = sl

        if msgs:
            send_telegram("\n".join(msgs))

        state = {
            "pos": pos, "entry": float(entry), "sl": float(sl), "risk": float(risk),
            "tp1": float(tp1), "tp2": float(tp2), "tp3": float(tp3),
            "hits": hits, "banked": float(banked), "lots": lots, "sent_sl": float(sent_sl),
            "last_sig": last_sig, "armed": armed, "re_used": re_used,
            "bars_since_entry": bars_since_entry, "bars_since_arm": bars_since_arm,
            "last_processed_ts": bar_ts
        }
        print(f"[{disp_name} {tf_label}] Processed {bar_ts} | pos={pos} | scoreL={score_l} scoreS={score_s}")
    return state

def main():
    full_state = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    if not full_state.get("_initialized") or FORCE_PING:
        names = ", ".join([p["name"] for p in PAIRS])
        send_telegram(f"🤖 Wizee610 Cloud Bot Online!\nTimeframes: 5m & 15m\nScanning ({len(PAIRS)} pairs): {names}\nAccount: ${BALANCE:,.0f} | Risk: {RISK_PCT}%")
        full_state["_initialized"] = True

    for pair in PAIRS:
        k = pair["name"]
        full_state.setdefault(k, {})
        for tf_label, tf_min in [("5m", 5), ("15m", 15)]:
            full_state[k][tf_label] = evaluate_pair_timeframe(pair, tf_label, tf_min, full_state[k].get(tf_label, {}))

    with open(STATE_FILE, "w") as f:
        json.dump(full_state, f, indent=2)

main()
