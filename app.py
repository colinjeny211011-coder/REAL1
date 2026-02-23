import os
import time
import math
import asyncio
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

import requests
import pandas as pd
from fastapi import FastAPI

# =========================
# Config
# =========================
SYMBOL = os.getenv("SYMBOL", "BTCUSDT")
BASE_URL = os.getenv("BINANCE_BASE_URL", "https://api.binance.com")  # spot endpoints work for klines
INTERVAL_LTF = os.getenv("INTERVAL_LTF", "5m")
INTERVAL_HTF = os.getenv("INTERVAL_HTF", "1h")

# Strategy params (starter)
EMA_FAST = int(os.getenv("EMA_FAST", "20"))
EMA_SLOW = int(os.getenv("EMA_SLOW", "50"))
ADX_LEN = int(os.getenv("ADX_LEN", "14"))
RSI_LEN = int(os.getenv("RSI_LEN", "14"))
ATR_LEN = int(os.getenv("ATR_LEN", "14"))

ADX_MIN = float(os.getenv("ADX_MIN", "20"))  # HTF ADX threshold
ATR_PCT_MIN = float(os.getenv("ATR_PCT_MIN", "0.0020"))  # 0.20% = 0.0020 (tune later)
PULLBACK_ATR_BAND = float(os.getenv("PULLBACK_ATR_BAND", "0.35"))  # how close to EMA20 counts as pullback (in ATR)
SWING_LOOKBACK = int(os.getenv("SWING_LOOKBACK", "12"))  # for swing low/high
BREAKOUT_LOOKBACK = int(os.getenv("BREAKOUT_LOOKBACK", "20"))  # micro breakout window

SL_ATR_BUFFER = float(os.getenv("SL_ATR_BUFFER", "0.5"))  # SL uses swing +- buffer*ATR

# Telegram
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Runtime
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "30"))  # poll loop; we gate by candle-close internally
MIN_BARS_LTF = int(os.getenv("MIN_BARS_LTF", "300"))  # enough for indicators
MIN_BARS_HTF = int(os.getenv("MIN_BARS_HTF", "300"))

# =========================
# App
# =========================
app = FastAPI(title="BTC Signal Bot (5m+1h, stable)", version="1.0.0")

_state: Dict[str, Any] = {
    "last_ltf_closed_open_time": None,   # ms open time of last processed closed 5m candle
    "last_signal_key": None,             # to prevent duplicate alerts
    "last_status": "boot",
    "last_error": None,
    "last_check_ts": None,
}


# =========================
# Binance data
# =========================
def _binance_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """
    Uses public Binance REST endpoint /api/v3/klines
    Returns DataFrame with:
    open_time(ms), open, high, low, close, volume, close_time(ms)
    """
    url = f"{BASE_URL}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()

    df = pd.DataFrame(
        data,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "num_trades",
            "taker_buy_base", "taker_buy_quote", "ignore"
        ],
    )
    df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    df.dropna(inplace=True)
    return df


# =========================
# Indicators (pandas)
# =========================
def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()

def rsi(close: pd.Series, length: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1/length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False).mean()

    rs = avg_gain / (avg_loss.replace(0, 1e-12))
    return 100 - (100 / (1 + rs))

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1/length, adjust=False).mean()

def adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int) -> pd.Series:
    """
    Classic ADX using Wilder smoothing via EWM(alpha=1/length).
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = true_range(high, low, close)
    atr_ = tr.ewm(alpha=1/length, adjust=False).mean()

    plus_di = 100 * (plus_dm.ewm(alpha=1/length, adjust=False).mean() / (atr_.replace(0, 1e-12)))
    minus_di = 100 * (minus_dm.ewm(alpha=1/length, adjust=False).mean() / (atr_.replace(0, 1e-12)))

    dx = (100 * (plus_di - minus_di).abs() / ((plus_di + minus_di).replace(0, 1e-12)))
    return dx.ewm(alpha=1/length, adjust=False).mean()


# =========================
# Strategy (5m + 1h) - WITHOUT trade management package
# =========================
@dataclass
class Signal:
    side: str  # "LONG" or "SHORT"
    entry: float
    sl: float
    tp1: float
    tp2_trail: str
    meta: Dict[str, Any]
    key: str   # unique key to deduplicate alerts


def _pivot_swing_low(df: pd.DataFrame, lookback: int) -> Optional[float]:
    if len(df) < lookback + 2:
        return None
    window = df.iloc[-(lookback+1):-1]  # exclude current candle
    return float(window["low"].min())

def _pivot_swing_high(df: pd.DataFrame, lookback: int) -> Optional[float]:
    if len(df) < lookback + 2:
        return None
    window = df.iloc[-(lookback+1):-1]
    return float(window["high"].max())

def _micro_breakout_high(df: pd.DataFrame, lookback: int) -> Optional[float]:
    if len(df) < lookback + 2:
        return None
    window = df.iloc[-(lookback+1):-1]
    return float(window["high"].max())

def _micro_breakout_low(df: pd.DataFrame, lookback: int) -> Optional[float]:
    if len(df) < lookback + 2:
        return None
    window = df.iloc[-(lookback+1):-1]
    return float(window["low"].min())


def compute_signal(df_ltf: pd.DataFrame, df_htf: pd.DataFrame) -> Optional[Signal]:
    """
    Uses last CLOSED 5m candle as decision point.
    df_* includes candles; we assume last row may be still forming, so we use -2 as closed.
    """
    # Ensure enough data
    if len(df_ltf) < max(MIN_BARS_LTF, EMA_SLOW + 50):
        return None
    if len(df_htf) < max(MIN_BARS_HTF, EMA_SLOW + 50):
        return None

    # Indicators HTF
    h_close = df_htf["close"]
    h_ema_fast = ema(h_close, EMA_FAST)
    h_ema_slow = ema(h_close, EMA_SLOW)
    h_adx = adx(df_htf["high"], df_htf["low"], df_htf["close"], ADX_LEN)

    # Use last closed HTF candle (-2)
    h_idx = -2
    h_trend_up = (h_ema_fast.iloc[h_idx] > h_ema_slow.iloc[h_idx]) and (h_close.iloc[h_idx] > h_ema_fast.iloc[h_idx])
    h_trend_dn = (h_ema_fast.iloc[h_idx] < h_ema_slow.iloc[h_idx]) and (h_close.iloc[h_idx] < h_ema_fast.iloc[h_idx])
    h_adx_val = float(h_adx.iloc[h_idx])

    if h_adx_val < ADX_MIN:
        return None
    if not (h_trend_up or h_trend_dn):
        return None

    # Indicators LTF
    l_close = df_ltf["close"]
    l_ema_fast = ema(l_close, EMA_FAST)
    l_ema_slow = ema(l_close, EMA_SLOW)
    l_rsi = rsi(l_close, RSI_LEN)
    l_atr = atr(df_ltf["high"], df_ltf["low"], df_ltf["close"], ATR_LEN)

    # Use last closed 5m candle (-2)
    i = -2
    close_ = float(l_close.iloc[i])
    ema_fast_ = float(l_ema_fast.iloc[i])
    ema_slow_ = float(l_ema_slow.iloc[i])
    rsi_ = float(l_rsi.iloc[i])
    atr_ = float(l_atr.iloc[i])

    if close_ <= 0 or atr_ <= 0:
        return None

    atr_pct = atr_ / close_
    if atr_pct < ATR_PCT_MIN:
        return None

    # LTF alignment (basic)
    l_align_up = ema_fast_ > ema_slow_
    l_align_dn = ema_fast_ < ema_slow_

    # Pullback condition: price near EMA20 within band of ATR (stable-style)
    pullback_ok = abs(close_ - ema_fast_) <= (PULLBACK_ATR_BAND * atr_)

    # RSI trigger: cross 50 (use prev closed candle -3)
    prev = -3
    if len(df_ltf) < 5:
        return None
    rsi_prev = float(l_rsi.iloc[prev])

    # Micro breakout levels
    brk_high = _micro_breakout_high(df_ltf, BREAKOUT_LOOKBACK)
    brk_low = _micro_breakout_low(df_ltf, BREAKOUT_LOOKBACK)

    # Swing for SL
    swing_low = _pivot_swing_low(df_ltf, SWING_LOOKBACK)
    swing_high = _pivot_swing_high(df_ltf, SWING_LOOKBACK)

    # Decide side by HTF first, then LTF alignment+trigger
    # LONG logic
    if h_trend_up and l_align_up and pullback_ok:
        rsi_cross_up = (rsi_prev < 50.0) and (rsi_ >= 50.0)
        breakout_up = (brk_high is not None) and (close_ > brk_high)
        if rsi_cross_up or breakout_up:
            if swing_low is None:
                return None
            entry = close_
            sl = float(swing_low - SL_ATR_BUFFER * atr_)
            # Basic R-based TP (management package excluded; just provide levels)
            risk = entry - sl
            if risk <= 0:
                return None
            tp1 = entry + 1.0 * risk
            tp2_trail = "Trail: close below EMA20(5m) OR ATR trail (2*ATR)"
            key = f"{SYMBOL}|LONG|{int(df_ltf['open_time'].iloc[i])}"
            return Signal(
                side="LONG",
                entry=entry,
                sl=sl,
                tp1=tp1,
                tp2_trail=tp2_trail,
                key=key,
                meta={
                    "htf": "UP",
                    "htf_adx": round(h_adx_val, 2),
                    "ltf_atr_pct": round(atr_pct * 100, 3),
                    "ltf_rsi": round(rsi_, 2),
                    "ltf_pullback": True,
                    "trigger": "RSI50_CROSS" if rsi_cross_up else "MICRO_BREAKOUT",
                    "ema20": round(ema_fast_, 2),
                    "ema50": round(ema_slow_, 2),
                },
            )

    # SHORT logic
    if h_trend_dn and l_align_dn and pullback_ok:
        rsi_cross_dn = (rsi_prev > 50.0) and (rsi_ <= 50.0)
        breakout_dn = (brk_low is not None) and (close_ < brk_low)
        if rsi_cross_dn or breakout_dn:
            if swing_high is None:
                return None
            entry = close_
            sl = float(swing_high + SL_ATR_BUFFER * atr_)
            risk = sl - entry
            if risk <= 0:
                return None
            tp1 = entry - 1.0 * risk
            tp2_trail = "Trail: close above EMA20(5m) OR ATR trail (2*ATR)"
            key = f"{SYMBOL}|SHORT|{int(df_ltf['open_time'].iloc[i])}"
            return Signal(
                side="SHORT",
                entry=entry,
                sl=sl,
                tp1=tp1,
                tp2_trail=tp2_trail,
                key=key,
                meta={
                    "htf": "DOWN",
                    "htf_adx": round(h_adx_val, 2),
                    "ltf_atr_pct": round(atr_pct * 100, 3),
                    "ltf_rsi": round(rsi_, 2),
                    "ltf_pullback": True,
                    "trigger": "RSI50_CROSS" if rsi_cross_dn else "MICRO_BREAKOUT",
                    "ema20": round(ema_fast_, 2),
                    "ema50": round(ema_slow_, 2),
                },
            )

    return None


# =========================
# Telegram
# =========================
def tg_send(text: str) -> None:
    if not TG_TOKEN or not TG_CHAT_ID:
        # Not configured; just skip silently
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    r = requests.post(url, data=payload, timeout=10)
    r.raise_for_status()


def format_signal(sig: Signal) -> str:
    m = sig.meta
    lines = [
        f"🚨 <b>{SYMBOL}</b> <b>{sig.side}</b> signal (5m entry / 1h filter)",
        f"• Entry: <b>{sig.entry:.2f}</b>",
        f"• SL: <b>{sig.sl:.2f}</b>",
        f"• TP1 (1R): <b>{sig.tp1:.2f}</b>",
        f"• TP2: {sig.tp2_trail}",
        "",
        f"✅ HTF: {m.get('htf')} | ADX(1h): <b>{m.get('htf_adx')}</b>",
        f"✅ LTF: ATR%(5m): <b>{m.get('ltf_atr_pct')}%</b> | RSI(5m): <b>{m.get('ltf_rsi')}</b>",
        f"✅ EMA20/50(5m): {m.get('ema20')} / {m.get('ema50')}",
        f"🎯 Trigger: <b>{m.get('trigger')}</b> | Pullback: {m.get('ltf_pullback')}",
        "",
        f"🕒 Candle(open_time ms): {sig.key.split('|')[-1]}",
    ]
    return "\n".join(lines)


# =========================
# Main loop
# =========================
def _get_last_closed_open_time(df_ltf: pd.DataFrame) -> int:
    # last row might be forming; last closed is -2
    return int(df_ltf["open_time"].iloc[-2])

async def worker_loop():
    while True:
        _state["last_check_ts"] = int(time.time())
        try:
            df_ltf = _binance_klines(SYMBOL, INTERVAL_LTF, limit=MIN_BARS_LTF)
            df_htf = _binance_klines(SYMBOL, INTERVAL_HTF, limit=MIN_BARS_HTF)

            last_closed = _get_last_closed_open_time(df_ltf)
            if _state["last_ltf_closed_open_time"] == last_closed:
                _state["last_status"] = "ok (no new closed 5m candle)"
                await asyncio.sleep(POLL_SECONDS)
                continue

            _state["last_ltf_closed_open_time"] = last_closed

            sig = compute_signal(df_ltf, df_htf)
            if sig is not None:
                if _state["last_signal_key"] != sig.key:
                    tg_send(format_signal(sig))
                    _state["last_signal_key"] = sig.key
                    _state["last_status"] = f"signal sent: {sig.side}"
                else:
                    _state["last_status"] = "signal duplicate suppressed"
            else:
                _state["last_status"] = "ok (no signal)"

            _state["last_error"] = None

        except Exception as e:
            _state["last_error"] = repr(e)
            _state["last_status"] = "error"
        finally:
            await asyncio.sleep(POLL_SECONDS)


@app.on_event("startup")
async def startup_event():
    # fire and forget background task
    asyncio.create_task(worker_loop())


@app.get("/health")
def health():
    return {
        "status": _state["last_status"],
        "symbol": SYMBOL,
        "ltf": INTERVAL_LTF,
        "htf": INTERVAL_HTF,
        "last_ltf_closed_open_time": _state["last_ltf_closed_open_time"],
        "last_signal_key": _state["last_signal_key"],
        "last_check_ts": _state["last_check_ts"],
        "last_error": _state["last_error"],
    }


@app.get("/")
def root():
    return {"ok": True, "msg": "BTC signal bot running. See /health"}
