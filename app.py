import gzip
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & DEFAULT LIQUIDITY FILTERS
# ==============================================================================
st.set_page_config(page_title="NSE Breadth & Strong Themes Ledger", layout="wide")

DATA_FILE = os.path.join("data", "nse_market_data.pkl.gz")
INDUSTRY_FILE = os.path.join("data", "industry_master.csv")

DEFAULT_MIN_AVG_VOL_10D = 100_000   # 10D average volume threshold
DEFAULT_MIN_TURNOVER_CR = 18.0      # Daily turnover threshold (₹ Crore)
DEFAULT_MIN_ADR_PCT = 2.5           # Optional 20D ADR% threshold
DEFAULT_MIN_STOCKS_PER_IND = 3      # Min liquid stocks per industry


# ==============================================================================
# 1. INSTANT LOAD FROM GITHUB ACTIONS PRE-BUILT DATA
# ==============================================================================
@st.cache_data(ttl=300)
def load_prebuilt_data(data_mtime: float, ind_mtime: float) -> tuple[dict, pd.DataFrame]:
    with gzip.open(DATA_FILE, "rb") as f:
        payload = pickle.load(f)

    for key in ("close", "high", "low", "volume"):
        payload[key] = payload[key].astype("float64")
    for key in ("nifty50", "midcap150", "smallcap250"):
        if key in payload and payload[key] is not None:
            payload[key] = payload[key].astype("float64")

    ind_df = pd.read_csv(INDUSTRY_FILE)
    ind_df["Symbol"] = ind_df["Symbol"].astype(str).str.strip().str.upper()
    ind_df["Industry"] = ind_df["Industry"].astype(str).str.strip()
    ind_df = ind_df.dropna(subset=["Symbol", "Industry"]).drop_duplicates(subset=["Symbol"])
    return payload, ind_df


def _clean_uploaded_csv(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {c.strip().lower(): c for c in df.columns}
    sym_col = col_map.get("symbol") or col_map.get("ticker")
    ind_col = col_map.get("industry") or col_map.get("sector")
    if not sym_col or not ind_col:
        raise ValueError("CSV must contain 'Symbol' and 'Industry' columns.")
    out = df[[sym_col, ind_col]].copy()
    out.columns = ["Symbol", "Industry"]
    out["Symbol"] = out["Symbol"].astype(str).str.strip().str.upper()
    out["Industry"] = out["Industry"].astype(str).str.strip()
    return out.dropna().drop_duplicates(subset=["Symbol"]).reset_index(drop=True)


# ==============================================================================
# 2. DAILY & HOURLY VCP (VOLATILITY CONTRACTION PATTERN) SCANNER
# ==============================================================================
def _calc_window_depth(h: pd.Series, l: pd.Series) -> float:
    hi = float(h.max())
    lo = float(l.min())
    if hi <= 0 or pd.isna(hi) or pd.isna(lo):
        return 99.0
    return (hi - lo) / hi * 100.0


def scan_daily_vcp(data: dict, stock_df: pd.DataFrame, target_symbols: list[str]) -> pd.DataFrame:
    """Scores each target stock for a Daily Volatility Contraction Pattern (0-100)."""
    close_df = data["close"]
    high_df = data["high"]
    low_df = data["low"]
    vol_df = data["volume"]

    meta = stock_df.set_index("Symbol")
    rows = []

    for sym in target_symbols:
        if sym not in close_df.columns or sym not in meta.index:
            continue

        df = pd.DataFrame({
            "c": close_df[sym],
            "h": high_df[sym],
            "l": low_df[sym],
            "v": vol_df[sym],
        }).dropna()

        if len(df) < 55:
            continue

        c, h, l, v = df["c"], df["h"], df["l"], df["v"]

        last_c = float(c.iloc[-1])
        ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        sma200 = float(c.rolling(200, min_periods=120).mean().iloc[-1]) if len(c) >= 120 else np.nan
        above_50 = last_c > ema50
        above_200 = (last_c > sma200) if pd.notna(sma200) else True

        # 3-Stage Contraction Depths (Left -> Right Base Tightening)
        d1 = _calc_window_depth(h.iloc[-45:-20], l.iloc[-45:-20])
        d2 = _calc_window_depth(h.iloc[-20:-7], l.iloc[-20:-7])
        d3 = _calc_window_depth(h.iloc[-7:], l.iloc[-7:])

        # ATR% Contraction (5D vs 20D)
        tr = pd.concat([
            (h - l),
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr_pct = (tr / c) * 100.0
        atr5 = float(atr_pct.tail(5).mean())
        atr20 = float(atr_pct.tail(20).mean())
        atr_ratio = (atr5 / atr20) if atr20 > 0 else 1.5

        # Volume Dry-Up (Last 5D vs 50D Avg)
        vol5 = float(v.tail(5).mean())
        vol50 = float(v.tail(50).mean())
        vol_ratio = (vol5 / vol50) if vol50 > 0 else 1.5

        # Right-hand Pivot & Tight Stop
        pivot = float(h.tail(10).max())
        stop = float(l.tail(7).min())
        pct_to_pivot = (last_c / pivot - 1.0) * 100.0 if pivot > 0 else -99.0
        risk_pct = (pivot - stop) / pivot * 100.0 if pivot > 0 else 99.0

        # Scoring (0-100)
        score = 0.0
        if above_50:
            score += 10.0
        if above_200:
            score += 8.0
        pct_26w = float(meta.loc[sym, "% From 26W High"])
        if pct_26w >= -15.0:
            score += 7.0
        elif pct_26w >= -22.0:
            score += 3.0

        if d3 < d2:
            score += 10.0
        if d2 < d1:
            score += 8.0
        if d3 <= 6.5:
            score += 12.0
        elif d3 <= 9.5:
            score += 6.0
        if atr_ratio <= 0.85:
            score += 5.0

        if vol_ratio <= 0.65:
            score += 25.0
        elif vol_ratio <= 0.80:
            score += 18.0
        elif vol_ratio <= 0.95:
            score += 10.0

        if -5.0 <= pct_to_pivot <= 1.5:
            score += 8.0
        elif -8.0 <= pct_to_pivot < -5.0:
            score += 4.0
        if risk_pct <= 7.0:
            score += 7.0
        elif risk_pct <= 9.5:
            score += 4.0

        score = round(score, 1)

        if above_50 and score >= 74.0 and d3 <= 8.5 and vol_ratio <= 0.85 and (-6.0 <= pct_to_pivot <= 2.0):
            status = "A+ DAILY VCP"
        elif above_50 and score >= 58.0 and d3 <= 11.0:
            status = "BUILDING VCP"
        else:
            status = "—"

        rows.append({
            "Symbol": sym,
            "Industry": meta.loc[sym, "Industry"],
            "Daily VCP": status,
            "Daily Score": score,
            "Close": last_c,
            "1D %": float(meta.loc[sym, "1D %"]),
            "Pivot": pivot,
            "% To Pivot": pct_to_pivot,
            "Tight Stop": stop,
            "Risk %": risk_pct,
            "Shelf %": d3,
            "Vol Ratio": vol_ratio,
            "RS Rating": float(meta.loc[sym, "RS Rating"]),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Daily Score", "RS Rating"], ascending=[False, False]).reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def scan_hourly_vcp(symbols_tuple: tuple[str, ...]) -> pd.DataFrame:
    """Fetches last 45 trading days of 1H NSE bars and scores Hourly VCP tightness."""
    symbols = list(symbols_tuple)
    if not symbols:
        return pd.DataFrame()

    yf_tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        yf_tickers,
        period="45d",
        interval="1h",
        auto_adjust=True,
        group_by="column",
        threads=True,
        progress=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    rows = []

    for sym in symbols:
        tk = f"{sym}.NS"
        try:
            if is_multi:
                if ("Close", tk) not in raw.columns:
                    continue
                df = pd.DataFrame({
                    "c": raw[("Close", tk)],
                    "h": raw[("High", tk)],
                    "l": raw[("Low", tk)],
                    "v": raw[("Volume", tk)],
                }).dropna()
            else:
                if len(symbols) != 1:
                    continue
                df = pd.DataFrame({
                    "c": raw["Close"],
                    "h": raw["High"],
                    "l": raw["Low"],
                    "v": raw["Volume"],
                }).dropna()
        except Exception:
            continue

        if len(df) < 100:
            continue

        c, h, l, v = df["c"], df["h"], df["l"], df["v"]
        last_c = float(c.iloc[-1])
        ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        ema150 = float(c.ewm(span=150, adjust=False).mean().iloc[-1])
        above_50 = last_c > ema50
        above_150 = last_c > ema150

        w1_start = max(0, len(df) - 120)
        d1 = _calc_window_depth(h.iloc[w1_start:-50], l.iloc[w1_start:-50])
        d2 = _calc_window_depth(h.iloc[-50:-18], l.iloc[-50:-18])
        d3 = _calc_window_depth(h.iloc[-18:], l.iloc[-18:])

        vol_recent = float(v.tail(12).mean())
        vol_base = float(v.tail(80).mean())
        vol_ratio = (vol_recent / vol_base) if vol_base > 0 else 1.5

        pivot = float(h.tail(18).max())
        stop = float(l.tail(12).min())
        pct_to_pivot = (last_c / pivot - 1.0) * 100.0 if pivot > 0 else -99.0
        risk_pct = (pivot - stop) / pivot * 100.0 if pivot > 0 else 99.0

        score = 0.0
        if above_50:
            score += 13.0
        if above_150:
            score += 12.0
        if d3 < d2:
            score += 10.0
        if d2 < d1:
            score += 8.0
        if d3 <= 4.0:
            score += 17.0
        elif d3 <= 6.0:
            score += 9.0
        if vol_ratio <= 0.65:
            score += 25.0
        elif vol_ratio <= 0.85:
            score += 16.0
        elif vol_ratio <= 1.0:
            score += 8.0
        if -3.0 <= pct_to_pivot <= 1.0:
            score += 8.0
        elif -5.0 <= pct_to_pivot < -3.0:
            score += 4.0
        if risk_pct <= 4.5:
            score += 7.0
        elif risk_pct <= 6.5:
            score += 3.0

        score = round(score, 1)

        if above_50 and score >= 74.0 and d3 <= 4.8 and vol_ratio <= 0.88 and (-3.5 <= pct_to_pivot <= 1.5):
            h_status = "A+ 1H VCP"
        elif above_50 and score >= 58.0 and d3 <= 6.8:
            h_status = "BUILDING 1H"
        else:
            h_status = "—"

        rows.append({
            "Symbol": sym,
            "Hourly VCP": h_status,
            "1H Score": score,
        })

    return pd.DataFrame(rows)


# ==============================================================================
# 3. MARKET HEALTH HELPER (REGIME + 60-DAY STRIP HTML)
# ==============================================================================
def get_health_regime(score: float) -> tuple[str, str, str]:
    if score >= 70:
        return (
            "GREEN — Risk-On (Healthy Uptrend)",
            "#16a34a",
            "Full swing sizing allowed. Focus on clean base breakouts in Leading & Prime Emerging themes.",
        )
    if score >= 52:
        return (
            "YELLOW — Selective / Transitional",
            "#eab308",
            "Half-to-normal sizing. Be picky—stick strictly to industries outperforming Nifty 50, Midcap 150 & Smallcap 250.",
        )
    if score >= 35:
        return (
            "ORANGE — Defensive / Cautious",
            "#f97316",
            "Small pilot positions only (25%–50% size). Keep stops tight and protect cash until 50-EMA breadth clears 50%.",
        )
    return (
        "RED — Risk-Off (Capital Preservation)",
        "#dc2626",
        "Stay mostly in cash. Avoid chasing breakouts; build your watchlist of stocks holding up best on red days.",
    )


def render_daily_strip_html(label: str, values: pd.Series, dates: pd.DatetimeIndex, kind: str = "breadth") -> str:
    squares = []
    for dt, val in zip(dates, values):
        dt_str = dt.strftime("%d %b %Y")
        if pd.isna(val):
            color = "#475569"
            val_str = "N/A"
        else:
            if kind == "health":
                val_str = f"{val:.1f} / 100"
                color = "#16a34a" if val >= 70 else ("#eab308" if val >= 52 else ("#f97316" if val >= 35 else "#dc2626"))
            elif kind == "hl52":
                val_str = f"Net {int(round(val)):+d}"
                color = "#16a34a" if val >= 10 else ("#4ade80" if val > 0 else ("#f59e0b" if val >= -10 else "#dc2626"))
            elif kind == "thrust":
                val_str = f"{int(round(val)):+d}"
                color = "#16a34a" if val >= 15 else ("#4ade80" if val > 0 else ("#f59e0b" if val >= -15 else "#dc2626"))
            else:
                val_str = f"{val:.1f}%"
                color = "#16a34a" if val >= 60 else ("#4ade80" if val >= 50 else ("#f59e0b" if val >= 35 else "#dc2626"))

        squares.append(
            f'<div title="{dt_str}: {val_str}" '
            f'style="flex:1; min-width:5px; height:18px; background:{color}; border-radius:3px;"></div>'
        )

    latest_val = values.iloc[-1]
    if pd.isna(latest_val):
        latest_txt = "—"
    elif kind == "health":
        latest_txt = f"{latest_val:.0f}/100"
    elif kind in ("thrust", "hl52"):
        latest_txt = f"{int(round(latest_val)):+d}"
    else:
        latest_txt = f"{latest_val:.1f}%"

    return (
        f'<div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">'
        f'  <div style="width:155px; font-size:13px; font-weight:600; flex-shrink:0;">{label}</div>'
        f'  <div style="display:flex; flex:1; gap:2px;">{"".join(squares)}</div>'
        f'  <div style="width:65px; text-align:right; font-size:13px; font-weight:700; flex-shrink:0;">{latest_txt}</div>'
        f'</div>'
    )


# ==============================================================================
# 4. CORE ANALYTICS (NIFTY 50, MIDCAP 150, SMALLCAP 250 + 52W HIGH/LOW)
# ==============================================================================
def compute_analytics(
    data: dict,
    ind_map: pd.DataFrame,
    min_avg_vol_10d: int,
    min_turnover_cr: float,
    apply_adr_filter: bool,
    min_adr_pct: float,
    use_10d_avg_turnover: bool,
    min_stocks_per_ind: int,
):
    close = data["close"]
    high = data["high"]
    low = data["low"]
    vol = data["volume"]

    sym_to_ind = ind_map.set_index("Symbol")["Industry"]
    valid_syms = [s for s in close.columns if s in sym_to_ind.index]
    close, high, low, vol = close[valid_syms], high[valid_syms], low[valid_syms], vol[valid_syms]
    sym_to_ind = sym_to_ind.loc[valid_syms]

    def _align_bench(s: pd.Series, fallback: pd.Series | None = None) -> pd.Series:
        if s is None or s.dropna().empty:
            return fallback.copy() if fallback is not None else pd.Series(100.0, index=close.index)
        return s.reindex(close.index).ffill().bfill()

    nifty50 = _align_bench(data.get("nifty50"))
    midcap150 = _align_bench(data.get("midcap150"), fallback=nifty50)
    smallcap250 = _align_bench(data.get("smallcap250"), fallback=midcap150)

    avg_vol_10 = vol.rolling(10).mean()
    daily_turnover = close * vol
    turnover_metric = daily_turnover.rolling(10).mean() if use_10d_avg_turnover else daily_turnover
    adr_20 = ((high / low).rolling(20).mean() - 1.0) * 100.0

    liq_mask = (avg_vol_10 > min_avg_vol_10d) & (turnover_metric > min_turnover_cr * 1e7)
    if apply_adr_filter:
        liq_mask = liq_mask & (adr_20 > min_adr_pct)

    daily_ret = close.pct_change(fill_method=None)
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    sma_200 = close.rolling(200, min_periods=150).mean()

    high_1m = high.rolling(21, min_periods=15).max()
    low_1m = low.rolling(21, min_periods=15).min()
    high_3m = high.rolling(63, min_periods=45).max()
    low_3m = low.rolling(63, min_periods=45).min()
    high_26w = high.rolling(126, min_periods=90).max()
    low_26w = low.rolling(126, min_periods=90).min()
    high_52w = high.rolling(252, min_periods=180).max()
    low_52w = low.rolling(252, min_periods=180).min()

    ret_20d = close.pct_change(20, fill_method=None)

    rs_raw = (
        0.4 * close.pct_change(63, fill_method=None)
        + 0.2 * close.pct_change(126, fill_method=None)
        + 0.2 * close.pct_change(189, fill_method=None)
        + 0.2 * close.pct_change(245, fill_method=None)
    )
    rs_rating = rs_raw.where(liq_mask).rank(axis=1, pct=True) * 99.0

    clean_liq_ret = daily_ret.clip(-0.25, 0.25).where(liq_mask)
    ind_daily_ret = clean_liq_ret.T.groupby(sym_to_ind).mean().T.fillna(0.0)
    ind_indices = (1.0 + ind_daily_ret).cumprod() * 100.0

    liq_count_s = liq_mask.sum(axis=1).replace(0, np.nan)
    adv_s = ((daily_ret > 0) & liq_mask).sum(axis=1)
    dec_s = ((daily_ret < 0) & liq_mask).sum(axis=1)
    pct_20_s = ((close > ema_20) & liq_mask).sum(axis=1) / liq_count_s * 100.0
    pct_50_s = ((close > ema_50) & liq_mask).sum(axis=1) / liq_count_s * 100.0
    pct_200_s = ((close > sma_200) & liq_mask).sum(axis=1) / liq_count_s * 100.0

    new_52w_hi_s = ((high >= high_52w * 0.9995) & liq_mask).sum(axis=1)
    new_52w_lo_s = ((low <= low_52w * 1.0005) & liq_mask).sum(axis=1)
    net_52w_s = new_52w_hi_s - new_52w_lo_s

    near_52w_hi_s = ((close >= high_52w * 0.95) & liq_mask).sum(axis=1)
    near_52w_lo_s = ((close <= low_52w * 1.05) & liq_mask).sum(axis=1)
    thrust_s = ((ret_20d >= 0.25) & liq_mask).sum(axis=1) - ((ret_20d <= -0.25) & liq_mask).sum(axis=1)

    n50_e20, n50_e50 = nifty50.ewm(span=20, adjust=False).mean(), nifty50.ewm(span=50, adjust=False).mean()
    m150_e20, m150_e50 = midcap150.ewm(span=20, adjust=False).mean(), midcap150.ewm(span=50, adjust=False).mean()
    s250_e20, s250_e50 = smallcap250.ewm(span=20, adjust=False).mean(), smallcap250.ewm(span=50, adjust=False).mean()

    bench_pts = (
        (nifty50 > n50_e20).astype(float) * 4.0
        + (nifty50 > n50_e50).astype(float) * 4.0
        + (midcap150 > m150_e20).astype(float) * 4.0
        + (midcap150 > m150_e50).astype(float) * 4.0
        + (smallcap250 > s250_e20).astype(float) * 4.0
        + (smallcap250 > s250_e50).astype(float) * 4.0
    )
    b50_pts = np.clip((pct_50_s - 20.0) / 55.0, 0.0, 1.0) * 26.0
    b20_pts = np.clip((pct_20_s - 20.0) / 55.0, 0.0, 1.0) * 15.0
    b200_pts = np.clip((pct_200_s - 25.0) / 50.0, 0.0, 1.0) * 15.0
    hl52_pts = (near_52w_hi_s / (near_52w_hi_s + near_52w_lo_s).replace(0, np.nan)).fillna(0.5) * 10.0
    thrust_pts = np.clip((thrust_s + 20.0) / 40.0, 0.0, 1.0) * 10.0

    health_score_s = (bench_pts + b50_pts + b20_pts + b200_pts + hl52_pts + thrust_pts).round(1)

    health_history = pd.DataFrame({
        "N50 1D %": nifty50.pct_change(1, fill_method=None) * 100.0,
        "Mid150 1D %": midcap150.pct_change(1, fill_method=None) * 100.0,
        "Sml250 1D %": smallcap250.pct_change(1, fill_method=None) * 100.0,
        "Liquid": liq_count_s.fillna(0).astype(int),
        "Adv": adv_s.astype(int),
        "Dec": dec_s.astype(int),
        "A/D": (adv_s / dec_s.replace(0, 1)).round(2),
        "% > 20 EMA": pct_20_s.round(1),
        "% > 50 EMA": pct_50_s.round(1),
        "% > 200 DMA": pct_200_s.round(1),
        "52W Highs": new_52w_hi_s.astype(int),
        "52W Lows": new_52w_lo_s.astype(int),
        "52W Net": net_52w_s.astype(int),
        "Near 52W H": near_52w_hi_s.astype(int),
        "Near 52W L": near_52w_lo_s.astype(int),
        "Thrust (±25%)": thrust_s.astype(int),
        "Health Score": health_score_s,
    }, index=close.index)

    today_liq = liq_mask.iloc[-1]
    liq_syms_today = today_liq[today_liq].index

    if len(liq_syms_today) == 0:
        return None, health_history, pd.DataFrame(), pd.DataFrame(), ind_indices, nifty50, midcap150, smallcap250, pd.DataFrame()

    c_last = close.iloc[-1][liq_syms_today]
    h_last = high.iloc[-1][liq_syms_today]
    l_last = low.iloc[-1][liq_syms_today]

    hl_table = pd.DataFrame([
        {
            "Timeframe": "1-Month (21D)",
            "New Highs": int((h_last >= high_1m.iloc[-1][liq_syms_today] * 0.9995).sum()),
            "New Lows": int((l_last <= low_1m.iloc[-1][liq_syms_today] * 1.0005).sum()),
            "Within 5% Hi": int((c_last >= high_1m.iloc[-1][liq_syms_today] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_1m.iloc[-1][liq_syms_today] * 1.05).sum()),
        },
        {
            "Timeframe": "3-Month (63D)",
            "New Highs": int((h_last >= high_3m.iloc[-1][liq_syms_today] * 0.9995).sum()),
            "New Lows": int((l_last <= low_3m.iloc[-1][liq_syms_today] * 1.0005).sum()),
            "Within 5% Hi": int((c_last >= high_3m.iloc[-1][liq_syms_today] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_3m.iloc[-1][liq_syms_today] * 1.05).sum()),
        },
        {
            "Timeframe": "6-Month / 26W",
            "New Highs": int((h_last >= high_26w.iloc[-1][liq_syms_today] * 0.9995).sum()),
            "New Lows": int((l_last <= low_26w.iloc[-1][liq_syms_today] * 1.0005).sum()),
            "Within 5% Hi": int((c_last >= high_26w.iloc[-1][liq_syms_today] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_26w.iloc[-1][liq_syms_today] * 1.05).sum()),
        },
        {
            "Timeframe": "52-Week (252D)",
            "New Highs": int((h_last >= high_52w.iloc[-1][liq_syms_today] * 0.9995).sum()),
            "New Lows": int((l_last <= low_52w.iloc[-1][liq_syms_today] * 1.0005).sum()),
            "Within 5% Hi": int((c_last >= high_52w.iloc[-1][liq_syms_today] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_52w.iloc[-1][liq_syms_today] * 1.05).sum()),
        },
    ])
    hl_table["Net New (H−L)"] = hl_table["New Highs"] - hl_table["New Lows"]

    def _bench_stats(s: pd.Series, e20: pd.Series, e50: pd.Series) -> dict:
        sv = s.dropna()
        return {
            "1d": float(sv.pct_change(1, fill_method=None).iloc[-1] * 100) if len(sv) > 1 else 0.0,
            "5d": float(sv.pct_change(5, fill_method=None).iloc[-1] * 100) if len(sv) > 5 else 0.0,
            "20d": float(sv.pct_change(20, fill_method=None).iloc[-1] * 100) if len(sv) > 20 else 0.0,
            "above_20": bool(s.iloc[-1] > e20.iloc[-1]),
            "above_50": bool(s.iloc[-1] > e50.iloc[-1]),
        }

    n50_st = _bench_stats(nifty50, n50_e20, n50_e50)
    m150_st = _bench_stats(midcap150, m150_e20, m150_e50)
    s250_st = _bench_stats(smallcap250, s250_e20, s250_e50)

    latest_h = health_history.iloc[-1]
    pulse = {
        "as_of": close.index[-1].strftime("%d %b %Y"),
        "liquid_count": int(latest_h["Liquid"]),
        "adv": int(latest_h["Adv"]),
        "dec": int(latest_h["Dec"]),
        "pct_above_20": float(latest_h["% > 20 EMA"]),
        "pct_above_50": float(latest_h["% > 50 EMA"]),
        "pct_above_200": float(latest_h["% > 200 DMA"]),
        "new_52w_hi": int(latest_h["52W Highs"]),
        "new_52w_lo": int(latest_h["52W Lows"]),
        "net_52w": int(latest_h["52W Net"]),
        "near_52w_hi": int(latest_h["Near 52W H"]),
        "near_52w_lo": int(latest_h["Near 52W L"]),
        "monthly_thrust": int(latest_h["Thrust (±25%)"]),
        "health_score": float(latest_h["Health Score"]),
        "health_delta_5d": float(latest_h["Health Score"] - health_history["Health Score"].iloc[-6]) if len(health_history) > 5 else 0.0,
        "n50": n50_st,
        "m150": m150_st,
        "s250": s250_st,
    }

    def score_industries_at(pos: int) -> pd.DataFrame:
        mask_row = liq_mask.iloc[pos]
        active = mask_row[mask_row].index
        frame = pd.DataFrame({
            "Industry": sym_to_ind.loc[active],
            "Above50": (close.iloc[pos][active] > ema_50.iloc[pos][active]).astype(float),
            "Near26W": (close.iloc[pos][active] >= high_26w.iloc[pos][active] * 0.80).astype(float),
            "Near52W": (close.iloc[pos][active] >= high_52w.iloc[pos][active] * 0.85).astype(float),
            "RS": rs_rating.iloc[pos][active],
        })
        frame = frame[frame["Industry"] != "Other / Unclassified"]
        grp = frame.groupby("Industry").agg(
            Stocks=("RS", "count"),
            Pct_Above_50EMA=("Above50", lambda s: s.mean() * 100),
            Pct_Within_20_26W=("Near26W", lambda s: s.mean() * 100),
            Pct_Within_15_52W=("Near52W", lambda s: s.mean() * 100),
            Median_RS=("RS", "median"),
        )
        grp = grp[grp["Stocks"] >= min_stocks_per_ind].copy()
        grp["Composite"] = (
            0.40 * grp["Median_RS"].fillna(50)
            + 0.35 * grp["Pct_Above_50EMA"]
            + 0.25 * grp["Pct_Within_20_26W"]
        )
        grp["Rank"] = grp["Composite"].rank(ascending=False, method="min").astype(int)
        return grp

    today_tbl = score_industries_at(-1)
    prev5_tbl = score_industries_at(-6) if len(close) > 10 else today_tbl.copy()

    themes = today_tbl.join(prev5_tbl[["Rank", "Pct_Above_50EMA"]], rsuffix="_5D")
    themes["5D Rank Shift"] = (themes["Rank_5D"] - themes["Rank"]).fillna(0).astype(int)

    ind_1d = ind_indices.pct_change(1, fill_method=None).iloc[-1] * 100
    ind_5d = ind_indices.pct_change(5, fill_method=None).iloc[-1] * 100
    ind_20d = ind_indices.pct_change(20, fill_method=None).iloc[-1] * 100

    themes["1D %"] = ind_1d.reindex(themes.index)
    themes["5D %"] = ind_5d.reindex(themes.index)
    themes["RS vs N50 (20D)"] = ind_20d.reindex(themes.index) - n50_st["20d"]
    themes["RS vs Mid150 (20D)"] = ind_20d.reindex(themes.index) - m150_st["20d"]
    themes["RS vs Sml250 (20D)"] = ind_20d.reindex(themes.index) - s250_st["20d"]

    def get_verdict(r):
        beats = int(r["RS vs N50 (20D)"] > 0) + int(r["RS vs Mid150 (20D)"] > 0) + int(r["RS vs Sml250 (20D)"] > 0)
        if r["Pct_Above_50EMA"] >= 60 and r["Median_RS"] >= 65 and beats >= 2:
            return "Leading"
        if r["5D Rank Shift"] >= 4 or (r["Pct_Above_50EMA"] >= 45 and r["5D %"] > 1.5):
            return "Improving"
        if r["Pct_Above_50EMA"] < 35 and beats == 0:
            return "Weakening"
        return "Mixed"

    def get_steam(r):
        if r["5D %"] > 1.5 and r["1D %"] >= 0 and r["5D Rank Shift"] > 0:
            return "Strengthening"
        if r["5D %"] < -1.5 and r["5D Rank Shift"] < 0:
            return "Fading"
        return "Holding"

    themes["Verdict"] = themes.apply(get_verdict, axis=1)
    themes["Steam Check"] = themes.apply(get_steam, axis=1)
    themes = themes.sort_values("Rank").reset_index()

    stock_df = pd.DataFrame({
        "Symbol": liq_syms_today,
        "Industry": sym_to_ind.loc[liq_syms_today].values,
        "Close": c_last.values,
        "1D %": (daily_ret.iloc[-1][liq_syms_today] * 100).values,
        "Turnover (Cr)": (daily_turnover.iloc[-1][liq_syms_today] / 1e7).values,
        "10D Avg Vol": avg_vol_10.iloc[-1][liq_syms_today].values,
        "ADR % (20D)": adr_20.iloc[-1][liq_syms_today].values,
        "Above 50 EMA": (c_last > ema_50.iloc[-1][liq_syms_today]).values,
        "% From 52W High": ((c_last / high_52w.iloc[-1][liq_syms_today] - 1) * 100).values,
        "% From 26W High": ((c_last / high_26w.iloc[-1][liq_syms_today] - 1) * 100).values,
        "New 52W High": (h_last >= high_52w.iloc[-1][liq_syms_today] * 0.9995).values,
        "New 52W Low": (l_last <= low_52w.iloc[-1][liq_syms_today] * 1.0005).values,
        "RS Rating": rs_rating.iloc[-1][liq_syms_today].values,
    }).sort_values("RS Rating", ascending=False).reset_index(drop=True)

    return pulse, health_history, hl_table, themes, ind_indices, nifty50, midcap150, smallcap250, stock_df


# ==============================================================================
# 5. EMERGING INDUSTRY SCORING ENGINE (TRIPLE-BENCHMARK RS)
# ==============================================================================
def score_emerging_industries(
    themes: pd.DataFrame,
    ind_indices: pd.DataFrame,
    min_rank_jump: int = 4,
    min_breadth_sweet: float = 45.0,
    max_breadth_sweet: float = 75.0,
    min_stocks: int = 3,
) -> pd.DataFrame:
    df = themes.copy()
    prev_50 = df["Pct_Above_50EMA_5D"].fillna(df["Pct_Above_50EMA"])
    df["5D Breadth Delta"] = df["Pct_Above_50EMA"] - prev_50
    df["Crossed 50% Inflection"] = (prev_50 < 50.0) & (df["Pct_Above_50EMA"] >= 50.0)

    ew_above_20, ew_above_50, ew_ext_20 = [], [], []
    for ind in df["Industry"]:
        if ind in ind_indices.columns:
            s = ind_indices[ind].dropna()
            if len(s) >= 20:
                last = float(s.iloc[-1])
                ema20 = float(s.ewm(span=20, adjust=False).mean().iloc[-1])
                ema50 = float(s.ewm(span=50, adjust=False).mean().iloc[-1])
                ew_above_20.append(last > ema20)
                ew_above_50.append(last > ema50)
                ew_ext_20.append((last / ema20 - 1.0) * 100.0)
                continue
        ew_above_20.append(False)
        ew_above_50.append(False)
        ew_ext_20.append(np.nan)

    df["EW Above 20EMA"] = ew_above_20
    df["EW Above 50EMA"] = ew_above_50
    df["EW % From 20EMA"] = ew_ext_20

    scores, flags, triggers = [], [], []
    for _, row in df.iterrows():
        b_now = float(row["Pct_Above_50EMA"])
        b_delta = float(row["5D Breadth Delta"])
        crossed_50 = bool(row["Crossed 50% Inflection"])
        rank_shift = int(row["5D Rank Shift"])

        rs_n50 = float(row["RS vs N50 (20D)"]) if pd.notna(row["RS vs N50 (20D)"]) else -99.0
        rs_m150 = float(row["RS vs Mid150 (20D)"]) if pd.notna(row["RS vs Mid150 (20D)"]) else -99.0
        rs_s250 = float(row["RS vs Sml250 (20D)"]) if pd.notna(row["RS vs Sml250 (20D)"]) else -99.0
        beats = int(rs_n50 > 0) + int(rs_m150 > 0) + int(rs_s250 > 0)
        stocks_cnt = int(row["Stocks"])

        if min_breadth_sweet <= b_now <= 72.0:
            zone_pts = 15.0
        elif (35.0 <= b_now < min_breadth_sweet) or (72.0 < b_now <= 82.0):
            zone_pts = 8.0
        else:
            zone_pts = 0.0
        delta_pts = float(np.clip(b_delta / 20.0, 0.0, 1.0) * 12.0)
        cross_pts = 8.0 if crossed_50 else 0.0
        breadth_score = zone_pts + delta_pts + cross_pts

        rank_score = float(np.clip(rank_shift / 10.0, 0.0, 1.0) * 20.0)
        if rank_shift >= min_rank_jump:
            rank_score += 5.0

        if beats == 3:
            weakest_rs = min(rs_n50, rs_m150, rs_s250)
            rs_score = 17.0 + float(np.clip(weakest_rs / 5.0, 0.0, 1.0) * 8.0)
        elif beats == 2:
            rs_score = 14.0
        elif beats == 1:
            rs_score = 7.0
        else:
            rs_score = 0.0

        ew_score = 0.0
        if row["EW Above 50EMA"]:
            ew_score += 5.0
        if row["EW Above 20EMA"]:
            ew_score += 4.0
        ext = row["EW % From 20EMA"]
        if pd.notna(ext) and (0.0 <= ext <= 7.0):
            ew_score += 3.0
        if (row["5D %"] > 0) and (row["1D %"] >= -1.0):
            ew_score += 3.0

        total_score = round(breadth_score + rank_score + rs_score + ew_score, 1)
        scores.append(total_score)

        if (
            stocks_cnt >= min_stocks
            and beats >= 2
            and rank_shift >= min_rank_jump
            and (min_breadth_sweet <= b_now <= max_breadth_sweet)
            and (b_delta > 0 or crossed_50)
            and row["EW Above 50EMA"]
            and total_score >= 70.0
        ):
            flag = "PRIME EMERGING"
        elif (
            stocks_cnt >= min_stocks
            and total_score >= 52.0
            and b_now <= 80.0
            and (rank_shift >= min_rank_jump or crossed_50 or beats >= 2)
        ):
            flag = "EARLY INFLECTION"
        elif stocks_cnt >= min_stocks and b_now > max_breadth_sweet and beats >= 2:
            flag = "MATURE LEADER (PULLBACKS)"
        else:
            flag = "—"
        flags.append(flag)

        cues = []
        if crossed_50:
            cues.append(f"50-DMA Cross ({b_delta:+.0f}pp)")
        elif b_delta >= 10:
            cues.append(f"Breadth {b_delta:+.0f}pp")
        if rank_shift >= min_rank_jump:
            cues.append(f"Rank +{rank_shift}")
        if beats == 3:
            cues.append("Beats All 3 BMs")
        elif beats == 2:
            cues.append("Beats 2/3 BMs")
        if row["EW Above 50EMA"] and row["EW Above 20EMA"]:
            cues.append("EW Above 20/50 EMA")
        triggers.append(" | ".join(cues) if cues else "Waiting for setup")

    df["Emerging Score"] = scores
    df["Emerging Flag"] = flags
    df["Active Signals"] = triggers
    return df.sort_values(["Emerging Score", "5D Rank Shift"], ascending=[False, False]).reset_index(drop=True)


# ==============================================================================
# 6. STREAMLIT DASHBOARD INTERFACE
# ==============================================================================
st.title("NSE Breadth Ledger & Emerging Themes Dashboard")

with st.sidebar:
    st.header("Liquidity Filters")
    min_avg_vol = st.number_input("10D Avg Volume Above", value=DEFAULT_MIN_AVG_VOL_10D, step=25_000)
    min_turnover = st.number_input("Turnover Above (₹ Crore)", value=DEFAULT_MIN_TURNOVER_CR, step=2.0)
    use_avg_to = st.checkbox("Use 10D Avg Turnover (smoother indices)", value=False)
    apply_adr = st.checkbox("Filter by 20D ADR%", value=False)
    min_adr = st.number_input("Min 20D ADR%", value=DEFAULT_MIN_ADR_PCT, step=0.5, disabled=not apply_adr)
    min_stocks = st.slider("Min Liquid Stocks per Industry", 2, 10, DEFAULT_MIN_STOCKS_PER_IND)

    st.divider()
    st.header("Custom Industry CSV (Optional)")
    uploaded_csv = st.file_uploader(
        "Override industry tags (Symbol,Industry CSV)",
        type=["csv"],
    )
    st.divider()
    if st.button("Reload Latest Data", type="primary", width="stretch"):
        st.cache_data.clear()
        st.rerun()

if not (os.path.exists(DATA_FILE) and os.path.exists(INDUSTRY_FILE)):
    st.info(
        "**Waiting for your first automated NSE data build.**\n\n"
        "1. Open your GitHub repository and click the **Actions** tab.\n"
        "2. Click **Daily NSE Data Update** on the left.\n"
        "3. Click **Run workflow** → green **Run workflow** button.\n"
        "4. Once it shows a green checkmark (~6–8 minutes), reload this page!"
    )
    st.stop()

data, ind_map = load_prebuilt_data(os.path.getmtime(DATA_FILE), os.path.getmtime(INDUSTRY_FILE))
if uploaded_csv is not None:
    ind_map = _clean_uploaded_csv(pd.read_csv(uploaded_csv))

pulse, health_history, hl_table, themes, ind_indices, nifty50, midcap150, smallcap250, stock_df = compute_analytics(
    data=data,
    ind_map=ind_map,
    min_avg_vol_10d=min_avg_vol,
    min_turnover_cr=min_turnover,
    apply_adr_filter=apply_adr,
    min_adr_pct=min_adr,
    use_10d_avg_turnover=use_avg_to,
    min_stocks_per_ind=min_stocks,
)

if pulse is None:
    st.warning("No stocks passed your current liquidity filters. Try lowering volume or turnover in the sidebar.")
    st.stop()

emerging_df = score_emerging_industries(
    themes=themes,
    ind_indices=ind_indices,
    min_rank_jump=4,
    min_breadth_sweet=45.0,
    max_breadth_sweet=75.0,
    min_stocks=min_stocks,
)

st.caption(
    f"Market Close: **{pulse['as_of']}** | Auto-Updated: **{data.get('updated_at', '—')}** | "
    f"Universe: **{data.get('source_label', 'All NSE')}** | "
    f"Mid150: **{data.get('mid150_source', 'ETF')}** | Sml250: **{data.get('sml250_source', 'ETF')}**"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Market Health",
    "2. Strong Themes",
    "3. Emerging Shortlist & VCP",
    "4. Industry Index Charts",
    "5. Stock Screener & TV Export",
])

# ==============================================================================
# TAB 1: MARKET HEALTH, 3 BENCHMARKS & 52-WEEK HIGH VS LOW
# ==============================================================================
with tab1:
    regime_label, regime_color, swing_stance = get_health_regime(pulse["health_score"])

    st.markdown(
        f"""
        <div style="padding:16px 20px; border-radius:10px; border-left:6px solid {regime_color};
                    background-color:rgba(128,128,128,0.12); margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.8px; opacity:0.75;">
                        Market Health Verdict
                    </div>
                    <div style="font-size:22px; font-weight:700; color:{regime_color};">
                        {regime_label}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:12px; opacity:0.75;">Composite Health Score</div>
                    <div style="font-size:26px; font-weight:800;">
                        {pulse['health_score']:.0f} <span style="font-size:14px; font-weight:500; opacity:0.7;">/ 100 ({pulse['health_delta_5d']:+.1f} vs 5D)</span>
                    </div>
                </div>
            </div>
            <div style="margin-top:8px; font-size:14px; opacity:0.92;">
                <strong>Swing Stance:</strong> {swing_stance}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Liquid Stocks", f"{pulse['liquid_count']}")
    c2.metric("Adv / Dec", f"{pulse['adv']} / {pulse['dec']}", f"A/D {pulse['adv']/max(1, pulse['dec']):.2f}")
    c3.metric("% > 20 EMA", f"{pulse['pct_above_20']:.1f}%")
    c4.metric("% > 50 EMA", f"{pulse['pct_above_50']:.1f}%")
    c5.metric("% > 200 DMA", f"{pulse['pct_above_200']:.1f}%")
    c6.metric(
        "52W Highs / Lows",
        f"{pulse['new_52w_hi']} / {pulse['new_52w_lo']}",
        f"Net {pulse['net_52w']:+d} (Near 5%: {pulse['near_52w_hi']}v{pulse['near_52w_lo']})",
    )

    b1, b2, b3 = st.columns(3)
    n50, m150, s250 = pulse["n50"], pulse["m150"], pulse["s250"]
    b1.metric(
        "Nifty 50 (1D)",
        f"{n50['1d']:+.2f}%",
        f"5D: {n50['5d']:+.2f}% | 20D: {n50['20d']:+.2f}% ({'✓' if n50['above_20'] else '✗'}20E {'✓' if n50['above_50'] else '✗'}50E)",
    )
    b2.metric(
        "Nifty Midcap 150 (1D)",
        f"{m150['1d']:+.2f}%",
        f"5D: {m150['5d']:+.2f}% | 20D: {m150['20d']:+.2f}% ({'✓' if m150['above_20'] else '✗'}20E {'✓' if m150['above_50'] else '✗'}50E)",
    )
    b3.metric(
        "Nifty Smallcap 250 (1D)",
        f"{s250['1d']:+.2f}%",
        f"5D: {s250['5d']:+.2f}% | 20D: {s250['20d']:+.2f}% ({'✓' if s250['above_20'] else '✗'}20E {'✓' if s250['above_50'] else '✗'}50E)",
    )

    st.divider()

    st.subheader("60-Session Daily Health Strips")
    st.caption("Each square = 1 NSE trading day (left = 60 sessions ago, right = latest close). Hover over any square for the exact date and value.")

    hist_60 = health_history.tail(60)
    strips_html = (
        render_daily_strip_html("Overall Health", hist_60["Health Score"], hist_60.index, kind="health")
        + render_daily_strip_html("% Above 20 EMA", hist_60["% > 20 EMA"], hist_60.index, kind="breadth")
        + render_daily_strip_html("% Above 50 EMA", hist_60["% > 50 EMA"], hist_60.index, kind="breadth")
        + render_daily_strip_html("% Above 200 DMA", hist_60["% > 200 DMA"], hist_60.index, kind="breadth")
        + render_daily_strip_html("52W Net (H − L)", hist_60["52W Net"], hist_60.index, kind="hl52")
        + render_daily_strip_html("Monthly Thrust", hist_60["Thrust (±25%)"], hist_60.index, kind="thrust")
    )
    st.markdown(strips_html, unsafe_allow_html=True)

    st.divider()

    col_bchart, col_hlchart = st.columns(2)

    with col_bchart:
        st.subheader("60-Session Breadth Trend")
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(x=hist_60.index, y=hist_60["% > 20 EMA"], name="% > 20 EMA", line=dict(width=1.5, dash="dot")))
        fig_b.add_trace(go.Scatter(x=hist_60.index, y=hist_60["% > 50 EMA"], name="% > 50 EMA", line=dict(width=2.5)))
        fig_b.add_trace(go.Scatter(x=hist_60.index, y=hist_60["% > 200 DMA"], name="% > 200 DMA", line=dict(width=1.8, dash="dash")))
        fig_b.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="50% Line")
        fig_b.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="% of Liquid Stocks", range=[0, 100]),
            legend=dict(orientation="h", y=1.14),
        )
        st.plotly_chart(fig_b, width="stretch")

    with col_hlchart:
        st.subheader("60-Session 52-Week Highs vs. Lows")
        fig_hl = go.Figure()
        fig_hl.add_trace(go.Bar(x=hist_60.index, y=hist_60["52W Highs"], name="New 52W Highs", marker_color="#16a34a"))
        fig_hl.add_trace(go.Bar(x=hist_60.index, y=-hist_60["52W Lows"], name="New 52W Lows", marker_color="#dc2626"))
        fig_hl.add_trace(go.Scatter(x=hist_60.index, y=hist_60["52W Net"], name="Net (H − L)", line=dict(color="#38bdf8", width=2.0)))
        fig_hl.add_hline(y=0, line_color="gray", line_width=1)
        fig_hl.update_layout(
            barmode="relative",
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="Liquid Stocks Count"),
            legend=dict(orientation="h", y=1.14),
        )
        st.plotly_chart(fig_hl, width="stretch")

    st.divider()

    col_tbl, col_52list = st.columns([1.15, 1.0])
    with col_tbl:
        st.subheader("Highs vs. Lows Across Timeframes")
        st.dataframe(
            hl_table,
            width="stretch",
            hide_index=True,
            column_config={"Net New (H−L)": st.column_config.NumberColumn(format="%+d")},
        )
    with col_52list:
        st.subheader("Today's Liquid 52-Week Highs")
        new_hi_stocks = stock_df[stock_df["New 52W High"]][["Symbol", "Industry", "Close", "1D %", "RS Rating"]].head(15)
        if not new_hi_stocks.empty:
            st.dataframe(
                new_hi_stocks,
                width="stretch",
                hide_index=True,
                column_config={
                    "Close": st.column_config.NumberColumn(format="%.2f"),
                    "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
                    "RS Rating": st.column_config.NumberColumn(format="%.0f"),
                },
            )
        else:
            st.info("No liquid stocks hit a fresh 52-week high today.")

    st.divider()

    st.subheader("10-Session Breadth Ledger Log")
    log_cols = [
        "N50 1D %", "Mid150 1D %", "Sml250 1D %", "Liquid", "Adv", "Dec", "A/D",
        "% > 20 EMA", "% > 50 EMA", "% > 200 DMA", "52W Highs", "52W Lows", "52W Net",
        "Thrust (±25%)", "Health Score",
    ]
    log_10 = health_history[log_cols].tail(10).iloc[::-1].copy()
    log_10.insert(0, "Date", log_10.index.strftime("%d %b %Y"))
    log_10.insert(1, "Regime", log_10["Health Score"].apply(lambda s: get_health_regime(s)[0].split(" — ")[0]))
    st.dataframe(
        log_10,
        width="stretch",
        hide_index=True,
        column_config={
            "N50 1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Mid150 1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Sml250 1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "A/D": st.column_config.NumberColumn(format="%.2f"),
            "% > 20 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "% > 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "% > 200 DMA": st.column_config.NumberColumn(format="%.1f%%"),
            "52W Net": st.column_config.NumberColumn(format="%+d"),
            "Thrust (±25%)": st.column_config.NumberColumn(format="%+d"),
            "Health Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        },
    )

# ==============================================================================
# TAB 2: STRONG THEMES
# ==============================================================================
with tab2:
    st.subheader("Strong Themes Ranked by Liquid Strength & Triple-Benchmark RS")
    display_cols = [
        "Rank", "5D Rank Shift", "Industry", "Verdict", "Steam Check",
        "Stocks", "1D %", "5D %", "Pct_Above_50EMA", "Pct_Within_15_52W", "Pct_Within_20_26W",
        "Median_RS", "RS vs N50 (20D)", "RS vs Mid150 (20D)", "RS vs Sml250 (20D)",
    ]
    st.dataframe(
        themes[display_cols].rename(columns={
            "Pct_Above_50EMA": "% Above 50 EMA",
            "Pct_Within_15_52W": "% Near 52W High",
            "Pct_Within_20_26W": "% Near 26W High",
            "Median_RS": "Median RS",
        }),
        width="stretch",
        hide_index=True,
        column_config={
            "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "5D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "% Near 52W High": st.column_config.NumberColumn(format="%.1f%%"),
            "% Near 26W High": st.column_config.NumberColumn(format="%.1f%%"),
            "Median RS": st.column_config.NumberColumn(format="%.1f"),
            "RS vs N50 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs Mid150 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs Sml250 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )

# ==============================================================================
# TAB 3: EMERGING SHORTLIST + DAILY & HOURLY VCP SCANNER (CHANGE #2)
# ==============================================================================
with tab3:
    st.subheader("Auto-Flagged Emerging Industries (50-DMA Inflection + Rank Jump + RS)")
    show_all = st.checkbox("Show all industries (including unflagged)", value=False)
    view_em = emerging_df if show_all else emerging_df[
        emerging_df["Emerging Flag"].isin(["PRIME EMERGING", "EARLY INFLECTION"])
    ]

    em_cols = [
        "Emerging Flag", "Emerging Score", "Industry", "Stocks", "Rank",
        "5D Rank Shift", "Pct_Above_50EMA", "5D Breadth Delta",
        "RS vs N50 (20D)", "RS vs Mid150 (20D)", "RS vs Sml250 (20D)",
        "EW % From 20EMA", "Active Signals",
    ]
    st.dataframe(
        view_em[em_cols].rename(columns={"Pct_Above_50EMA": "% Above 50 EMA"}),
        width="stretch",
        hide_index=True,
        column_config={
            "Emerging Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "5D Breadth Delta": st.column_config.NumberColumn(format="%+.1f pp"),
            "RS vs N50 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs Mid150 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs Sml250 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "EW % From 20EMA": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )

    flagged_inds = emerging_df[
        emerging_df["Emerging Flag"].isin(["PRIME EMERGING", "EARLY INFLECTION"])
    ]["Industry"].tolist()
    em_stocks = stock_df[
        stock_df["Industry"].isin(flagged_inds)
        & stock_df["Above 50 EMA"]
        & (stock_df["% From 26W High"] >= -20.0)
    ].copy()

    if not em_stocks.empty:
        score_order = dict(zip(emerging_df["Industry"], emerging_df["Emerging Score"]))
        em_stocks["EmScore"] = em_stocks["Industry"].map(score_order)
        tv_lines = []
        for ind_name, grp in em_stocks.sort_values(["EmScore", "RS Rating"], ascending=[False, False]).groupby("Industry", sort=False):
            tv_lines.append(f"###{ind_name.upper()}")
            tv_lines.extend([f"NSE:{sym}" for sym in grp["Symbol"].tolist()])
        st.download_button(
            label=f"Download Emerging Watchlist (.txt) — {len(em_stocks)} liquid setups",
            data="\n".join(tv_lines),
            file_name=f"nse_emerging_shortlist_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )
    else:
        st.info("No industries currently trigger PRIME EMERGING or EARLY INFLECTION. Tick 'Show all industries' above to inspect scores.")

    st.divider()

    # --- NEW: DAILY & HOURLY (1H) VCP PATTERN SCANNER ---
    st.subheader("Daily & Hourly (1H) VCP Pattern Scanner — Tab 3 Stocks")

    vcp_c1, vcp_c2, vcp_c3 = st.columns([1.7, 1.1, 1.2])
    scope_options = ["Flagged Emerging Themes (Prime + Early)", "Top 5 Emerging Industries (by Score)"]
    default_scope_idx = 0 if flagged_inds else 1
    vcp_scope = vcp_c1.radio("Scan Universe:", scope_options, index=default_scope_idx, horizontal=True)
    only_vcp_hits = vcp_c2.checkbox("Show only VCP matches (A+ / Building)", value=True)
    run_hourly_btn = vcp_c3.button("Scan Hourly (1H) VCP Now", type="primary", width="stretch")

    scan_inds = flagged_inds if (vcp_scope == scope_options[0] and flagged_inds) else emerging_df.head(5)["Industry"].tolist()
    vcp_candidate_syms = (
        stock_df[stock_df["Industry"].isin(scan_inds)]
        .sort_values("RS Rating", ascending=False)["Symbol"]
        .tolist()
    )

    daily_vcp_df = scan_daily_vcp(data, stock_df, vcp_candidate_syms)

    if run_hourly_btn and not daily_vcp_df.empty:
        top_syms_for_1h = tuple(daily_vcp_df.head(40)["Symbol"].tolist())
        with st.spinner(f"Scanning 1-Hour (1H) VCP setups across {len(top_syms_for_1h)} Tab 3 stocks..."):
            st.session_state["hourly_vcp_df"] = scan_hourly_vcp(top_syms_for_1h)

    if not daily_vcp_df.empty:
        vcp_display = daily_vcp_df.copy()
        hourly_saved = st.session_state.get("hourly_vcp_df")

        if isinstance(hourly_saved, pd.DataFrame) and not hourly_saved.empty:
            vcp_display = vcp_display.merge(hourly_saved, on="Symbol", how="left")
            vcp_display["Hourly VCP"] = vcp_display["Hourly VCP"].fillna("—")
            vcp_display["1H Score"] = vcp_display["1H Score"].fillna(0.0)
            vcp_display = vcp_display.sort_values(["Daily Score", "1H Score"], ascending=[False, False])
            if only_vcp_hits:
                vcp_display = vcp_display[
                    (vcp_display["Daily VCP"] != "—") | (vcp_display["Hourly VCP"] != "—")
                ]
        else:
            if only_vcp_hits:
                vcp_display = vcp_display[vcp_display["Daily VCP"] != "—"]

        st.caption(
            f"Scanning **{len(vcp_candidate_syms)} liquid stocks** across: {', '.join(scan_inds)}. "
            "Confirm final pivot and volume dry-up visually on your chart."
        )

        if not vcp_display.empty:
            vcp_col_order = ["Symbol", "Industry", "Daily VCP", "Daily Score"]
            if "Hourly VCP" in vcp_display.columns:
                vcp_col_order += ["Hourly VCP", "1H Score"]
            vcp_col_order += [
                "Close", "1D %", "Pivot", "% To Pivot", "Tight Stop",
                "Risk %", "Shelf %", "Vol Ratio", "RS Rating",
            ]

            st.dataframe(
                vcp_display[vcp_col_order],
                width="stretch",
                hide_index=True,
                column_config={
                    "Daily Score": st.column_config.ProgressColumn("Daily Score", min_value=0, max_value=100, format="%.0f"),
                    "1H Score": st.column_config.ProgressColumn("1H Score", min_value=0, max_value=100, format="%.0f"),
                    "Close": st.column_config.NumberColumn(format="%.2f"),
                    "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
                    "Pivot": st.column_config.NumberColumn(format="%.2f"),
                    "% To Pivot": st.column_config.NumberColumn(format="%+.1f%%"),
                    "Tight Stop": st.column_config.NumberColumn(format="%.2f"),
                    "Risk %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Shelf %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Vol Ratio": st.column_config.NumberColumn(format="%.2fx"),
                    "RS Rating": st.column_config.NumberColumn(format="%.0f"),
                },
            )

            vcp_txt = ["###TAB_3_VCP_SETUPS"] + [f"NSE:{s}" for s in vcp_display["Symbol"].tolist()]
            st.download_button(
                label=f"Download VCP Watchlist (.txt) — {len(vcp_display)} stocks",
                data="\n".join(vcp_txt),
                file_name=f"tab3_vcp_setups_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
            )
        else:
            st.info("No stocks matched A+ or Building VCP today. Untick 'Show only VCP matches' above to inspect all Tab 3 VCP scores.")
    else:
        st.info("No liquid stocks found in the selected Tab 3 industries.")

# ==============================================================================
# TAB 4: EQUAL-WEIGHTED INDUSTRY INDEX CHARTS
# ==============================================================================
with tab4:
    selected_ind = st.selectbox("Select Industry Index", themes["Industry"].tolist())
    series = ind_indices[selected_ind].dropna()
    ema20 = series.ewm(span=20, adjust=False).mean()
    ema50 = series.ewm(span=50, adjust=False).mean()

    n50_al = nifty50.reindex(series.index).ffill().bfill()
    m150_al = midcap150.reindex(series.index).ffill().bfill()
    s250_al = smallcap250.reindex(series.index).ffill().bfill()

    rs_n50 = (series / n50_al) / (series.iloc[0] / n50_al.iloc[0]) * 100
    rs_m150 = (series / m150_al) / (series.iloc[0] / m150_al.iloc[0]) * 100
    rs_s250 = (series / s250_al) / (series.iloc[0] / s250_al.iloc[0]) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name=f"{selected_ind} (EW Index)", line=dict(width=2.4)))
    fig.add_trace(go.Scatter(x=ema20.index, y=ema20, name="20 EMA", line=dict(width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=ema50.index, y=ema50, name="50 EMA", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=rs_n50.index, y=rs_n50, name="RS vs Nifty 50", yaxis="y2", line=dict(width=1.3, dash="dash")))
    fig.add_trace(go.Scatter(x=rs_m150.index, y=rs_m150, name="RS vs Midcap 150", yaxis="y2", line=dict(width=1.3, dash="dashdot")))
    fig.add_trace(go.Scatter(x=rs_s250.index, y=rs_s250, name="RS vs Smallcap 250", yaxis="y2", line=dict(width=1.3, dash="longdash")))

    fig.update_layout(
        title=f"{selected_ind} — Equal-Weighted Liquid Index (Base = 100)",
        height=520,
        yaxis=dict(title="Equal-Weighted Index"),
        yaxis2=dict(title="Relative Strength (Rebased 100)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown(f"**Liquid Constituents in {selected_ind}:**")
    st.dataframe(stock_df[stock_df["Industry"] == selected_ind], width="stretch", hide_index=True)

# ==============================================================================
# TAB 5: STOCK SCREENER & WATCHLIST EXPORT
# ==============================================================================
with tab5:
    f1, f2, f3, f4 = st.columns(4)
    only_above_50 = f1.checkbox("Close Above 50 EMA", value=True)
    within_20_26w = f2.checkbox("Within 20% of 26W High", value=True)
    only_new_52w = f3.checkbox("Only New 52W Highs", value=False)
    min_rs_filter = f4.slider("Minimum RS Rating", 0, 95, 70)

    filtered = stock_df.copy()
    if only_above_50:
        filtered = filtered[filtered["Above 50 EMA"]]
    if within_20_26w:
        filtered = filtered[filtered["% From 26W High"] >= -20.0]
    if only_new_52w:
        filtered = filtered[filtered["New 52W High"]]
    filtered = filtered[filtered["RS Rating"] >= min_rs_filter]

    st.dataframe(
        filtered.drop(columns=["New 52W High", "New 52W Low"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Close": st.column_config.NumberColumn(format="%.2f"),
            "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Turnover (Cr)": st.column_config.NumberColumn(format="%.1f"),
            "ADR % (20D)": st.column_config.NumberColumn(format="%.2f%%"),
            "% From 52W High": st.column_config.NumberColumn(format="%+.1f%%"),
            "% From 26W High": st.column_config.NumberColumn(format="%+.1f%%"),
            "RS Rating": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    rank_order = dict(zip(themes["Industry"], themes["Rank"]))
    filtered["ThemeRank"] = filtered["Industry"].map(rank_order).fillna(999)
    tv_lines = []
    for ind_name, grp in filtered.sort_values(["ThemeRank", "RS Rating"], ascending=[True, False]).groupby("Industry", sort=False):
        tv_lines.append(f"###{ind_name.upper()}")
        tv_lines.extend([f"NSE:{sym}" for sym in grp["Symbol"].tolist()])

    st.download_button(
        label=f"Download Full Watchlist (.txt) — {len(filtered)} stocks grouped by Strong Theme",
        data="\n".join(tv_lines),
        file_name=f"nse_strong_themes_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain",
    )
