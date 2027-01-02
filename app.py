import gzip
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIG & DEFAULT LIQUIDITY FILTERS
# ==============================================================================
st.set_page_config(page_title="NSE Breadth & Strong Themes Ledger", layout="wide")

DATA_FILE = os.path.join("data", "nse_market_data.pkl.gz")
INDUSTRY_FILE = os.path.join("data", "industry_master.csv")

DEFAULT_MIN_AVG_VOL_10D = 100_000   # 10D average volume threshold
DEFAULT_MIN_TURNOVER_CR = 16.0      # 20D median turnover threshold (₹ Crore)
DEFAULT_MIN_PRICE = 30.0            # Minimum stock close price (₹)
DEFAULT_MIN_ADR_PCT = 2.5           # 20D ADR% threshold (auto-applied to Tabs 2–5)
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
# 2. CHART LINK & WATCHLIST HELPERS (TRADINGCHARTS + TRADINGVIEW)
# ==============================================================================
def build_chart_urls(symbols: pd.Series, tc_base: str) -> tuple[pd.Series, pd.Series]:
    clean_base = tc_base.rstrip("/")
    tc_urls = symbols.apply(lambda s: f"{clean_base}/#NSE:{s}")
    tv_urls = symbols.apply(
        lambda s: f"https://in.tradingview.com/chart/?symbol=NSE:{str(s).replace('&', '_').replace('-', '_')}"
    )
    return tc_urls, tv_urls


def render_stock_table_with_charts(
    df: pd.DataFrame,
    tc_base: str,
    export_prefix: str,
    section_title: str | None = None,
    show_industry: bool = True,
    max_rows: int | None = None,
):
    if df.empty:
        st.info("No liquid stocks match this selection today.")
        return

    view = df.head(max_rows).copy() if max_rows else df.copy()
    tc_urls, tv_urls = build_chart_urls(view["Symbol"], tc_base)
    view["TradingCharts"] = tc_urls
    view["TV Chart"] = tv_urls

    cols = ["Symbol", "TradingCharts", "TV Chart"]
    if show_industry and "Industry" in view.columns:
        cols.append("Industry")
    if "Stage" in view.columns:
        cols.append("Stage")
    if show_industry and "Theme Status" in view.columns:
        cols.append("Theme Status")
    for c in [
        "Close", "1D %", "20D %", "20D Med TO (Cr)", "Turnover (Cr)", "10D Avg Vol",
        "ADR % (20D)", "Above 50 EMA", "% From 52W High", "% From 52W Low", "% From 26W High", "RS Rating",
    ]:
        if c in view.columns:
            cols.append(c)

    st.dataframe(
        view[cols],
        width="stretch",
        hide_index=True,
        column_config={
            "TradingCharts": st.column_config.LinkColumn("TradingCharts", display_text="Open TC ↗"),
            "TV Chart": st.column_config.LinkColumn("TV Chart", display_text="Exact Chart ↗"),
            "Close": st.column_config.NumberColumn(format="%.2f"),
            "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "20D %": st.column_config.NumberColumn(format="%+.1f%%"),
            "20D Med TO (Cr)": st.column_config.NumberColumn(format="%.1f"),
            "Turnover (Cr)": st.column_config.NumberColumn(format="%.1f"),
            "10D Avg Vol": st.column_config.NumberColumn(format="%,.0f"),
            "ADR % (20D)": st.column_config.NumberColumn(format="%.2f%%"),
            "% From 52W High": st.column_config.NumberColumn(format="%+.1f%%"),
            "% From 52W Low": st.column_config.NumberColumn(format="%+.1f%%"),
            "% From 26W High": st.column_config.NumberColumn(format="%+.1f%%"),
            "RS Rating": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    syms = df["Symbol"].tolist()
    nse_list = [f"NSE:{s}" for s in syms]
    txt_lines = ([f"###{section_title.upper()}"] if section_title else []) + nse_list

    col_dl, col_cp = st.columns([1.2, 2.2])
    with col_dl:
        st.download_button(
            label=f"Import to TradingCharts / TV (.txt) — {len(syms)} stocks",
            data="\n".join(txt_lines),
            file_name=f"{export_prefix}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            key=f"dl_{export_prefix}_{len(syms)}_{abs(hash(str(section_title)))}",
        )
    with col_cp:
        with st.expander(f"Copy symbols list ({len(syms)} stocks)"):
            st.code(", ".join(nse_list), language="text")


# ==============================================================================
# 3. MARKET HEALTH & STAGE HELPERS
# ==============================================================================
def _classify_stage(c: float, e50: float, s150: float, s200: float, s200_prev20: float) -> str:
    if pd.isna(c) or pd.isna(e50):
        return "N/A"
    if pd.isna(s200) or pd.isna(s150):
        return "Stage 2A (New)" if c > e50 else "Stage 1/4 (New)"
    rising_200 = pd.notna(s200_prev20) and (s200 > s200_prev20)
    falling_200 = pd.notna(s200_prev20) and (s200 < s200_prev20)

    if c > e50 and c > s150 and c > s200 and s150 > s200 and rising_200:
        return "Stage 2 (Strong)"
    if c > s200 and c > e50:
        return "Stage 2A (Early)"
    if c < e50 and c < s150 and c < s200 and falling_200:
        return "Stage 4 (Avoid)"
    if c < e50 and c >= s200 * 0.97:
        return "Stage 3 (Caution)"
    return "Stage 1 (Basing)"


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
# 4. CORE ANALYTICS (TAB 1 = NO ADR FILTER | TABS 2–5 = AUTO ADR FILTER)
# ==============================================================================
def compute_analytics(
    data: dict,
    ind_map: pd.DataFrame,
    min_avg_vol_10d: int,
    min_turnover_cr: float,
    min_price: float,
    apply_adr_tabs2_5: bool,
    min_adr_pct: float,
    use_20d_median_turnover: bool,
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

    # Liquidity, Price & Volatility Filters
    avg_vol_10 = vol.rolling(10).mean()
    daily_turnover = close * vol
    med_turnover_20 = daily_turnover.rolling(20, min_periods=10).median()
    turnover_metric = med_turnover_20 if use_20d_median_turnover else daily_turnover
    adr_20 = ((high / low).rolling(20).mean() - 1.0) * 100.0

    # Base liquid universe (ALWAYS used for Tab 1 Market Health — no ADR% filter)
    base_liq_mask = (
        (avg_vol_10 > min_avg_vol_10d)
        & (turnover_metric > min_turnover_cr * 1e7)
        & (close > min_price)
    )
    # Swing universe (used for Tabs 2–5 — automatically applies 20D ADR% when enabled)
    swing_liq_mask = (
        base_liq_mask & (adr_20 > min_adr_pct)
        if apply_adr_tabs2_5
        else base_liq_mask
    )

    # Technical Indicators
    daily_ret = close.pct_change(fill_method=None)
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    sma_150 = close.rolling(150, min_periods=100).mean()
    sma_200 = close.rolling(200, min_periods=150).mean()
    sma_200_prev20 = sma_200.shift(20)

    high_1m = high.rolling(21, min_periods=15).max()
    low_1m = low.rolling(21, min_periods=15).min()
    high_3m = high.rolling(63, min_periods=45).max()
    low_3m = low.rolling(63, min_periods=45).min()
    high_26w = high.rolling(126, min_periods=90).max()
    low_26w = low.rolling(126, min_periods=90).min()
    high_52w = high.rolling(252, min_periods=180).max()
    low_52w = low.rolling(252, min_periods=180).min()

    ret_20d = close.pct_change(20, fill_method=None)

    # Weighted RS Rating (1–99 percentile across the full liquid NSE universe)
    rs_raw = (
        0.4 * close.pct_change(63, fill_method=None)
        + 0.2 * close.pct_change(126, fill_method=None)
        + 0.2 * close.pct_change(189, fill_method=None)
        + 0.2 * close.pct_change(245, fill_method=None)
    )
    rs_rating = rs_raw.where(base_liq_mask).rank(axis=1, pct=True) * 99.0

    # Equal-Weighted Industry Indices for Tabs 2–4 (uses swing_liq_mask)
    clean_swing_ret = daily_ret.clip(-0.25, 0.25).where(swing_liq_mask)
    ind_daily_ret = clean_swing_ret.T.groupby(sym_to_ind).mean().T.fillna(0.0)
    ind_indices = (1.0 + ind_daily_ret).cumprod() * 100.0

    # ==========================================================================
    # TAB 1 HISTORICAL MARKET HEALTH LEDGER (USES base_liq_mask — ADR% OFF)
    # ==========================================================================
    liq_count_s = base_liq_mask.sum(axis=1).replace(0, np.nan)
    adv_s = ((daily_ret > 0) & base_liq_mask).sum(axis=1)
    dec_s = ((daily_ret < 0) & base_liq_mask).sum(axis=1)
    pct_20_s = ((close > ema_20) & base_liq_mask).sum(axis=1) / liq_count_s * 100.0
    pct_50_s = ((close > ema_50) & base_liq_mask).sum(axis=1) / liq_count_s * 100.0
    pct_200_s = ((close > sma_200) & base_liq_mask).sum(axis=1) / liq_count_s * 100.0

    new_52w_hi_s = ((high >= high_52w * 0.9995) & base_liq_mask).sum(axis=1)
    new_52w_lo_s = ((low <= low_52w * 1.0005) & base_liq_mask).sum(axis=1)
    net_52w_s = new_52w_hi_s - new_52w_lo_s

    near_52w_hi_s = ((close >= high_52w * 0.95) & base_liq_mask).sum(axis=1)
    near_52w_lo_s = ((close <= low_52w * 1.05) & base_liq_mask).sum(axis=1)

    thrust_s = ((ret_20d >= 0.25) & base_liq_mask).sum(axis=1) - ((ret_20d <= -0.25) & base_liq_mask).sum(axis=1)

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

    today_base_liq = base_liq_mask.iloc[-1]
    liq_syms_base = today_base_liq[today_base_liq].index
    today_swing_liq = swing_liq_mask.iloc[-1]
    liq_syms_swing = today_swing_liq[today_swing_liq].index

    if len(liq_syms_base) == 0:
        return None, health_history, pd.DataFrame(), pd.DataFrame(), ind_indices, nifty50, midcap150, smallcap250, pd.DataFrame(), pd.DataFrame()

    def _build_stock_df(syms: pd.Index) -> pd.DataFrame:
        if len(syms) == 0:
            return pd.DataFrame(columns=[
                "Symbol", "Industry", "Stage", "Theme Status", "Close", "1D %", "20D %",
                "20D Med TO (Cr)", "Turnover (Cr)", "10D Avg Vol", "ADR % (20D)",
                "Above 20 EMA", "Above 50 EMA", "Above 200 DMA", "% From 52W High",
                "% From 52W Low", "% From 26W High", "New 1M High", "New 1M Low",
                "New 3M High", "New 3M Low", "New 26W High", "New 26W Low",
                "New 52W High", "New 52W Low", "Near 52W High", "Near 52W Low", "RS Rating",
            ])
        c_s = close.iloc[-1][syms]
        h_s = high.iloc[-1][syms]
        l_s = low.iloc[-1][syms]
        l52_s = low_52w.iloc[-1][syms].replace(0, np.nan)
        e50_s = ema_50.iloc[-1][syms]
        s150_s = sma_150.iloc[-1][syms]
        s200_s = sma_200.iloc[-1][syms]
        s200_p20_s = sma_200_prev20.iloc[-1][syms]
        stages = [
            _classify_stage(c_s.iloc[i], e50_s.iloc[i], s150_s.iloc[i], s200_s.iloc[i], s200_p20_s.iloc[i])
            for i in range(len(syms))
        ]
        return pd.DataFrame({
            "Symbol": syms,
            "Industry": sym_to_ind.loc[syms].values,
            "Stage": stages,
            "Close": c_s.values,
            "1D %": (daily_ret.iloc[-1][syms] * 100).values,
            "20D %": (ret_20d.iloc[-1][syms] * 100).values,
            "20D Med TO (Cr)": (med_turnover_20.iloc[-1][syms] / 1e7).values,
            "Turnover (Cr)": (daily_turnover.iloc[-1][syms] / 1e7).values,
            "10D Avg Vol": avg_vol_10.iloc[-1][syms].values,
            "ADR % (20D)": adr_20.iloc[-1][syms].values,
            "Above 20 EMA": (c_s > ema_20.iloc[-1][syms]).values,
            "Above 50 EMA": (c_s > e50_s).values,
            "Above 200 DMA": (c_s > s200_s).values,
            "% From 52W High": ((c_s / high_52w.iloc[-1][syms] - 1) * 100).values,
            "% From 52W Low": ((c_s / l52_s - 1) * 100).values,
            "% From 26W High": ((c_s / high_26w.iloc[-1][syms] - 1) * 100).values,
            "New 1M High": (h_s >= high_1m.iloc[-1][syms] * 0.9995).values,
            "New 1M Low": (l_s <= low_1m.iloc[-1][syms] * 1.0005).values,
            "New 3M High": (h_s >= high_3m.iloc[-1][syms] * 0.9995).values,
            "New 3M Low": (l_s <= low_3m.iloc[-1][syms] * 1.0005).values,
            "New 26W High": (h_s >= high_26w.iloc[-1][syms] * 0.9995).values,
            "New 26W Low": (l_s <= low_26w.iloc[-1][syms] * 1.0005).values,
            "New 52W High": (h_s >= high_52w.iloc[-1][syms] * 0.9995).values,
            "New 52W Low": (l_s <= low_52w.iloc[-1][syms] * 1.0005).values,
            "Near 52W High": (c_s >= high_52w.iloc[-1][syms] * 0.95).values,
            "Near 52W Low": (c_s <= low_52w.iloc[-1][syms] * 1.05).values,
            "RS Rating": rs_rating.iloc[-1][syms].values,
        }).sort_values("RS Rating", ascending=False).reset_index(drop=True)

    health_stock_df = _build_stock_df(liq_syms_base)
    swing_stock_df = _build_stock_df(liq_syms_swing)

    c_last = close.iloc[-1][liq_syms_base]
    hl_table = pd.DataFrame([
        {
            "Timeframe": "1-Month (21D)",
            "New Highs": int(health_stock_df["New 1M High"].sum()),
            "New Lows": int(health_stock_df["New 1M Low"].sum()),
            "Within 5% Hi": int((c_last >= high_1m.iloc[-1][liq_syms_base] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_1m.iloc[-1][liq_syms_base] * 1.05).sum()),
        },
        {
            "Timeframe": "3-Month (63D)",
            "New Highs": int(health_stock_df["New 3M High"].sum()),
            "New Lows": int(health_stock_df["New 3M Low"].sum()),
            "Within 5% Hi": int((c_last >= high_3m.iloc[-1][liq_syms_base] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_3m.iloc[-1][liq_syms_base] * 1.05).sum()),
        },
        {
            "Timeframe": "6-Month / 26W",
            "New Highs": int(health_stock_df["New 26W High"].sum()),
            "New Lows": int(health_stock_df["New 26W Low"].sum()),
            "Within 5% Hi": int((c_last >= high_26w.iloc[-1][liq_syms_base] * 0.95).sum()),
            "Within 5% Lo": int((c_last <= low_26w.iloc[-1][liq_syms_base] * 1.05).sum()),
        },
        {
            "Timeframe": "52-Week (252D)",
            "New Highs": int(health_stock_df["New 52W High"].sum()),
            "New Lows": int(health_stock_df["New 52W Low"].sum()),
            "Within 5% Hi": int(health_stock_df["Near 52W High"].sum()),
            "Within 5% Lo": int(health_stock_df["Near 52W Low"].sum()),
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
        "swing_liquid_count": int(len(liq_syms_swing)),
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

    # Industry Snapshot Helper for Tabs 2–4 (uses swing_liq_mask)
    def score_industries_at(pos: int) -> pd.DataFrame:
        mask_row = swing_liq_mask.iloc[pos]
        active = mask_row[mask_row].index
        empty_cols = [
            "Stocks", "Pct_Above_50EMA", "Pct_Within_20_26W",
            "Pct_Within_15_52W", "Median_RS", "Composite", "Rank",
        ]
        if len(active) == 0:
            return pd.DataFrame(columns=empty_cols)
        frame = pd.DataFrame({
            "Industry": sym_to_ind.loc[active],
            "Above50": (close.iloc[pos][active] > ema_50.iloc[pos][active]).astype(float),
            "Near26W": (close.iloc[pos][active] >= high_26w.iloc[pos][active] * 0.80).astype(float),
            "Near52W": (close.iloc[pos][active] >= high_52w.iloc[pos][active] * 0.85).astype(float),
            "RS": rs_rating.iloc[pos][active],
        })
        frame = frame[frame["Industry"] != "Other / Unclassified"]
        if frame.empty:
            return pd.DataFrame(columns=empty_cols)
        grp = frame.groupby("Industry").agg(
            Stocks=("RS", "count"),
            Pct_Above_50EMA=("Above50", lambda s: s.mean() * 100),
            Pct_Within_20_26W=("Near26W", lambda s: s.mean() * 100),
            Pct_Within_15_52W=("Near52W", lambda s: s.mean() * 100),
            Median_RS=("RS", "median"),
        )
        grp = grp[grp["Stocks"] >= min_stocks_per_ind].copy()
        if grp.empty:
            return pd.DataFrame(columns=empty_cols)
        grp["Composite"] = (
            0.40 * grp["Median_RS"].fillna(50)
            + 0.35 * grp["Pct_Above_50EMA"]
            + 0.25 * grp["Pct_Within_20_26W"]
        )
        grp["Rank"] = grp["Composite"].rank(ascending=False, method="min").astype(int)
        return grp

    today_tbl = score_industries_at(-1)
    prev5_tbl = score_industries_at(-6) if len(close) > 10 else today_tbl.copy()

    if today_tbl.empty:
        themes = pd.DataFrame()
    else:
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

        ind_to_syms = {}
        for ind_name, grp in swing_stock_df.groupby("Industry"):
            syms = grp.sort_values("RS Rating", ascending=False)["Symbol"].tolist()
            preview = ", ".join(syms[:6]) + (f" (+{len(syms) - 6})" if len(syms) > 6 else "")
            ind_to_syms[ind_name] = preview
        themes["Top Symbols"] = [ind_to_syms.get(ind, "") for ind in themes.index]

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

    # Map each stock's granular Industry Verdict onto the stock tables
    if themes.empty:
        health_stock_df["Theme Status"] = "—"
        swing_stock_df["Theme Status"] = "—"
    else:
        verdict_map = themes.set_index("Industry")["Verdict"]
        health_stock_df["Theme Status"] = health_stock_df["Industry"].map(verdict_map).fillna("—")
        swing_stock_df["Theme Status"] = swing_stock_df["Industry"].map(verdict_map).fillna("—")

    return (
        pulse, health_history, hl_table, themes, ind_indices,
        nifty50, midcap150, smallcap250, health_stock_df, swing_stock_df,
    )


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
    if themes.empty:
        return pd.DataFrame()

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
    use_med_to = st.checkbox("Use 20D Median Turnover (filters 1-day spikes)", value=True)
    min_price = st.number_input("Stock Price Above (₹)", value=DEFAULT_MIN_PRICE, step=10.0)
    apply_adr_tabs2_5 = st.checkbox("Auto-apply 20D ADR% to Tabs 2–5 (OFF on Tab 1)", value=True)
    min_adr = st.number_input("Min 20D ADR% (Tabs 2–5)", value=DEFAULT_MIN_ADR_PCT, step=0.5, disabled=not apply_adr_tabs2_5)
    min_stocks = st.slider("Min Liquid Stocks per Industry", 2, 10, DEFAULT_MIN_STOCKS_PER_IND)

    st.divider()
    st.header("Chart Launcher")
    tc_choice = st.radio(
        "TradingCharts Link Opens:",
        ["tradingcharts.co (Standalone)", "charts.dhan.co (Dhan Login)"],
        index=0,
    )
    tc_base_url = "https://tradingcharts.co" if "tradingcharts.co" in tc_choice else "https://charts.dhan.co"
    st.caption("Tip: Click **Exact Chart ↗** for 1-click TradingView chart, or **Import to TradingCharts (.txt)** to bulk-load any list into your TradingCharts watchlist.")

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

(
    pulse, health_history, hl_table, themes, ind_indices,
    nifty50, midcap150, smallcap250, health_stock_df, stock_df,
) = compute_analytics(
    data=data,
    ind_map=ind_map,
    min_avg_vol_10d=min_avg_vol,
    min_turnover_cr=min_turnover,
    min_price=min_price,
    apply_adr_tabs2_5=apply_adr_tabs2_5,
    min_adr_pct=min_adr,
    use_20d_median_turnover=use_med_to,
    min_stocks_per_ind=min_stocks,
)

if pulse is None:
    st.warning("No stocks passed your current liquidity filters. Try lowering volume, turnover, or price in the sidebar.")
    st.stop()

emerging_df = score_emerging_industries(
    themes=themes,
    ind_indices=ind_indices,
    min_rank_jump=4,
    min_breadth_sweet=45.0,
    max_breadth_sweet=75.0,
    min_stocks=min_stocks,
)

adr_status_note = (
    f"20D ADR% > {min_adr:.1f}% auto-ON for Tabs 2–5 ({pulse['swing_liquid_count']} swing stocks) | OFF on Tab 1 ({pulse['liquid_count']} liquid stocks)"
    if apply_adr_tabs2_5
    else f"20D ADR% filter OFF across all tabs ({pulse['liquid_count']} liquid stocks)"
)

st.caption(
    f"Market Close: **{pulse['as_of']}** | Auto-Updated: **{data.get('updated_at', '—')}** | "
    f"Universe: **{data.get('source_label', 'All NSE')}** | {adr_status_note}"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Market Health",
    "2. Strong Themes",
    "3. Emerging Shortlist",
    "4. Industry Index Charts",
    "5. Stock Screener & TV Export",
])

# ==============================================================================
# TAB 1: MARKET HEALTH (20D ADR% ALWAYS OFF AUTOMATICALLY)
# ==============================================================================
with tab1:
    st.caption(f"Tab 1 Market Health uses all **{pulse['liquid_count']} liquid stocks** (20D ADR% filter is automatically OFF here for pure market breadth).")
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

    st.subheader("Inspect Stock Symbols Behind Any Market Health Count")
    buckets = {
        f"New 52-Week Highs ({int(health_stock_df['New 52W High'].sum())})": health_stock_df[health_stock_df["New 52W High"]],
        f"New 52-Week Lows ({int(health_stock_df['New 52W Low'].sum())})": health_stock_df[health_stock_df["New 52W Low"]],
        f"Near 52-Week Highs — Within 5% ({int(health_stock_df['Near 52W High'].sum())})": health_stock_df[health_stock_df["Near 52W High"]],
        f"Near 52-Week Lows — Within 5% ({int(health_stock_df['Near 52W Low'].sum())})": health_stock_df[health_stock_df["Near 52W Low"]],
        f"New 26-Week Highs ({int(health_stock_df['New 26W High'].sum())})": health_stock_df[health_stock_df["New 26W High"]],
        f"New 26-Week Lows ({int(health_stock_df['New 26W Low'].sum())})": health_stock_df[health_stock_df["New 26W Low"]],
        f"New 3-Month Highs ({int(health_stock_df['New 3M High'].sum())})": health_stock_df[health_stock_df["New 3M High"]],
        f"New 1-Month Highs ({int(health_stock_df['New 1M High'].sum())})": health_stock_df[health_stock_df["New 1M High"]],
        f"Monthly Thrust Winners: +25% in 20D ({int((health_stock_df['20D %'] >= 25.0).sum())})": health_stock_df[health_stock_df["20D %"] >= 25.0].sort_values("20D %", ascending=False),
        f"Monthly Thrust Losers: -25% in 20D ({int((health_stock_df['20D %'] <= -25.0).sum())})": health_stock_df[health_stock_df["20D %"] <= -25.0].sort_values("20D %", ascending=True),
        f"Today's Advancers ({int((health_stock_df['1D %'] > 0).sum())})": health_stock_df[health_stock_df["1D %"] > 0].sort_values("1D %", ascending=False),
        f"Today's Decliners ({int((health_stock_df['1D %'] < 0).sum())})": health_stock_df[health_stock_df["1D %"] < 0].sort_values("1D %", ascending=True),
        f"Above 50 EMA ({int(health_stock_df['Above 50 EMA'].sum())})": health_stock_df[health_stock_df["Above 50 EMA"]],
        f"Above 200 DMA ({int(health_stock_df['Above 200 DMA'].sum())})": health_stock_df[health_stock_df["Above 200 DMA"]],
    }
    selected_bucket = st.selectbox("Select Market Health Bucket to View Symbols:", list(buckets.keys()))
    clean_slug = selected_bucket.split("(")[0].strip().lower().replace(" ", "_").replace("—", "")
    render_stock_table_with_charts(
        buckets[selected_bucket],
        tc_base=tc_base_url,
        export_prefix=f"nse_{clean_slug}",
        section_title=selected_bucket.split("(")[0].strip(),
    )

    st.divider()

    st.subheader("Highs vs. Lows Across Timeframes")
    st.dataframe(
        hl_table,
        width="stretch",
        hide_index=True,
        column_config={"Net New (H−L)": st.column_config.NumberColumn(format="%+d")},
    )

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
# TAB 2: STRONG THEMES (AUTO 20D ADR% FILTER APPLIED)
# ==============================================================================
with tab2:
    st.subheader("Strong Themes Ranked by Liquid Strength & Triple-Benchmark RS")
    if apply_adr_tabs2_5:
        st.caption(f"20D ADR% > **{min_adr:.1f}%** is automatically ON here (**{pulse['swing_liquid_count']}** swing-ready liquid stocks).")

    if themes.empty:
        st.warning("No industries have enough stocks passing your current Liquidity + 20D ADR% filters. Try lowering Min 20D ADR% or Min Liquid Stocks per Industry in the sidebar.")
    else:
        display_cols = [
            "Rank", "5D Rank Shift", "Industry", "Verdict", "Steam Check",
            "Stocks", "Top Symbols", "1D %", "5D %", "Pct_Above_50EMA", "Pct_Within_15_52W",
            "Median_RS", "RS vs N50 (20D)", "RS vs Mid150 (20D)", "RS vs Sml250 (20D)",
        ]
        st.dataframe(
            themes[display_cols].rename(columns={
                "Pct_Above_50EMA": "% Above 50 EMA",
                "Pct_Within_15_52W": "% Near 52W High",
                "Median_RS": "Median RS",
            }),
            width="stretch",
            hide_index=True,
            column_config={
                "Top Symbols": st.column_config.TextColumn("Top Liquid Symbols", width="large"),
                "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
                "5D %": st.column_config.NumberColumn(format="%+.2f%%"),
                "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
                "% Near 52W High": st.column_config.NumberColumn(format="%.1f%%"),
                "Median RS": st.column_config.NumberColumn(format="%.1f"),
                "RS vs N50 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RS vs Mid150 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RS vs Sml250 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )

        st.divider()
        st.subheader("Open Any Strong Theme's Stocks in TradingCharts / TradingView")
        theme_options = [
            f"#{r['Rank']} {r['Industry']} ({int(r['Stocks'])} stocks — {r['Verdict']})"
            for _, r in themes.iterrows()
        ]
        chosen_theme_label = st.selectbox("Select Strong Theme to Inspect All Symbols:", theme_options)
        chosen_theme_ind = themes.iloc[theme_options.index(chosen_theme_label)]["Industry"]
        theme_stocks = stock_df[stock_df["Industry"] == chosen_theme_ind]
        render_stock_table_with_charts(
            theme_stocks,
            tc_base=tc_base_url,
            export_prefix=f"theme_{chosen_theme_ind.lower().replace(' ', '_')}",
            section_title=chosen_theme_ind,
            show_industry=False,
        )

# ==============================================================================
# TAB 3: EMERGING SHORTLIST (AUTO 20D ADR% FILTER APPLIED)
# ==============================================================================
with tab3:
    st.subheader("Auto-Flagged Emerging Industries (50-DMA Inflection + Rank Jump + RS)")
    if apply_adr_tabs2_5:
        st.caption(f"20D ADR% > **{min_adr:.1f}%** is automatically ON here (**{pulse['swing_liquid_count']}** swing-ready liquid stocks).")

    if emerging_df.empty:
        st.warning("No industries match your current Liquidity + 20D ADR% filters. Try lowering Min 20D ADR% or Min Liquid Stocks per Industry in the sidebar.")
    else:
        show_all = st.checkbox("Show all industries (including unflagged)", value=False)
        view_em = emerging_df if show_all else emerging_df[
            emerging_df["Emerging Flag"].isin(["PRIME EMERGING", "EARLY INFLECTION"])
        ]

        em_cols = [
            "Emerging Flag", "Emerging Score", "Industry", "Stocks", "Top Symbols", "Rank",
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
                "Top Symbols": st.column_config.TextColumn("Top Liquid Symbols", width="large"),
                "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
                "5D Breadth Delta": st.column_config.NumberColumn(format="%+.1f pp"),
                "RS vs N50 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RS vs Mid150 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RS vs Sml250 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
                "EW % From 20EMA": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )

        st.divider()
        st.subheader("Inspect Stocks Inside Emerging Industries")
        em_source_df = view_em if not view_em.empty else emerging_df.head(10)
        em_choice_labels = [
            f"{r['Industry']} — Score {r['Emerging Score']:.0f} ({int(r['Stocks'])} stocks)"
            for _, r in em_source_df.iterrows()
        ]
        chosen_em_label = st.selectbox("Select Industry to Open Symbols:", em_choice_labels)
        chosen_em_ind = em_source_df.iloc[em_choice_labels.index(chosen_em_label)]["Industry"]
        render_stock_table_with_charts(
            stock_df[stock_df["Industry"] == chosen_em_ind],
            tc_base=tc_base_url,
            export_prefix=f"emerging_{chosen_em_ind.lower().replace(' ', '_')}",
            section_title=chosen_em_ind,
            show_industry=False,
        )

        st.divider()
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
                label=f"Download Combined Emerging Watchlist (.txt) — {len(em_stocks)} setups across {len(flagged_inds)} themes",
                data="\n".join(tv_lines),
                file_name=f"nse_emerging_shortlist_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
            )
        else:
            st.info("No industries currently trigger PRIME EMERGING or EARLY INFLECTION. Tick 'Show all industries' above to inspect top-scoring candidates.")

# ==============================================================================
# TAB 4: EQUAL-WEIGHTED INDUSTRY INDEX CHARTS (AUTO 20D ADR% FILTER APPLIED)
# ==============================================================================
with tab4:
    if apply_adr_tabs2_5:
        st.caption(f"20D ADR% > **{min_adr:.1f}%** is automatically ON here (**{pulse['swing_liquid_count']}** swing-ready liquid stocks).")

    if themes.empty:
        st.warning("No industries match your current Liquidity + 20D ADR% filters. Try lowering Min 20D ADR% in the sidebar.")
    else:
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
        render_stock_table_with_charts(
            stock_df[stock_df["Industry"] == selected_ind],
            tc_base=tc_base_url,
            export_prefix=f"ind_{selected_ind.lower().replace(' ', '_')}",
            section_title=selected_ind,
            show_industry=False,
        )

# ==============================================================================
# TAB 5: STOCK SCREENER & WATCHLIST EXPORT (AUTO 20D ADR% FILTER APPLIED)
# ==============================================================================
with tab5:
    if apply_adr_tabs2_5:
        st.caption(f"20D ADR% > **{min_adr:.1f}%** is automatically ON here (**{pulse['swing_liquid_count']}** swing-ready liquid stocks).")

    f1, f2, f3 = st.columns(3)
    only_above_50 = f1.checkbox("Close Above 50 EMA", value=False)
    within_20_26w = f2.checkbox("Within 20% of 26W High", value=True)
    only_new_52w = f3.checkbox("Only New 52W Highs", value=False)

    s1, s2 = st.columns(2)
    min_rs_filter = s1.slider("Minimum RS Rating", 0, 95, 40)
    min_up_52w_low = s2.slider("Min % Up From 52W Low", 0, 150, 20, step=5, format="%d%%")

    m1, m2 = st.columns(2)
    stage_options = [
        "Stage 2 (Strong)",
        "Stage 2A (Early)",
        "Stage 1 (Basing)",
        "Stage 3 (Caution)",
        "Stage 4 (Avoid)",
        "Stage 2A (New)",
        "Stage 1/4 (New)",
    ]
    selected_stages = m1.multiselect("Filter by Stock Stage (empty = All)", stage_options, default=[])
    selected_theme_statuses = m2.multiselect(
        "Filter by Theme Status (empty = All)",
        ["Leading", "Improving", "Mixed", "Weakening"],
        default=[],
    )

    filtered = stock_df.copy()
    if only_above_50:
        filtered = filtered[filtered["Above 50 EMA"]]
    if within_20_26w:
        filtered = filtered[filtered["% From 26W High"] >= -20.0]
    if only_new_52w:
        filtered = filtered[filtered["New 52W High"]]
    filtered = filtered[filtered["RS Rating"] >= min_rs_filter]
    if min_up_52w_low > 0:
        filtered = filtered[filtered["% From 52W Low"] >= min_up_52w_low]
    if selected_stages:
        filtered = filtered[filtered["Stage"].isin(selected_stages)]
    if selected_theme_statuses:
        filtered = filtered[filtered["Theme Status"].isin(selected_theme_statuses)]

    render_stock_table_with_charts(
        filtered,
        tc_base=tc_base_url,
        export_prefix="nse_screener_filtered",
        section_title="FILTERED SCREENER",
        show_industry=True,
    )

    if not filtered.empty:
        rank_order = dict(zip(themes["Industry"], themes["Rank"])) if not themes.empty else {}
        grouped_df = filtered.copy()
        grouped_df["ThemeRank"] = grouped_df["Industry"].map(rank_order).fillna(999)
        tv_lines = []
        for ind_name, grp in grouped_df.sort_values(["ThemeRank", "RS Rating"], ascending=[True, False]).groupby("Industry", sort=False):
            tv_lines.append(f"###{ind_name.upper()}")
            tv_lines.extend([f"NSE:{sym}" for sym in grp["Symbol"].tolist()])

        st.download_button(
            label=f"Download Grouped Watchlist (.txt) — {len(filtered)} stocks sorted by Strong Theme",
            data="\n".join(tv_lines),
            file_name=f"nse_strong_themes_grouped_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )
