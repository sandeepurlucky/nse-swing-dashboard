import io
import os
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & DEFAULT LIQUIDITY FILTERS
# ==============================================================================
st.set_page_config(page_title="NSE Breadth & Strong Themes Ledger", layout="wide")

CACHE_FILE = "nse_price_cache.pkl"
CUSTOM_INDUSTRY_CSV = "nse_industries.csv"

NIFTY_TOTAL_MKT_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"
NIFTY_500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

DEFAULT_MIN_AVG_VOL_10D = 100_000   # 10D average volume threshold
DEFAULT_MIN_TURNOVER_CR = 18.0      # Daily turnover threshold (₹ Crore)
DEFAULT_MIN_ADR_PCT = 2.5           # Optional 20D ADR% threshold
DEFAULT_MIN_STOCKS_PER_IND = 3      # Min liquid stocks per industry


# ==============================================================================
# 1. LOAD NSE SYMBOL -> INDUSTRY MASTER MAP (WITH SAFE FALLBACKS)
# ==============================================================================
def _clean_ind_df(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {c.strip().lower(): c for c in df.columns}
    sym_col = col_map.get("symbol") or col_map.get("ticker")
    ind_col = col_map.get("industry") or col_map.get("sector")
    if not sym_col or not ind_col:
        raise ValueError("CSV must contain 'Symbol' and 'Industry' columns.")
    out = df[[sym_col, ind_col]].copy()
    out.columns = ["Symbol", "Industry"]
    out["Symbol"] = out["Symbol"].astype(str).str.strip().str.upper()
    out["Industry"] = out["Industry"].astype(str).str.strip()
    out = out[out["Symbol"].ne("") & out["Industry"].ne("")]
    return out.dropna().drop_duplicates(subset=["Symbol"]).reset_index(drop=True)


@st.cache_data(ttl=86400)
def fetch_default_industry_map() -> tuple[pd.DataFrame | None, str]:
    """
    Tries custom repo CSV first, then NSE Nifty Total Market (~750 stocks),
    then Nifty 500. Returns (df, source_label).
    """
    if os.path.exists(CUSTOM_INDUSTRY_CSV):
        return _clean_ind_df(pd.read_csv(CUSTOM_INDUSTRY_CSV)), "Custom Repo CSV (nse_industries.csv)"

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    for url, label in [
        (NIFTY_TOTAL_MKT_URL, "Nifty Total Market (750)"),
        (NIFTY_500_URL, "Nifty 500"),
    ]:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            df = pd.read_csv(io.BytesIO(resp.content))
            return _clean_ind_df(df), label
        except Exception:
            continue

    return None, "Unavailable"


# ==============================================================================
# 2. DOWNLOAD & CACHE 15 MONTHS OF NSE EOD DATA + DUAL BENCHMARKS
# ==============================================================================
def _strip_tz(df_or_s):
    df_or_s.index = pd.to_datetime(df_or_s.index).tz_localize(None)
    return df_or_s.sort_index()


def fetch_ohlcv_data(symbols: list[str], force_refresh: bool = False) -> dict:
    if (not force_refresh) and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                cached = pickle.load(f)
            if set(symbols[:20]).issubset(set(cached.get("all_requested", []))):
                return cached
        except Exception:
            pass

    yf_tickers = [f"{s}.NS" for s in symbols]
    chunk_size = 75
    close_parts, high_parts, low_parts, vol_parts = [], [], [], []

    progress = st.progress(0, text="Downloading 15 months of NSE EOD data (first run takes 1–2 mins)...")
    total_chunks = max(1, (len(yf_tickers) + chunk_size - 1) // chunk_size)

    for idx, start in enumerate(range(0, len(yf_tickers), chunk_size)):
        batch = yf_tickers[start : start + chunk_size]
        try:
            raw = yf.download(
                batch,
                period="15mo",
                interval="1d",
                auto_adjust=True,
                group_by="column",
                threads=True,
                progress=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    c = raw["Close"].copy()
                    h = raw["High"].copy()
                    l = raw["Low"].copy()
                    v = raw["Volume"].copy()
                else:
                    sym = batch[0]
                    c = raw[["Close"]].rename(columns={"Close": sym})
                    h = raw[["High"]].rename(columns={"High": sym})
                    l = raw[["Low"]].rename(columns={"Low": sym})
                    v = raw[["Volume"]].rename(columns={"Volume": sym})

                for frame in (c, h, l, v):
                    if isinstance(frame, pd.Series):
                        frame = frame.to_frame()
                    frame.columns = [str(col).replace(".NS", "") for col in frame.columns]

                close_parts.append(c)
                high_parts.append(h)
                low_parts.append(l)
                vol_parts.append(v)
        except Exception:
            pass

        progress.progress((idx + 1) / total_chunks, text=f"Downloaded batch {idx + 1}/{total_chunks}...")
        time.sleep(0.25)

    # Fetch Dual Benchmarks: Nifty 500 (^CRSLDX) & MidSmall 400 proxy (^CNXMID + ^CNXSC)
    bench_raw = yf.download(
        ["^CRSLDX", "^CNXMID", "^CNXSC", "^NSEI"],
        period="15mo",
        interval="1d",
        auto_adjust=True,
        group_by="column",
        progress=False,
    )
    bench_close = bench_raw["Close"] if isinstance(bench_raw.columns, pd.MultiIndex) else bench_raw
    bench_close = _strip_tz(bench_close)

    def _get_col(name):
        if name in bench_close.columns and bench_close[name].dropna().shape[0] > 20:
            return bench_close[name].dropna()
        return None

    n500 = _get_col("^CRSLDX")
    if n500 is None:
        n500 = _get_col("^NSEI")
    n500 = n500.rename("NIFTY500") if n500 is not None else pd.Series(dtype=float, name="NIFTY500")

    mid = _get_col("^CNXMID")
    sml = _get_col("^CNXSC")
    if mid is not None and sml is not None:
        ms_ret = 0.5 * mid.pct_change(fill_method=None) + 0.5 * sml.pct_change(fill_method=None)
        ms400 = ((1.0 + ms_ret.fillna(0.0)).cumprod() * 100.0).rename("MIDSMALL400")
    elif mid is not None:
        ms400 = mid.rename("MIDSMALL400")
    elif sml is not None:
        ms400 = sml.rename("MIDSMALL400")
    else:
        ms400 = n500.rename("MIDSMALL400")

    progress.empty()

    def _merge(parts):
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, axis=1)
        df = df.loc[:, ~df.columns.duplicated()]
        return _strip_tz(df)

    data = {
        "updated_at": datetime.now().strftime("%d %b %Y, %H:%M UTC"),
        "all_requested": symbols,
        "close": _merge(close_parts),
        "high": _merge(high_parts),
        "low": _merge(low_parts),
        "volume": _merge(vol_parts),
        "nifty500": n500,
        "midsmall400": ms400,
    }

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(data, f)

    return data


# ==============================================================================
# 3. CORE ANALYTICS (BREADTH PULSE, EQUAL-WEIGHTED INDICES & STRONG THEMES)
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

    nifty500 = data["nifty500"].reindex(close.index).ffill()
    midsmall400 = data["midsmall400"].reindex(close.index).ffill()

    # Liquidity & Volatility Filters
    avg_vol_10 = vol.rolling(10).mean()
    daily_turnover = close * vol
    turnover_metric = daily_turnover.rolling(10).mean() if use_10d_avg_turnover else daily_turnover
    adr_20 = ((high / low).rolling(20).mean() - 1.0) * 100.0

    liq_mask = (avg_vol_10 > min_avg_vol_10d) & (turnover_metric > min_turnover_cr * 1e7)
    if apply_adr_filter:
        liq_mask = liq_mask & (adr_20 > min_adr_pct)

    # Technical Indicators
    daily_ret = close.pct_change(fill_method=None)
    ema_50 = close.ewm(span=50, adjust=False).mean()
    sma_200 = close.rolling(200).mean()
    high_26w = high.rolling(126).max()
    low_26w = low.rolling(126).min()
    ret_20d = close.pct_change(20, fill_method=None)

    # Weighted Relative Strength Rating (1-99 percentile across liquid stocks)
    rs_raw = (
        0.4 * close.pct_change(63, fill_method=None)
        + 0.2 * close.pct_change(126, fill_method=None)
        + 0.2 * close.pct_change(189, fill_method=None)
        + 0.2 * close.pct_change(245, fill_method=None)
    )
    rs_rating = rs_raw.where(liq_mask).rank(axis=1, pct=True) * 99.0

    # Equal-Weighted Industry Indices (Base = 100)
    clean_liq_ret = daily_ret.clip(-0.25, 0.25).where(liq_mask)
    ind_daily_ret = clean_liq_ret.T.groupby(sym_to_ind).mean().T.fillna(0.0)
    ind_indices = (1.0 + ind_daily_ret).cumprod() * 100.0

    # Market Breadth Pulse (Latest Session)
    today_liq = liq_mask.iloc[-1]
    liq_syms_today = today_liq[today_liq].index

    if len(liq_syms_today) == 0:
        return None, pd.DataFrame(), ind_indices, nifty500, midsmall400, pd.DataFrame()

    adv = int((daily_ret.iloc[-1][liq_syms_today] > 0).sum())
    dec = int((daily_ret.iloc[-1][liq_syms_today] < 0).sum())
    pct_above_50 = float((close.iloc[-1][liq_syms_today] > ema_50.iloc[-1][liq_syms_today]).mean() * 100)
    pct_above_200 = float((close.iloc[-1][liq_syms_today] > sma_200.iloc[-1][liq_syms_today]).mean() * 100)
    near_26w_hi = int((close.iloc[-1][liq_syms_today] >= high_26w.iloc[-1][liq_syms_today] * 0.95).sum())
    near_26w_lo = int((close.iloc[-1][liq_syms_today] <= low_26w.iloc[-1][liq_syms_today] * 1.05).sum())
    monthly_thrust = int(
        (ret_20d.iloc[-1][liq_syms_today] >= 0.25).sum()
        - (ret_20d.iloc[-1][liq_syms_today] <= -0.25).sum()
    )

    pulse = {
        "as_of": close.index[-1].strftime("%d %b %Y"),
        "liquid_count": len(liq_syms_today),
        "adv": adv,
        "dec": dec,
        "pct_above_50": pct_above_50,
        "pct_above_200": pct_above_200,
        "near_26w_hi": near_26w_hi,
        "near_26w_lo": near_26w_lo,
        "monthly_thrust": monthly_thrust,
        "n500_1d": float(nifty500.pct_change(1, fill_method=None).iloc[-1] * 100) if len(nifty500) > 1 else 0.0,
        "n500_5d": float(nifty500.pct_change(5, fill_method=None).iloc[-1] * 100) if len(nifty500) > 5 else 0.0,
        "ms400_1d": float(midsmall400.pct_change(1, fill_method=None).iloc[-1] * 100) if len(midsmall400) > 1 else 0.0,
        "ms400_5d": float(midsmall400.pct_change(5, fill_method=None).iloc[-1] * 100) if len(midsmall400) > 5 else 0.0,
    }

    # Industry Snapshot Helper (Today [-1] and 5 Sessions Ago [-6])
    def score_industries_at(pos: int) -> pd.DataFrame:
        mask_row = liq_mask.iloc[pos]
        active = mask_row[mask_row].index
        frame = pd.DataFrame({
            "Industry": sym_to_ind.loc[active],
            "Above50": (close.iloc[pos][active] > ema_50.iloc[pos][active]).astype(float),
            "Near26W": (close.iloc[pos][active] >= high_26w.iloc[pos][active] * 0.80).astype(float),
            "RS": rs_rating.iloc[pos][active],
        })
        grp = frame.groupby("Industry").agg(
            Stocks=("RS", "count"),
            Pct_Above_50EMA=("Above50", lambda s: s.mean() * 100),
            Pct_Within_20_26W=("Near26W", lambda s: s.mean() * 100),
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

    n500_20d = float(nifty500.pct_change(20, fill_method=None).iloc[-1] * 100) if len(nifty500) > 20 else 0.0
    ms400_20d = float(midsmall400.pct_change(20, fill_method=None).iloc[-1] * 100) if len(midsmall400) > 20 else 0.0

    themes["1D %"] = ind_1d.reindex(themes.index)
    themes["5D %"] = ind_5d.reindex(themes.index)
    themes["RS vs N500 (20D)"] = ind_20d.reindex(themes.index) - n500_20d
    themes["RS vs MS400 (20D)"] = ind_20d.reindex(themes.index) - ms400_20d

    def get_verdict(r):
        if r["Pct_Above_50EMA"] >= 60 and r["Median_RS"] >= 65 and r["RS vs N500 (20D)"] > 0 and r["RS vs MS400 (20D)"] > 0:
            return "Leading"
        if r["5D Rank Shift"] >= 4 or (r["Pct_Above_50EMA"] >= 45 and r["5D %"] > 1.5):
            return "Improving"
        if r["Pct_Above_50EMA"] < 35 and r["RS vs N500 (20D)"] < 0:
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
        "Close": close.iloc[-1][liq_syms_today].values,
        "1D %": (daily_ret.iloc[-1][liq_syms_today] * 100).values,
        "Turnover (Cr)": (daily_turnover.iloc[-1][liq_syms_today] / 1e7).values,
        "10D Avg Vol": avg_vol_10.iloc[-1][liq_syms_today].values,
        "ADR % (20D)": adr_20.iloc[-1][liq_syms_today].values,
        "Above 50 EMA": (close.iloc[-1][liq_syms_today] > ema_50.iloc[-1][liq_syms_today]).values,
        "% From 26W High": ((close.iloc[-1][liq_syms_today] / high_26w.iloc[-1][liq_syms_today] - 1) * 100).values,
        "RS Rating": rs_rating.iloc[-1][liq_syms_today].values,
    }).sort_values("RS Rating", ascending=False)

    return pulse, themes, ind_indices, nifty500, midsmall400, stock_df


# ==============================================================================
# 4. EMERGING INDUSTRY SCORING & AUTO-FLAGGING ENGINE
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
        rs_n500 = float(row["RS vs N500 (20D)"]) if pd.notna(row["RS vs N500 (20D)"]) else -99.0
        rs_ms400 = float(row["RS vs MS400 (20D)"]) if pd.notna(row["RS vs MS400 (20D)"]) else -99.0
        dual_rs = (rs_n500 > 0) and (rs_ms400 > 0)
        stocks_cnt = int(row["Stocks"])

        # 1. 50-DMA Breadth Inflection (35 pts)
        if min_breadth_sweet <= b_now <= 72.0:
            zone_pts = 15.0
        elif (35.0 <= b_now < min_breadth_sweet) or (72.0 < b_now <= 82.0):
            zone_pts = 8.0
        else:
            zone_pts = 0.0
        delta_pts = float(np.clip(b_delta / 20.0, 0.0, 1.0) * 12.0)
        cross_pts = 8.0 if crossed_50 else 0.0
        breadth_score = zone_pts + delta_pts + cross_pts

        # 2. 5D Rank Jump (25 pts)
        rank_score = float(np.clip(rank_shift / 10.0, 0.0, 1.0) * 20.0)
        if rank_shift >= min_rank_jump:
            rank_score += 5.0

        # 3. Dual-Benchmark RS (25 pts)
        if dual_rs:
            weakest_rs = min(rs_n500, rs_ms400)
            rs_score = 15.0 + float(np.clip(weakest_rs / 5.0, 0.0, 1.0) * 10.0)
        elif (rs_n500 > 0) or (rs_ms400 > 0):
            rs_score = 8.0
        else:
            rs_score = 0.0

        # 4. Equal-Weighted Index Structure & Steam Check (15 pts)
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
            and dual_rs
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
            and (rank_shift >= min_rank_jump or crossed_50 or dual_rs)
        ):
            flag = "EARLY INFLECTION"
        elif stocks_cnt >= min_stocks and b_now > max_breadth_sweet and dual_rs:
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
        if dual_rs:
            cues.append("Dual RS Pass")
        if row["EW Above 50EMA"] and row["EW Above 20EMA"]:
            cues.append("EW Above 20/50 EMA")
        triggers.append(" | ".join(cues) if cues else "Waiting for setup")

    df["Emerging Score"] = scores
    df["Emerging Flag"] = flags
    df["Active Signals"] = triggers
    return df.sort_values(["Emerging Score", "5D Rank Shift"], ascending=[False, False]).reset_index(drop=True)


# ==============================================================================
# 5. STREAMLIT DASHBOARD INTERFACE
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
    st.header("Universe CSV (Optional)")
    uploaded_csv = st.file_uploader(
        "Upload custom Symbol,Industry CSV (e.g., all 2,000+ NSE stocks)",
        type=["csv"],
    )
    st.divider()
    refresh_btn = st.button("Refresh EOD Data Now", type="primary", width="stretch")

if uploaded_csv is not None:
    ind_map = _clean_ind_df(pd.read_csv(uploaded_csv))
    source_label = f"Uploaded CSV ({len(ind_map)} stocks)"
else:
    ind_map, source_label = fetch_default_industry_map()

if ind_map is None:
    st.error(
        "Could not auto-download the NSE stock list from this cloud server. "
        "Download the official Nifty Total Market CSV in your browser from "
        "niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv and upload it in the left sidebar."
    )
    st.stop()

data = fetch_ohlcv_data(ind_map["Symbol"].tolist(), force_refresh=refresh_btn)

if data["close"].empty:
    st.error("Price download returned empty data. Click 'Refresh EOD Data Now' in the sidebar to retry.")
    st.stop()

pulse, themes, ind_indices, nifty500, midsmall400, stock_df = compute_analytics(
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
    st.warning("No stocks passed your current liquidity filters. Try lowering the volume or turnover threshold in the sidebar.")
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
    f"Market Data as of **{pulse['as_of']}** | Refreshed: {data['updated_at']} | Universe: **{source_label}**"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Market Pulse",
    "2. Strong Themes",
    "3. Emerging Shortlist",
    "4. Industry Index Charts",
    "5. Stock Screener & TV Export",
])

# --- TAB 1: MARKET PULSE ---
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Liquid Universe", f"{pulse['liquid_count']} stocks")
    c2.metric("Advances / Declines", f"{pulse['adv']} / {pulse['dec']}", f"A/D {pulse['adv']/max(1, pulse['dec']):.2f}")
    c3.metric("% Above 50 EMA", f"{pulse['pct_above_50']:.1f}%")
    c4.metric("% Above 200 DMA", f"{pulse['pct_above_200']:.1f}%")
    c5.metric("Monthly Thrust (±25%)", f"{pulse['monthly_thrust']:+d}")

    st.divider()
    b1, b2, b3 = st.columns(3)
    b1.metric("Nifty 500 (1D / 5D)", f"{pulse['n500_1d']:+.2f}%", f"5D: {pulse['n500_5d']:+.2f}%")
    b2.metric("MidSmall 400 Proxy (1D / 5D)", f"{pulse['ms400_1d']:+.2f}%", f"5D: {pulse['ms400_5d']:+.2f}%")
    b3.metric("26W Extremes (within 5%)", f"{pulse['near_26w_hi']} Highs", f"vs {pulse['near_26w_lo']} Lows")

# --- TAB 2: STRONG THEMES ---
with tab2:
    st.subheader("Strong Themes Ranked by Liquid Strength & Dual-Benchmark RS")
    display_cols = [
        "Rank", "5D Rank Shift", "Industry", "Verdict", "Steam Check",
        "Stocks", "1D %", "5D %", "Pct_Above_50EMA", "Pct_Within_20_26W",
        "Median_RS", "RS vs N500 (20D)", "RS vs MS400 (20D)",
    ]
    st.dataframe(
        themes[display_cols].rename(columns={
            "Pct_Above_50EMA": "% Above 50 EMA",
            "Pct_Within_20_26W": "% Near 26W High",
            "Median_RS": "Median RS",
        }),
        width="stretch",
        hide_index=True,
        column_config={
            "1D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "5D %": st.column_config.NumberColumn(format="%+.2f%%"),
            "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "% Near 26W High": st.column_config.NumberColumn(format="%.1f%%"),
            "Median RS": st.column_config.NumberColumn(format="%.1f"),
            "RS vs N500 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs MS400 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )

# --- TAB 3: EMERGING SHORTLIST ---
with tab3:
    st.subheader("Auto-Flagged Emerging Industries (50-DMA Inflection + Rank Jump + Dual RS)")
    show_all = st.checkbox("Show all industries (including unflagged)", value=False)
    view_em = emerging_df if show_all else emerging_df[
        emerging_df["Emerging Flag"].isin(["PRIME EMERGING", "EARLY INFLECTION"])
    ]

    em_cols = [
        "Emerging Flag", "Emerging Score", "Industry", "Stocks", "Rank",
        "5D Rank Shift", "Pct_Above_50EMA", "5D Breadth Delta",
        "RS vs N500 (20D)", "RS vs MS400 (20D)", "EW % From 20EMA", "Active Signals",
    ]
    st.dataframe(
        view_em[em_cols].rename(columns={"Pct_Above_50EMA": "% Above 50 EMA"}),
        width="stretch",
        hide_index=True,
        column_config={
            "Emerging Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "% Above 50 EMA": st.column_config.NumberColumn(format="%.1f%%"),
            "5D Breadth Delta": st.column_config.NumberColumn(format="%+.1f pp"),
            "RS vs N500 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
            "RS vs MS400 (20D)": st.column_config.NumberColumn(format="%+.2f%%"),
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

# --- TAB 4: EQUAL-WEIGHTED INDUSTRY INDEX CHARTS ---
with tab4:
    selected_ind = st.selectbox("Select Industry Index", themes["Industry"].tolist())
    series = ind_indices[selected_ind].dropna()
    ema20 = series.ewm(span=20, adjust=False).mean()
    ema50 = series.ewm(span=50, adjust=False).mean()

    n500_al = nifty500.reindex(series.index).ffill()
    ms400_al = midsmall400.reindex(series.index).ffill()
    rs_n500 = (series / n500_al) / (series.iloc[0] / n500_al.iloc[0]) * 100
    rs_ms400 = (series / ms400_al) / (series.iloc[0] / ms400_al.iloc[0]) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name=f"{selected_ind} (EW Index)", line=dict(width=2.3)))
    fig.add_trace(go.Scatter(x=ema20.index, y=ema20, name="20 EMA", line=dict(width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=ema50.index, y=ema50, name="50 EMA", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=rs_n500.index, y=rs_n500, name="RS vs Nifty 500", yaxis="y2", line=dict(width=1.3, dash="dash")))
    fig.add_trace(go.Scatter(x=rs_ms400.index, y=rs_ms400, name="RS vs MidSmall 400", yaxis="y2", line=dict(width=1.3, dash="dashdot")))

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

# --- TAB 5: STOCK SCREENER & WATCHLIST EXPORT ---
with tab5:
    f1, f2, f3 = st.columns(3)
    only_above_50 = f1.checkbox("Close Above 50 EMA", value=True)
    within_20_26w = f2.checkbox("Within 20% of 26W High", value=True)
    min_rs_filter = f3.slider("Minimum RS Rating", 0, 95, 70)

    filtered = stock_df.copy()
    if only_above_50:
        filtered = filtered[filtered["Above 50 EMA"]]
    if within_20_26w:
        filtered = filtered[filtered["% From 26W High"] >= -20.0]
    filtered = filtered[filtered["RS Rating"] >= min_rs_filter]

    st.dataframe(filtered, width="stretch", hide_index=True)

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
