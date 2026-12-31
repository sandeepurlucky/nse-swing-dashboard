import gzip
import io
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

DATA_DIR = "data"
OUTPUT_PKL = os.path.join(DATA_DIR, "nse_market_data.pkl.gz")
INDUSTRY_CSV = os.path.join(DATA_DIR, "industry_master.csv")

EQUITY_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://www.nseindia.com/content/equities/EQUITY_L.csv",
]
NIFTY_TOTAL_MKT_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}

# Loose storage floor so you can adjust sidebar filters freely without re-downloading
STORE_MIN_VOL_10D = 40_000
STORE_MIN_TURNOVER_CR = 5.0
MAX_YF_INDUSTRY_LOOKUPS = 800
YF_INDUSTRY_TIME_BUDGET_SEC = 180


def _strip_tz(obj):
    obj.index = pd.to_datetime(obj.index).tz_localize(None)
    return obj.sort_index()


def fetch_nse_symbols() -> tuple[list[str], dict[str, str], str]:
    """Fetches all NSE EQ symbols plus Nifty Total Market fallback industry tags."""
    nse_fallback_ind = {}
    nifty750_syms = []

    try:
        r = requests.get(
            NIFTY_TOTAL_MKT_URL,
            headers={**HEADERS, "Referer": "https://www.niftyindices.com/"},
            timeout=25,
        )
        r.raise_for_status()
        df750 = pd.read_csv(io.BytesIO(r.content))
        df750.columns = [c.strip() for c in df750.columns]
        if "Symbol" in df750.columns and "Industry" in df750.columns:
            for sym, ind in zip(df750["Symbol"], df750["Industry"]):
                s = str(sym).strip().upper()
                i = str(ind).strip()
                if s and i and i.lower() != "nan":
                    nse_fallback_ind[s] = i
                    nifty750_syms.append(s)
        print(f"Loaded {len(nse_fallback_ind)} Nifty Total Market fallback industry tags.")
    except Exception as e:
        print(f"Warning: Could not fetch Nifty Total Market CSV: {e}")

    all_syms = []
    source_label = "Nifty Total Market (Fallback)"

    if os.path.exists("EQUITY_L.csv"):
        try:
            df_eq = pd.read_csv("EQUITY_L.csv")
            df_eq.columns = [c.strip().upper() for c in df_eq.columns]
            if "SERIES" in df_eq.columns:
                df_eq = df_eq[df_eq["SERIES"].astype(str).str.strip().str.upper() == "EQ"]
            all_syms = df_eq["SYMBOL"].astype(str).str.strip().str.upper().dropna().unique().tolist()
            source_label = f"All NSE Mainboard EQ ({len(all_syms)} scanned)"
        except Exception as e:
            print(f"Warning: Local EQUITY_L.csv read failed: {e}")

    if not all_syms:
        for url in EQUITY_URLS:
            try:
                r = requests.get(url, headers=HEADERS, timeout=30)
                r.raise_for_status()
                df_eq = pd.read_csv(io.BytesIO(r.content))
                df_eq.columns = [c.strip().upper() for c in df_eq.columns]
                if "SERIES" in df_eq.columns:
                    df_eq = df_eq[df_eq["SERIES"].astype(str).str.strip().str.upper() == "EQ"]
                sym_col = "SYMBOL" if "SYMBOL" in df_eq.columns else df_eq.columns[0]
                all_syms = (
                    df_eq[sym_col].astype(str).str.strip().str.upper().dropna().unique().tolist()
                )
                if len(all_syms) > 800:
                    source_label = f"All NSE Mainboard EQ ({len(all_syms)} scanned)"
                    print(f"Fetched {len(all_syms)} NSE EQ symbols from {url}")
                    break
            except Exception as e:
                print(f"Failed {url}: {e}")

    combined = sorted(set(all_syms) | set(nifty750_syms))
    if not all_syms:
        source_label = f"Nifty Total Market ({len(combined)} scanned)"

    return combined, nse_fallback_ind, source_label


def download_all_ohlcv(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Downloads 18 months of daily OHLCV so 60-session 52W High/Low history is complete."""
    yf_tickers = [f"{s}.NS" for s in symbols]
    chunk_size = 100
    close_parts, high_parts, low_parts, vol_parts = [], [], [], []
    total_chunks = (len(yf_tickers) + chunk_size - 1) // chunk_size

    for idx, start in enumerate(range(0, len(yf_tickers), chunk_size), start=1):
        batch = yf_tickers[start : start + chunk_size]
        print(f"Downloading batch {idx}/{total_chunks} ({len(batch)} tickers)...")
        try:
            raw = yf.download(
                batch,
                period="18mo",
                interval="1d",
                auto_adjust=True,
                group_by="column",
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue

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

            cleaned = []
            for frame in (c, h, l, v):
                if isinstance(frame, pd.Series):
                    frame = frame.to_frame()
                frame.columns = [str(col).replace(".NS", "") for col in frame.columns]
                frame = frame.dropna(axis=1, how="all")
                cleaned.append(frame)

            close_parts.append(cleaned[0])
            high_parts.append(cleaned[1])
            low_parts.append(cleaned[2])
            vol_parts.append(cleaned[3])
        except Exception as e:
            print(f"Batch {idx} error: {e}")

        time.sleep(0.35)

    def _merge(parts):
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, axis=1)
        df = df.loc[:, ~df.columns.duplicated()]
        return _strip_tz(df)

    return _merge(close_parts), _merge(high_parts), _merge(low_parts), _merge(vol_parts)


def download_benchmarks() -> dict:
    """Fetches Nifty 50 (^NSEI), Nifty Midcap 150 ETF, and Nifty Smallcap 250 ETF."""
    tickers = ["^NSEI", "MID150BEES.NS", "HDFCSML250.NS", "SMALLCAP.NS"]
    raw = yf.download(
        tickers,
        period="18mo",
        interval="1d",
        auto_adjust=True,
        group_by="column",
        progress=False,
    )
    bc = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    bc = _strip_tz(bc)

    def _pick(col_name):
        if col_name in bc.columns:
            s = bc[col_name].dropna()
            if len(s) > 20:
                return s
        return None

    nifty50 = _pick("^NSEI")
    mid150 = _pick("MID150BEES.NS")
    sml250 = _pick("HDFCSML250.NS")
    sml_src = "HDFC Smallcap 250 ETF (HDFCSML250)"
    if sml250 is None:
        sml250 = _pick("SMALLCAP.NS")
        sml_src = "Nippon Smallcap 250 ETF (SMALLCAP)"

    return {
        "nifty50": nifty50.rename("NIFTY50") if nifty50 is not None else pd.Series(dtype=float),
        "midcap150": mid150.rename("MIDCAP150") if mid150 is not None else pd.Series(dtype=float),
        "smallcap250": sml250.rename("SMALLCAP250") if sml250 is not None else pd.Series(dtype=float),
        "mid150_source": "Nippon Midcap 150 ETF (MID150BEES)" if mid150 is not None else "Unavailable",
        "sml250_source": sml_src if sml250 is not None else "Unavailable",
    }


def _fetch_single_yf_industry(sym: str) -> tuple[str, str | None]:
    try:
        info = yf.Ticker(f"{sym}.NS").info
        ind = info.get("industry") or info.get("sector")
        if ind and isinstance(ind, str) and ind.strip():
            return sym, ind.strip()
    except Exception:
        pass
    return sym, None


def update_industry_master(active_syms: list[str], nse_fallback: dict[str, str]) -> pd.DataFrame:
    """Maintains a persistent granular Industry map in data/industry_master.csv."""
    existing = {}
    if os.path.exists(INDUSTRY_CSV):
        try:
            old_df = pd.read_csv(INDUSTRY_CSV)
            for sym, ind, src in zip(
                old_df["Symbol"],
                old_df["Industry"],
                old_df.get("Source", ["Saved"] * len(old_df)),
            ):
                s = str(sym).strip().upper()
                i = str(ind).strip()
                if s and i and i != "Other / Unclassified":
                    existing[s] = (i, str(src))
        except Exception as e:
            print(f"Warning reading existing {INDUSTRY_CSV}: {e}")

    to_query = [
        s for s in active_syms
        if (s not in existing) or (existing[s][1] != "Yahoo")
    ][:MAX_YF_INDUSTRY_LOOKUPS]

    if to_query:
        print(f"Fetching granular industry tags for {len(to_query)} active stocks...")
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(_fetch_single_yf_industry, s): s for s in to_query}
            for fut in as_completed(futures):
                sym, ind = fut.result()
                if ind:
                    existing[sym] = (ind, "Yahoo")
                done += 1
                if (time.time() - t0) > YF_INDUSTRY_TIME_BUDGET_SEC:
                    print(f"Reached time budget after {done}/{len(to_query)} industry lookups.")
                    break
        print(f"Completed {done} industry lookups in {time.time() - t0:.1f}s.")

    rows = []
    all_out_syms = sorted(set(active_syms) | set(existing.keys()))
    for sym in all_out_syms:
        if sym in existing:
            ind, src = existing[sym]
        elif sym in nse_fallback:
            ind, src = nse_fallback[sym], "NSE"
        else:
            ind, src = "Other / Unclassified", "Fallback"
        rows.append({"Symbol": sym, "Industry": ind, "Source": src})

    ind_df = pd.DataFrame(rows).sort_values("Symbol").reset_index(drop=True)
    ind_df.to_csv(INDUSTRY_CSV, index=False)
    return ind_df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    symbols, nse_fallback, source_label = fetch_nse_symbols()
    print(f"Universe: {source_label} ({len(symbols)} total symbols)")

    close, high, low, vol = download_all_ohlcv(symbols)
    if close.empty:
        raise RuntimeError("No NSE price data downloaded. Aborting update.")

    common_cols = [c for c in close.columns if c in high.columns and c in low.columns and c in vol.columns]
    close, high, low, vol = close[common_cols], high[common_cols], low[common_cols], vol[common_cols]

    avg_vol_10 = vol.rolling(10).mean()
    turnover_10 = (close * vol).rolling(10).mean()
    recent_active = (
        (avg_vol_10.tail(60).max() >= STORE_MIN_VOL_10D)
        & (turnover_10.tail(60).max() >= STORE_MIN_TURNOVER_CR * 1e7)
    )
    keep_syms = sorted(
        set(recent_active[recent_active].index.tolist())
        | (set(nse_fallback.keys()) & set(common_cols))
    )
    print(f"Retaining {len(keep_syms)} active/liquid stocks out of {len(common_cols)} downloaded.")

    close = close[keep_syms].astype("float32")
    high = high[keep_syms].astype("float32")
    low = low[keep_syms].astype("float32")
    vol = vol[keep_syms].astype("float32")

    recent_to = (close.tail(10) * vol.tail(10)).mean().sort_values(ascending=False)
    update_industry_master(recent_to.index.tolist(), nse_fallback)

    benches = download_benchmarks()
    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))

    payload = {
        "updated_at": ist_now.strftime("%d %b %Y, %I:%M %p IST"),
        "source_label": source_label,
        "total_nse_scanned": len(symbols),
        "stored_active_count": len(keep_syms),
        "close": close,
        "high": high,
        "low": low,
        "volume": vol,
        "nifty50": benches["nifty50"].astype("float32"),
        "midcap150": benches["midcap150"].astype("float32"),
        "smallcap250": benches["smallcap250"].astype("float32"),
        "mid150_source": benches["mid150_source"],
        "sml250_source": benches["sml250_source"],
    }

    with gzip.open(OUTPUT_PKL, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(OUTPUT_PKL) / (1024 * 1024)
    print(f"Saved {OUTPUT_PKL} ({size_mb:.2f} MB) successfully at {payload['updated_at']}.")


if __name__ == "__main__":
    main()
