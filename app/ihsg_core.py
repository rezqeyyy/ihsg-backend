"""
ihsg_core.py - shared functions for the notebook AND the Streamlit dashboard.

Implements the proposal's Chapter III:
  data loading (Table 3.1), cleaning, calendar alignment (3.4.2),
  feature matrix (Table 3.3), target (3.6), configurations A/B/C (3.3.2),
  metrics (3.9), Diebold-Mariano, prediction service (3.10),
  pre-market sentiment score and historical analog search.

Additions after supervision (Nov 2026):
  extra variables (U.S. market, currency & commodities, more Asian opens) and a longer
  history, switchable feature sets (set_features) for the ablation study, plain-language
  accuracy, strong-signal accuracy and a theoretical back-test of the signal.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration (Tables 3.1, 3.3, 3.4)
# ---------------------------------------------------------------------------
INSTRUMENTS = {
    "ihsg":     {"ticker": "^JKSE",     "role": "target", "label": "IHSG",
                 "files": ["IHSG.csv", "JKSE.csv"]},
    "nikkei":   {"ticker": "^N225",     "role": "asia", "label": "Nikkei 225",
                 "files": ["Nikkei225.csv", "Nikkei.csv", "N225.csv"]},
    "kospi":    {"ticker": "^KS11",     "role": "asia", "label": "KOSPI",
                 "files": ["Kospi.csv", "KS11.csv"]},
    "hangseng": {"ticker": "^HSI",      "role": "asia", "label": "Hang Seng",
                 "files": ["HangSeng.csv", "Hang_Seng.csv", "HSI.csv"]},
    "shanghai": {"ticker": "000001.SS", "role": "asia", "label": "Shanghai Composite",
                 "files": ["Shanghai.csv", "SSEC.csv"]},
    "eido":     {"ticker": "EIDO",      "role": "etf", "label": "iShares MSCI Indonesia (EIDO)",
                 "files": ["EIDO.csv"]},
    "idx":      {"ticker": "IDX",       "role": "etf", "label": "VanEck Indonesia (IDX ETF)",
                 "files": ["IDX_VanEck.csv", "IDX.csv"]},
    # ---- additional variables (supervisor feedback: "more data, more variables") ------------------
    # All are OPTIONAL: if a CSV is missing the notebook downloads it with yfinance (ensure_extra_data);
    # if it still is not available, the feature group that needs it is simply skipped.
    # (a) U.S. market, previous U.S. session (dated D < T, closes 03:00/04:00 WIB on D+1)
    "sp500":    {"ticker": "^GSPC",     "role": "us", "label": "S&P 500", "group": "us",
                 "files": ["SP500.csv", "GSPC.csv"], "optional": True},
    "nasdaq":   {"ticker": "^IXIC",     "role": "us", "label": "Nasdaq Composite", "group": "us",
                 "files": ["Nasdaq.csv", "IXIC.csv"], "optional": True},
    "vix":      {"ticker": "^VIX",      "role": "us", "label": "VIX (U.S. fear index)", "group": "us",
                 "files": ["VIX.csv"], "optional": True, "max_move": 1.5},   # VIX can double in a day
    "us10y":    {"ticker": "^TNX",      "role": "us", "label": "U.S. 10-year yield", "group": "us",
                 "files": ["US10Y.csv", "TNX.csv"], "optional": True, "transform": "diff", "max_move": 0.5},
    # (b) currency and commodities (daily bar dated D < T; Yahoo FX/futures bars close before 06:00 WIB)
    "usdidr":   {"ticker": "IDR=X",     "role": "us", "label": "USD/IDR exchange rate", "group": "fxcom",
                 "files": ["USDIDR.csv", "IDR=X.csv"], "optional": True},
    "dxy":      {"ticker": "DX-Y.NYB",  "role": "us", "label": "U.S. dollar index (DXY)", "group": "fxcom",
                 "files": ["DXY.csv"], "optional": True},
    "oil":      {"ticker": "CL=F",      "role": "us", "label": "WTI crude oil", "group": "fxcom",
                 "files": ["Oil_WTI.csv", "CL=F.csv"], "optional": True, "max_move": 0.6},
    "gold":     {"ticker": "GC=F",      "role": "us", "label": "Gold", "group": "fxcom",
                 "files": ["Gold.csv", "GC=F.csv"], "optional": True},
    "copper":   {"ticker": "HG=F",      "role": "us", "label": "Copper", "group": "fxcom",
                 "files": ["Copper.csv", "HG=F.csv"], "optional": True},
    # (c) more Asian markets whose OPEN of day T is known before 08:35 WIB
    #     ASX 200 opens 06:00/07:00 WIB, TAIEX 08:00 WIB, STI 08:00 WIB, KLCI 08:00 WIB
    "asx":      {"ticker": "^AXJO",     "role": "asia2", "label": "ASX 200 (Australia)", "group": "asia2",
                 "files": ["ASX200.csv", "AXJO.csv"], "optional": True},
    "taiex":    {"ticker": "^TWII",     "role": "asia2", "label": "TAIEX (Taiwan)", "group": "asia2",
                 "files": ["TAIEX.csv", "TWII.csv"], "optional": True},
    "sti":      {"ticker": "^STI",      "role": "asia2", "label": "Straits Times (Singapore)", "group": "asia2",
                 "files": ["STI.csv"], "optional": True},
    "klci":     {"ticker": "^KLSE",     "role": "asia2", "label": "FTSE Bursa Malaysia KLCI", "group": "asia2",
                 "files": ["KLCI.csv", "KLSE.csv"], "optional": True},
}
ASIA_KEYS = [k for k, v in INSTRUMENTS.items() if v["role"] == "asia"]
ETF_KEYS = [k for k, v in INSTRUMENTS.items() if v["role"] == "etf"]
ASIA2_KEYS = [k for k, v in INSTRUMENTS.items() if v["role"] == "asia2"]
US_KEYS = [k for k, v in INSTRUMENTS.items() if v["role"] == "us"]
OPEN_GAP_KEYS = ASIA_KEYS + ASIA2_KEYS            # feature = opening gap of day T (only the open is used)
PREV_SESSION_KEYS = ETF_KEYS + US_KEYS            # feature = change of the last session dated D < T
OPTIONAL_KEYS = [k for k, v in INSTRUMENTS.items() if v.get("optional")]

START_DATE, END_DATE = "2012-01-02", "2025-12-31"
PROPOSAL_TRAIN_START = "2012-01-01"
SPLITS = {"train": (PROPOSAL_TRAIN_START, "2021-12-31"),
          "val":   ("2022-01-01", "2023-12-31"),
          "test":  ("2024-01-01", "2025-12-31")}

ASIA_FEATURES = ["nikkei_gap", "kospi_gap", "hangseng_gap", "shanghai_gap"]
ETF_FEATURES = ["eido_ret", "idx_ret"]
IHSG_FEATURES = ["ihsg_lag1", "ihsg_lag2", "ihsg_lag3", "ihsg_rolling_mean_5", "ihsg_rolling_vol_10"]
US_FEATURES = [f"{k}_ret" for k in US_KEYS if INSTRUMENTS[k]["group"] == "us"]
FXCOM_FEATURES = [f"{k}_ret" for k in US_KEYS if INSTRUMENTS[k]["group"] == "fxcom"]
ASIA2_FEATURES = [f"{k}_gap" for k in ASIA2_KEYS]
BASE_FEATURES = ASIA_FEATURES + ETF_FEATURES + IHSG_FEATURES          # proposal, Table 3.3
BASE_PREMARKET = ASIA_FEATURES + ETF_FEATURES
EXTRA_GROUPS = {"us": US_FEATURES, "fxcom": FXCOM_FEATURES, "asia2": ASIA2_FEATURES}
FEATURE_SETS = {                                   # candidate sets for the ablation study (Section 2c)
    "base": [],
    "base+us": ["us"],
    "base+fxcom": ["fxcom"],
    "base+asia2": ["asia2"],
    "base+us+fxcom": ["us", "fxcom"],
    "all": ["us", "fxcom", "asia2"],
}
GROUP_NAMES = {"Asian indices": ASIA_FEATURES,
               "U.S.-listed Indonesia ETFs": ETF_FEATURES,
               "U.S. market": US_FEATURES,
               "Currency & commodities": FXCOM_FEATURES,
               "Other Asian markets": ASIA2_FEATURES,
               "IHSG own history": IHSG_FEATURES}

# ACTIVE feature list. Every function below reads these module globals at call time, so
# set_features() switches the whole pipeline (training, leakage tests, prediction, dashboard).
FEATURES = list(BASE_FEATURES)
PREMARKET_FEATURES = list(BASE_PREMARKET)
FEATURE_GROUPS = {"Asian indices": ASIA_FEATURES,
                  "U.S.-listed Indonesia ETFs": ETF_FEATURES,
                  "IHSG own history": IHSG_FEATURES}
FEATURE_LABELS = {
    "nikkei_gap": "Nikkei 225 opening gap", "kospi_gap": "KOSPI opening gap",
    "hangseng_gap": "Hang Seng opening gap", "shanghai_gap": "Shanghai opening gap",
    "eido_ret": "EIDO overnight return", "idx_ret": "IDX ETF overnight return",
    "ihsg_lag1": "IHSG return (T-1)", "ihsg_lag2": "IHSG return (T-2)",
    "ihsg_lag3": "IHSG return (T-3)", "ihsg_rolling_mean_5": "IHSG 5-day mean return",
    "ihsg_rolling_vol_10": "IHSG 10-day volatility",
    **{f"{k}_ret": INSTRUMENTS[k]["label"] + (" change (pp)" if INSTRUMENTS[k].get("transform") == "diff"
                                              else " overnight return") for k in US_KEYS},
    **{f"{k}_gap": INSTRUMENTS[k]["label"] + " opening gap" for k in ASIA2_KEYS}}
TARGET = "y"


def feature_key(f: str) -> str:
    """'sp500_ret' -> 'sp500' (the instrument a feature comes from; IHSG features -> 'ihsg')."""
    return "ihsg" if f.startswith("ihsg_") else f.rsplit("_", 1)[0]


def feature_set_columns(name: str) -> list:
    """Column list of a candidate feature set (see FEATURE_SETS)."""
    extra = [f for g in FEATURE_SETS[name] for f in EXTRA_GROUPS[g]]
    return ASIA_FEATURES + ETF_FEATURES + extra + IHSG_FEATURES


def available_feature_sets(frames) -> dict:
    """Candidate sets whose instruments are all present in `frames`."""
    return {n: feature_set_columns(n) for n in FEATURE_SETS
            if all(feature_key(f) in frames for f in feature_set_columns(n))}


def set_features(features) -> list:
    """Switch the active feature list for the whole module (training, tests, prediction)."""
    global FEATURES, PREMARKET_FEATURES, FEATURE_GROUPS
    FEATURES = list(features)
    PREMARKET_FEATURES = [f for f in FEATURES if f not in IHSG_FEATURES]
    FEATURE_GROUPS = {g: [f for f in fs if f in FEATURES] for g, fs in GROUP_NAMES.items()}
    FEATURE_GROUPS = {g: fs for g, fs in FEATURE_GROUPS.items() if fs}
    return FEATURES


def set_train_start(start: str) -> dict:
    """Longer history (supervisor: 'more data'): move the start of the training split.
    Validation and test periods never change. Call relabel_splits(ds) afterwards."""
    SPLITS["train"] = (str(pd.Timestamp(start).date()), SPLITS["train"][1])
    return SPLITS


def relabel_splits(ds: pd.DataFrame) -> pd.DataFrame:
    ds = ds.copy()
    ds["split"] = assign_split(ds.index)
    return ds

# A reported IHSG open is treated as NOT a real opening price ("flagged") when it is within 0.01 % of the
# previous close. Exact equality (1e-9) misses the Yahoo stale opens that differ by a few hundredths of a
# point (2022: 26 % exact vs 57 % within 0.01 %; 2023: 57 % vs 92 %). In normal years and in the Asian
# indices only 1-5 % of days fall within 0.01 %, so the threshold removes stale data, not real small gaps.
FLAG_TOL = 1e-4                   # |Open_T - Close_T-1| <= 0.01 % of Close_T-1
CLEAN_YEAR_MAX_FLAG_SHARE = 0.10  # configuration C: a year is "clean" below 10 % (natural rate is 1-5 %)
ETF_STALE_TO_ZERO = True          # same U.S. session matched twice -> 0 on 2nd day
TIMEZONE = "Asia/Jakarta"
DISCLAIMER = ("Estimates are produced by a statistical model for research purposes. "
              "They are information, not investment advice.")

OHLCV = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

# ---------------------------------------------------------------------------
# Layer 1 - data loading
# ---------------------------------------------------------------------------
_ALIASES = {"date": "Date", "tanggal": "Date", "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "price": "Close", "terakhir": "Close", "adj close": "Adj Close",
            "adj_close": "Adj Close", "volume": "Volume", "vol.": "Volume"}


def _to_number(s: pd.Series, decimal_comma: bool) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    s = s.astype(str).str.strip()
    mult = pd.Series(1.0, index=s.index)
    for suf, m in (("K", 1e3), ("M", 1e6), ("B", 1e9)):
        mask = s.str.upper().str.endswith(suf)
        mult[mask] = m
        s = s.where(~mask, s.str[:-1])
    s = s.str.replace("%", "", regex=False)
    s = (s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
         if decimal_comma else s.str.replace(",", "", regex=False))
    return pd.to_numeric(s.replace({"": np.nan, "-": np.nan, "null": np.nan}), errors="coerce") * mult


def _parse_dates(raw: pd.Series) -> pd.Series:
    raw = raw.astype(str).str.strip().str.replace(r"[ T]\d{2}:\d{2}(:\d{2})?.*$", "", regex=True)
    best = None
    for dayfirst in (False, True):
        d = pd.to_datetime(raw, dayfirst=dayfirst, errors="coerce", format="mixed")
        dd = d.dropna()
        diffs = dd.diff().dt.days.dropna()
        unordered = min(int((diffs < 0).sum()), int((diffs > 0).sum())) if len(diffs) else 0
        score = (int(d.isna().sum()) + unordered, float(diffs.abs().median()) if len(diffs) else 0.0)
        if best is None or score < best[0]:
            best = (score, d)
    return best[1]


def read_price_csv(path) -> pd.DataFrame:
    """Read an OHLCV CSV (yfinance new/old format, Excel ';' format, Investing.com)."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:4] == b"\x00\x05\x16\x07":
        raise ValueError(f"{path.name} is a macOS '._' metadata file, not the data file.")
    text = raw.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    try:
        delim = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",;\t").delimiter
    except csv.Error:
        delim = ","
    skip = []
    if len(lines) > 2 and lines[1].split(delim)[0].strip().lower() == "ticker":
        skip = [1, 2] if lines[2].split(delim)[0].strip().lower() == "date" else [1]
    df = pd.read_csv(io.StringIO(text), sep=delim, skiprows=skip, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    ren = {c: _ALIASES[c.lower()] for c in df.columns if c.lower() in _ALIASES}
    if skip:
        ren[df.columns[0]] = "Date"
    df = df.rename(columns=ren)
    df = df.loc[:, ~df.columns.duplicated()]
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})
    sample = " ".join(df["Close"].dropna().astype(str).head(50))
    dec_comma = delim == ";" and bool(re.search(r"\d,\d", sample))
    out = pd.DataFrame({"Date": _parse_dates(df["Date"])})
    for c in OHLCV:
        out[c] = _to_number(df[c], dec_comma).values if c in df.columns else np.nan
    out["Adj Close"] = out["Adj Close"].fillna(out["Close"])
    # Raw rows are kept as they are (missing values, duplicates, weekends) so the
    # cleaning step can count and report every correction (clean_frame).
    out = out.dropna(subset=["Date"]).sort_values("Date", kind="stable").set_index("Date")
    out.index = pd.DatetimeIndex(out.index).normalize()
    return out[OHLCV]


def find_csv(key: str, data_dir) -> Path | None:
    wanted = {f.lower() for f in INSTRUMENTS[key]["files"]}
    for p in sorted(Path(data_dir).rglob("*.csv")):
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        name = re.sub(r"^[0-9a-f]{8}-", "", p.name, flags=re.I).lower()
        if name in wanted:
            return p
    return None


def load_from_csv(data_dir, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """The 7 proposal instruments are required; the additional variables are optional."""
    frames, missing, skipped = {}, [], []
    for k in INSTRUMENTS:
        p = find_csv(k, data_dir)
        if p is None:
            (skipped if INSTRUMENTS[k].get("optional") else missing).append(f"{k}: {INSTRUMENTS[k]['files']}")
        else:
            frames[k] = read_price_csv(p)
    if missing:
        raise FileNotFoundError("Missing CSV files:\n  " + "\n  ".join(missing))
    if verbose and skipped:
        print("Optional variables not available (their feature group is skipped):\n  " + "\n  ".join(skipped))
    return frames


def ensure_extra_data(data_dir, start: str = "2009-01-01", end: str | None = None, download: bool = True) -> pd.DataFrame:
    """Make sure every optional instrument has a CSV in data_dir/extra. Missing files are downloaded
    once with yfinance (Colab has internet) and saved, so later runs are reproducible from the CSV."""
    extra = Path(data_dir) / "extra"
    rows = []
    for k in OPTIONAL_KEYS:
        p = find_csv(k, data_dir)
        if p is not None:
            rows.append({"key": k, "ticker": INSTRUMENTS[k]["ticker"], "status": "csv found", "file": p.name})
            continue
        if not download:
            rows.append({"key": k, "ticker": INSTRUMENTS[k]["ticker"], "status": "missing", "file": ""})
            continue
        try:
            h = download_yfinance(k, start, end)
            extra.mkdir(parents=True, exist_ok=True)
            out = extra / INSTRUMENTS[k]["files"][0]
            h.to_csv(out, index_label="Date")
            rows.append({"key": k, "ticker": INSTRUMENTS[k]["ticker"], "status": f"downloaded ({len(h)} rows)",
                         "file": out.name})
        except Exception as e:  # noqa: BLE001 - optional data: report and continue
            rows.append({"key": k, "ticker": INSTRUMENTS[k]["ticker"], "status": f"failed: {type(e).__name__}",
                         "file": ""})
    return pd.DataFrame(rows)


def download_yfinance(key: str, start: str, end: str | None = None) -> pd.DataFrame:
    """auto_adjust=True = yfinance default, identical to the thesis dataset."""
    import yfinance as yf
    h = yf.Ticker(INSTRUMENTS[key]["ticker"]).history(start=start, end=end, interval="1d",
                                                      auto_adjust=True, actions=False)
    if h is None or h.empty:
        raise RuntimeError(f"yfinance returned no data for {INSTRUMENTS[key]['ticker']}")
    h = h.rename(columns=str.title)
    h["Adj Close"] = h["Close"]
    idx = h.index.tz_localize(None) if getattr(h.index, "tz", None) is not None else h.index
    h.index = pd.DatetimeIndex(idx).normalize()
    h = h[~h.index.duplicated(keep="last")].sort_index()
    return h[OHLCV].astype(float)


def extend_history(frames: dict, start: str, keys=None, min_gap_days: int = 60) -> tuple[dict, pd.DataFrame]:
    """'More data': prepend older yfinance history to instruments whose CSV starts after `start`.
    The downloaded part is rescaled so that its price on the first CSV date equals the CSV price,
    so the return across the join is continuous. CSV rows are never changed."""
    out, rows = dict(frames), []
    for k in keys or list(frames):
        df = frames[k]
        first = df.index.min()
        if first - pd.Timestamp(start) < pd.Timedelta(days=min_gap_days):
            rows.append({"key": k, "csv_start": first.date(), "status": "already covers start"})
            continue
        try:
            old = download_yfinance(k, start, (first + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
            common = old.index.intersection(df.index)
            if len(common) == 0:
                raise RuntimeError("no overlapping day to join on")
            j = common[0]
            ratio = float(np.ravel(df.loc[j, "Close"])[-1]) / float(old.at[j, "Close"])
            older = old[old.index < first].copy()
            for c in ["Open", "High", "Low", "Close", "Adj Close"]:
                older[c] = older[c] * ratio
            out[k] = pd.concat([older, df])
            rows.append({"key": k, "csv_start": first.date(), "status": f"+{len(older)} older rows",
                         "new_start": older.index.min().date() if len(older) else first.date()})
        except Exception as e:  # noqa: BLE001 - keep the CSV as it is
            rows.append({"key": k, "csv_start": first.date(), "status": f"failed: {type(e).__name__}"})
    return out, pd.DataFrame(rows)


def _us_session_closed(day: pd.Timestamp) -> bool:
    """True once the U.S. session dated `day` has closed (New York time, with margin)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = pd.Timestamp(datetime.now(ZoneInfo("America/New_York"))).tz_localize(None)
    # 17:15 covers both the equity close (16:00) and the end of the CME futures/FX day (17:00)
    return now >= pd.Timestamp(day).normalize() + pd.Timedelta(hours=17, minutes=15)


def refresh_with_yfinance(frames: dict, overlap_days: int = 20, min_lookback_days: int = 30) -> dict:
    """CSV history + the latest yfinance bars (used for the live estimate).

    * The download starts `overlap_days` BEFORE the last CSV date, so there is no hole between the CSV
      and the new data, and the join point lies weeks before the session being estimated (the CSV's
      adjusted ETF prices and today's yfinance adjustment can differ by a dividend at the join).
    * A U.S. bar whose session has not closed yet (yfinance returns the running day) is dropped:
      its 'close' is an intraday price, not a finished overnight return."""
    out = {}
    for k, old in frames.items():
        last = old.index.max() if len(old) else pd.Timestamp.today()
        start = min(last - pd.Timedelta(days=overlap_days),
                    pd.Timestamp.today() - pd.Timedelta(days=min_lookback_days)).strftime("%Y-%m-%d")
        new = download_yfinance(k, start)
        # U.S. ETFs/indices, FX and futures: drop the bar of a session that is still running
        if k in PREV_SESSION_KEYS and len(new) and not _us_session_closed(new.index.max()):
            new = new.iloc[:-1]
        out[k] = pd.concat([old[old.index < new.index.min()], new]) if len(new) else old
    return out


# ---------------------------------------------------------------------------
# Layer 2 - cleaning, alignment, features, target
# ---------------------------------------------------------------------------
CLEAN_MAX_ABS_MOVE = 0.20   # fixed rule, NOT estimated from the data (no leakage)
STALE_RUN_DAYS = 3          # report-only: close unchanged for >= 3 sessions


def raw_quality_report(frames) -> pd.DataFrame:
    """Missing values and structural problems in the RAW files (before cleaning)."""
    rows = {}
    for k, df in frames.items():
        rows[k] = {"rows": len(df),
                   "duplicate_dates": int(df.index.duplicated().sum()),
                   "weekend_rows": int((df.index.dayofweek >= 5).sum()),
                   **{f"missing_{c}": int(df[c].isna().sum()) for c in ["Open", "High", "Low", "Close", "Volume"]},
                   "nonpositive_price": int((df[["Open", "Close"]] <= 0).any(axis=1).sum()),
                   "first": df.index.min().date(), "last": df.index.max().date()}
    return pd.DataFrame(rows).T


def clean_frame(df, max_move=None):
    """Clean one instrument. Every rule only looks at the row itself or at the
    PREVIOUS row, never at future rows, and thresholds are fixed constants, so
    cleaning cannot leak information from the future.

    1. duplicate dates            -> keep the last record
    2. weekend rows               -> drop (no exchange session)
    3. missing Open or Close      -> drop the row. Prices are NOT forward-filled,
                                     back-filled or interpolated: a filled price
                                     would invent a session that never traded.
                                     Days without a session are handled later by
                                     the alignment rule (gap = 0, Section 3.4.2).
    4. non-positive Open / Close  -> drop
    5. Yahoo 'holiday' rows (O = H = L = C and volume 0) -> drop
    6. price-jump errors: |Close_t/Close_t-1 - 1| or |Open_t/Close_t-1 - 1|
       > 20 % -> drop that row (checked sequentially against the last kept close). Series that really
       move more than 20 % in a day (VIX, bond yield, oil) carry their own fixed 'max_move' limit.
    High / Low / Volume are not used as features, so their missing values are
    left as they are (reported only).
    """
    log = {"rows_in": len(df)}
    d = df[~df.index.duplicated(keep="last")]
    log["removed_duplicates"] = len(df) - len(d)
    wk = d.index.dayofweek >= 5
    miss = d[["Open", "Close"]].isna().any(axis=1)
    nonpos = (d[["Open", "Close"]] <= 0).any(axis=1) & ~miss
    flat = ((d["Open"] == d["High"]) & (d["High"] == d["Low"]) & (d["Low"] == d["Close"])
            & (d["Volume"].fillna(0) == 0)) & ~miss & ~nonpos
    log["removed_weekend"] = int(wk.sum())
    log["removed_missing_open_close"] = int((miss & ~wk).sum())
    log["removed_nonpositive"] = int((nonpos & ~wk).sum())
    log["removed_flat_zero_volume"] = int((flat & ~wk).sum())
    d = d[~(wk | miss | nonpos | flat)]

    # sequential jump filter (only past information is used)
    lim = max_move or CLEAN_MAX_ABS_MOVE
    keep, last_close, jumps = [], None, 0
    for o, c in zip(d["Open"].values, d["Close"].values):
        if last_close is not None and (abs(c / last_close - 1) > lim or abs(o / last_close - 1) > lim):
            keep.append(False); jumps += 1
        else:
            keep.append(True); last_close = c
    d = d[np.array(keep, dtype=bool)] if len(d) else d
    log["removed_price_jump"] = jumps
    log["rows_out"] = len(d)
    return d, log


def quality_flags(df) -> dict:
    """Report-only checks on cleaned data (nothing is changed)."""
    hi = df[["Open", "Close"]].max(axis=1)
    lo = df[["Open", "Close"]].min(axis=1)
    inconsistent = ((df["High"] < hi * (1 - 1e-6)) | (df["Low"] > lo * (1 + 1e-6))).sum()
    same = df["Close"].diff().eq(0)
    runs = same.groupby((~same).cumsum()).sum()
    return {"ohlc_inconsistent": int(inconsistent),
            f"stale_close_runs_>={STALE_RUN_DAYS}": int((runs >= STALE_RUN_DAYS - 1).sum()),
            "zero_volume_days": int((df["Volume"].fillna(0) == 0).sum()),
            "missing_high_low_volume": int(df[["High", "Low", "Volume"]].isna().any(axis=1).sum()),
            "max_abs_close_move_pct": round(float(df["Close"].pct_change().abs().max() * 100), 2)}


def clean_all(frames):
    out, logs = {}, {}
    for k, df in frames.items():
        out[k], logs[k] = clean_frame(df, INSTRUMENTS.get(k, {}).get("max_move"))
    return out, pd.DataFrame(logs).T


def opening_gap(df):
    pc = df["Close"].shift(1)
    return (df["Open"] - pc) / pc


def flag_open_eq_prev_close(df):
    pc = df["Close"].shift(1)
    return ((df["Open"] - pc).abs() <= FLAG_TOL * pc.abs()) & pc.notna()


def etf_return(df):
    return df["Adj Close"].fillna(df["Close"]).pct_change()


def series_change(df, transform="ret"):
    """Session-to-session change of an extra U.S./FX/commodity series.
    ret  = relative change of Close (indices, FX, futures)
    diff = absolute change in percentage points / 100 (bond yields, e.g. ^TNX 4.25 -> 4.30 = +0.0005)"""
    c = df["Close"]
    return c.diff() / 100.0 if transform == "diff" else c.pct_change()


def align_prev_session(r, cal):
    """Backward as-of join of a series dated D onto IHSG day T with D < T (same rule as the ETFs)."""
    r = r.dropna()
    m = pd.merge_asof(pd.DataFrame({"T": cal}),
                      pd.DataFrame({"us_date": r.index, "ret": r.values}),
                      left_on="T", right_on="us_date", direction="backward",
                      allow_exact_matches=False).set_index("T")
    ret, us = m["ret"], m["us_date"]
    if ETF_STALE_TO_ZERO:
        ret = ret.mask(us.eq(us.shift(1)) & us.notna(), 0.0)
    return ret, us


def align_asia(df, cal):
    """Day-T opening gap; market closed on T -> 0.0 (Section 3.4.2)."""
    return opening_gap(df).reindex(cal).fillna(0.0)


def align_etf(df, cal):
    """Backward as-of join: U.S. session dated D closes 03:00/04:00 WIB on D+1,
    so it is available before 08:35 WIB on T iff D < T (allow_exact_matches=False)."""
    r = etf_return(df).dropna()
    m = pd.merge_asof(pd.DataFrame({"T": cal}),
                      pd.DataFrame({"us_date": r.index, "ret": r.values}),
                      left_on="T", right_on="us_date", direction="backward",
                      allow_exact_matches=False).set_index("T")
    ret, us = m["ret"], m["us_date"]
    if ETF_STALE_TO_ZERO:
        ret = ret.mask(us.eq(us.shift(1)) & us.notna(), 0.0)
    return ret, us


def assign_split(index):
    s = pd.Series("out_of_range", index=index)
    for name, (a, b) in SPLITS.items():
        s[(index >= a) & (index <= b)] = name
    return s


def build_dataset(frames, target_date=None) -> pd.DataFrame:
    """Aligned dataset on the IHSG calendar. With target_date, a row for that
    session is appended using only information available before 09:00 WIB.
    The same function serves training and inference (no train/serve skew)."""
    ihsg = frames["ihsg"].copy()
    if target_date is not None:
        target_date = pd.Timestamp(target_date).normalize()
        ihsg = ihsg[ihsg.index < target_date]
        ihsg.loc[target_date, :] = np.nan
        ihsg = ihsg.sort_index()
    cal = pd.DatetimeIndex(ihsg.index)
    ds = pd.DataFrame(index=cal)
    ds.index.name = "Date"
    ds["ihsg_open"], ds["ihsg_close"] = ihsg["Open"], ihsg["Close"]
    ds["ihsg_prev_close"] = ihsg["Close"].shift(1)
    ds[TARGET] = (ds["ihsg_open"] - ds["ihsg_prev_close"]) / ds["ihsg_prev_close"]
    ds["flagged"] = flag_open_eq_prev_close(ihsg)
    ret = ihsg["Close"].pct_change()
    for k in (1, 2, 3):
        ds[f"ihsg_lag{k}"] = ret.shift(k)
    ds["ihsg_rolling_mean_5"] = ret.shift(1).rolling(5).mean()
    ds["ihsg_rolling_vol_10"] = ret.shift(1).rolling(10).std()
    for k in [k for k in OPEN_GAP_KEYS if k in frames]:
        df = frames[k] if target_date is None else frames[k][frames[k].index <= target_date]
        ds[f"{k}_closed"] = ~cal.isin(df.index)          # market closed on T -> gap imputed as 0
        ds[f"{k}_gap"] = align_asia(df, cal)
    for k in [k for k in PREV_SESSION_KEYS if k in frames]:
        df = frames[k] if target_date is None else frames[k][frames[k].index < target_date]
        if k in ETF_KEYS:
            ds[f"{k}_ret"], ds[f"{k}_us_date"] = align_etf(df, cal)
        else:
            ds[f"{k}_ret"], ds[f"{k}_us_date"] = align_prev_session(
                series_change(df, INSTRUMENTS[k].get("transform", "ret")), cal)
        us = ds[f"{k}_us_date"]
        ds[f"{k}_stale"] = us.eq(us.shift(1)) & us.notna()  # no new session -> 0
    ds["year"] = ds.index.year
    ds["split"] = assign_split(ds.index)
    return ds


def modelling_frame(ds, cfg="A"):
    """A: flagged days removed | B: flagged kept with y=0 | C: A + clean years only."""
    d = ds.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + [TARGET]).copy()
    d = d[d["split"] != "out_of_range"]
    if cfg == "A":
        d = d[~d["flagged"]]
    elif cfg == "B":
        d.loc[d["flagged"], TARGET] = 0.0
    elif cfg == "C":
        dev = ds[ds["split"].isin(["train", "val"])].dropna(subset=[TARGET])  # test years never inspected
        share = dev.groupby("year")["flagged"].mean()
        clean = share[share < CLEAN_YEAR_MAX_FLAG_SHARE].index
        d = d[~d["flagged"]]
        d = d[(d["split"] == "test") | d["year"].isin(clean)]
    return d


def xy(d, splits):
    splits = [splits] if isinstance(splits, str) else splits
    p = d[d["split"].isin(splits)]
    return p[FEATURES], p[TARGET]


# ---------------------------------------------------------------------------
# Leakage tests
# ---------------------------------------------------------------------------
def perturbation_leakage_test(cleaned, dates, seed=0) -> pd.DataFrame:
    """For each date T, randomly corrupt EVERYTHING that is not yet known at
    08:35 WIB on T and check that the features of T do not change:
      * IHSG: Open/High/Low/Close of T and of every later day
      * Asian indices: High/Low/Close of T (only the open is known) and every later day
      * U.S. ETFs / indices, FX, commodities: every session dated T or later
        (they close after 09:00 WIB on T)
    If any feature of T moves, it depends on future data -> leakage."""
    base = build_dataset(cleaned)
    rng = np.random.default_rng(seed)
    rows = []
    for T in pd.DatetimeIndex(dates):
        f2 = {}
        for k, df in cleaned.items():
            d = df.copy()
            if k == "ihsg" or k in PREV_SESSION_KEYS:
                m = d.index >= T
                cols = ["Open", "High", "Low", "Close", "Adj Close"]
                d.loc[m, cols] = d.loc[m, cols].values * rng.uniform(0.5, 1.5, (int(m.sum()), len(cols)))
            else:
                later = d.index > T
                cols = ["Open", "High", "Low", "Close", "Adj Close"]
                d.loc[later, cols] = d.loc[later, cols].values * rng.uniform(0.5, 1.5, (int(later.sum()), len(cols)))
                today = d.index == T
                c2 = ["High", "Low", "Close", "Adj Close"]
                d.loc[today, c2] = d.loc[today, c2].values * rng.uniform(0.5, 1.5, (int(today.sum()), len(c2)))
            f2[k] = d
        new = build_dataset(f2)
        a = base.loc[T, FEATURES].astype(float).values
        b = new.loc[T, FEATURES].astype(float).values
        same = np.allclose(a, b, equal_nan=True)
        rows.append({"date": T.date(), "features_unchanged": bool(same),
                     "target_changed": bool(not np.isclose(base.at[T, TARGET], new.at[T, TARGET], equal_nan=True))})
    return pd.DataFrame(rows)


def live_equals_training_test(cleaned, dates) -> pd.DataFrame:
    """The live builder (which physically removes all data from T onward)
    must reproduce the training row exactly."""
    base = build_dataset(cleaned)
    rows = []
    for T in pd.DatetimeIndex(dates):
        live = build_dataset(cleaned, target_date=T).loc[T, FEATURES].astype(float).values
        rows.append({"date": T.date(),
                     "identical": bool(np.allclose(live, base.loc[T, FEATURES].astype(float).values, equal_nan=True))})
    return pd.DataFrame(rows)


def split_integrity(d) -> dict:
    tr, va, te = (d.index[d["split"] == s] for s in ("train", "val", "test"))
    out = {"train_before_val": len(va) == 0 or tr.max() < va.min(),
           "val_before_test": te.min() > (va.max() if len(va) else tr.max()),
           "no_overlapping_dates": len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0,
           "dates_unique": d.index.is_unique, "dates_sorted": d.index.is_monotonic_increasing}
    return out


# ---------------------------------------------------------------------------
# Metrics (Section 3.9)
# ---------------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def r2_oos(y, p):
    """R2 against the zero-return benchmark: 1 - SSE/sum(y^2)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.sum((y - p) ** 2) / np.sum(y ** 2))


def directional_accuracy(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y != 0
    return float(np.mean(np.sign(p[m]) == np.sign(y[m])))


def balanced_directional_accuracy(y, p):
    """Mean of the hit rate on up days and on down days (days with y = 0 excluded).
    Unlike plain DA it cannot be inflated by always predicting the more frequent direction."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    rates = [float(np.mean(np.sign(p[m]) == np.sign(y[m]))) for m in (y > 0, y < 0) if m.any()]
    return float(np.mean(rates)) if rates else float("nan")


def majority_da(y_train, y_test):
    yt = np.asarray(y_train, float)
    sign = 1.0 if (yt[yt != 0] > 0).mean() >= 0.5 else -1.0
    ys = np.asarray(y_test, float)
    return float(np.mean(np.sign(ys[ys != 0]) == sign)), sign


def diebold_mariano(y, p1, p2, h=1):
    """DM test (squared error) with Harvey-Leybourne-Newbold correction.
    DM < 0 -> forecast 1 more accurate."""
    y, p1, p2 = (np.asarray(a, float) for a in (y, p1, p2))
    d = (y - p1) ** 2 - (y - p2) ** 2
    n, db = len(d), d.mean()
    gam = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = db / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


# ---------------------------------------------------------------------------
# Layer 3 - prediction service
# ---------------------------------------------------------------------------
def explain(model, X: pd.DataFrame):
    """Local TreeSHAP attributions -> (DataFrame, base value)."""
    if type(model).__name__ == "VotingRegressor":
        # ensemble: SHAP values are additive, so the ensemble attribution is the
        # weighted sum of each member's attribution (exact, not an approximation)
        w = np.asarray(model.weights if model.weights is not None else [1.0] * len(model.estimators_), float)
        w = w / w.sum()
        total, base = None, 0.0
        for wi, est in zip(w, model.estimators_):
            c, b = explain(est, X)
            total = c * wi if total is None else total + c * wi
            base += wi * b
        return total, base
    if type(model).__name__ == "XGBRegressor":
        import xgboost as xgb
        c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return pd.DataFrame(c[:, :-1], index=X.index, columns=X.columns), float(c[0, -1])
    import shap
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X, check_additivity=False)
    return pd.DataFrame(sv, index=X.index, columns=X.columns), float(np.ravel(ex.expected_value)[0])


def sentiment_score(x, meta):
    """0-100 score: SHAP-weighted standardised pre-market signals, tanh-squashed."""
    w, sd = meta["sentiment_weights"], meta["feature_std_dev"]
    z = {f: float(np.clip(x[f] / sd[f], -3, 3)) for f in PREMARKET_FEATURES}
    s = sum(w[f] * z[f] for f in PREMARKET_FEATURES)
    score = float(50 + 50 * np.tanh(s / 1.5))
    label = ("Strongly bearish" if score < 25 else "Bearish" if score < 40 else
             "Neutral" if score <= 60 else "Bullish" if score <= 75 else "Strongly bullish")
    return {"score": score, "label": label, "z": z,
            "breadth_up": int(sum(x[f] > 0 for f in PREMARKET_FEATURES)),
            "breadth_total": len(PREMARKET_FEATURES)}


def historical_analogs(x, history, meta, k=10):
    """k nearest past sessions (standardised pre-market signals), no look-ahead."""
    h = history.dropna(subset=PREMARKET_FEATURES + [TARGET])
    h = h[~h["flagged"].astype(bool)]
    sd = pd.Series(meta["feature_std_dev"])[PREMARKET_FEATURES]
    dist = np.sqrt((((h[PREMARKET_FEATURES] - x[PREMARKET_FEATURES].astype(float)) / sd) ** 2).sum(axis=1))
    nn = dist.nsmallest(k).index
    tab = h.loc[nn, PREMARKET_FEATURES + [TARGET]].copy()
    tab.insert(0, "distance", dist[nn])
    y = tab[TARGET]
    return {"table": tab, "mean": float(y.mean()), "median": float(y.median()),
            "share_up": float((y > 0).mean()), "k": int(len(tab))}


def estimate(model, meta, model_name, x, prev_close, with_shap=True):
    X = x[FEATURES].astype(float).to_frame().T
    y_hat = float(model.predict(X)[0])
    iv = meta["intervals"][model_name]
    lo, hi = y_hat + iv["q_lower"], y_hat + iv["q_upper"]
    out = {"model": model_name, "y_hat": y_hat, "prev_close": float(prev_close),
           "open_hat": prev_close * (1 + y_hat), "lower_y": lo, "upper_y": hi,
           "lower_open": prev_close * (1 + lo), "upper_open": prev_close * (1 + hi),
           "direction": "UP" if y_hat > 0 else "DOWN" if y_hat < 0 else "FLAT",
           "features": {f: float(x[f]) for f in FEATURES}}
    if with_shap:
        try:
            c, base = explain(model, X)
            out["shap"], out["shap_base"] = c.iloc[0].to_dict(), base
        except Exception as e:  # noqa: BLE001 - the estimate itself is still valid without attribution
            out["shap"], out["shap_base"], out["shap_error"] = None, None, f"{type(e).__name__}: {e}"
    return out


def predict_for_date(frames, target_date, model, meta, model_name, k_analogs=10):
    """Full estimate for one IHSG session using only data available before it."""
    target_date = pd.Timestamp(target_date).normalize()
    cleaned, _ = clean_all(frames)
    ds = build_dataset(cleaned, target_date=target_date)
    row = ds.loc[target_date]
    missing = [f for f in FEATURES if f not in row.index or pd.isna(row[f])]
    if missing:
        raise ValueError(f"Cannot build features for {target_date.date()}: missing {missing}")
    closes = ds["ihsg_close"].dropna()
    out = estimate(model, meta, model_name, row, float(closes.iloc[-1]))
    out["target_date"] = str(target_date.date())
    out["prev_close_date"] = str(closes.index[-1].date())
    out["sentiment"] = sentiment_score(row, meta)
    out["analogs"] = historical_analogs(row, ds[ds.index < target_date], meta, k_analogs)
    out["warnings"] = [f"{INSTRUMENTS[k]['label']}: no session on {target_date.date()} "
                       "(holiday / not open yet) -> gap = 0" for k in OPEN_GAP_KEYS
                       if f"{k}_gap" in FEATURES and target_date not in cleaned[k].index]
    out["etf_session"] = {k: str(pd.Timestamp(row[f"{k}_us_date"]).date())
                          for k in ETF_KEYS if pd.notna(row[f"{k}_us_date"])}
    ih = cleaned["ihsg"]
    if target_date in ih.index:
        o = float(ih.at[target_date, "Open"])
        out["actual_open"], out["actual_y"] = o, o / out["prev_close"] - 1
        out["actual_flagged"] = abs(o - out["prev_close"]) <= FLAG_TOL * out["prev_close"]
    return out


def idx_holidays(year: int) -> set:
    """IDX non-trading weekdays: Indonesian public holidays (python 'holidays' package, if installed)
    plus extra dates from the env variable IHSG_EXTRA_HOLIDAYS="2026-12-24,2026-12-31,..." for
    collective leave (cuti bersama) and exchange-only closures announced by the IDX."""
    import os
    out = set()
    try:
        import holidays
        out |= {pd.Timestamp(d) for d in holidays.country_holidays("ID", years=year)}
    except Exception:  # noqa: BLE001 - package missing: weekends + extra dates only
        pass
    for s in os.environ.get("IHSG_EXTRA_HOLIDAYS", "").split(","):
        if s.strip():
            out.add(pd.Timestamp(s.strip()).normalize())
    return out


def next_session_date(now=None, open_hour: int = 9):
    """The IHSG session the live estimate is for: today before 09:00 WIB, otherwise the next
    trading day; weekends and IDX holidays are skipped."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(ZoneInfo(TIMEZONE))).tz_localize(None)
    d = now.normalize()
    if now.hour >= open_hour:
        d += pd.Timedelta(days=1)
    hol = idx_holidays(d.year) | idx_holidays(d.year + 1)
    while d.weekday() >= 5 or d in hol:
        d += pd.Timedelta(days=1)
    return d


def format_report(p):
    s, a = p["sentiment"], p["analogs"]
    lines = [f"IHSG opening estimate for {p['target_date']}  (model: {p['model']})",
             f"  previous close ({p['prev_close_date']}): {p['prev_close']:,.2f}",
             f"  estimated gap  : {p['y_hat'] * 100:+.3f} %   direction: {p['direction']}",
             f"  estimated open : {p['open_hat']:,.2f}",
             f"  95% interval   : {p['lower_open']:,.2f} - {p['upper_open']:,.2f}",
             f"  sentiment      : {s['score']:.0f}/100 ({s['label']}), "
             f"{s['breadth_up']}/{s['breadth_total']} signals up",
             f"  analogs (k={a['k']}): mean gap {a['mean'] * 100:+.3f} %, {a['share_up'] * 100:.0f}% opened up"]
    if "actual_open" in p:
        lines.append(f"  ACTUAL open    : {p['actual_open']:,.2f} ({p['actual_y'] * 100:+.3f} %)")
    lines += [f"  ! {w}" for w in p["warnings"]]
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Ablation study helpers (Section 2c): same validation days for every candidate
# ---------------------------------------------------------------------------
def date_folds(eval_index, n_splits=5):
    """Expanding-window folds defined on DATES: the evaluation days are split chronologically into
    n_splits + 1 blocks (like TimeSeriesSplit); fold k validates on block k+1. Training data for a
    fold = every available row dated before the validation block (so a longer history only adds
    older training rows and the validation days stay identical across candidates)."""
    idx = pd.DatetimeIndex(eval_index).sort_values()
    blocks = np.array_split(np.arange(len(idx)), n_splits + 1)
    return [(idx[b[0]], idx[b[-1]]) for b in blocks[1:]]


# ---------------------------------------------------------------------------
# Plain-language accuracy (for the exhibition / industry judges)
# ---------------------------------------------------------------------------
def accuracy_summary(y, p, prev_close, q_lower=None, q_upper=None) -> dict:
    """Easy-to-read accuracy figures of one model on one period.
    * direction accuracy: share of days (y != 0) where the predicted direction was right
    * balanced direction accuracy: mean of the hit rate on up days and on down days
    * interval hit rate: share of days the actual opening fell inside the 95% interval
    * error in IHSG points: |actual open - estimated open|"""
    y, p, pc = (np.asarray(a, float) for a in (y, p, prev_close))
    err_pts = np.abs(y - p) * pc
    out = {"direction_accuracy": directional_accuracy(y, p) if np.any(p != 0) else np.nan,
           "balanced_direction_accuracy": balanced_directional_accuracy(y, p) if np.any(p != 0) else np.nan,
           "mean_error_points": float(err_pts.mean()), "median_error_points": float(np.median(err_pts)),
           "within_10_points": float(np.mean(err_pts <= 10)), "within_20_points": float(np.mean(err_pts <= 20)),
           "within_0.25pct": float(np.mean(np.abs(y - p) <= 0.0025)), "days": int(len(y))}
    if q_lower is not None:
        out["interval_hit_rate"] = float(np.mean((y >= p + q_lower) & (y <= p + q_upper)))
    return out


def strong_signal_table(y_test, p_test, p_dev_oof, quantiles=(0.0, 0.25, 0.5, 0.75, 0.9)) -> pd.DataFrame:
    """Direction accuracy when only 'strong' estimates are used. The thresholds are quantiles of
    |prediction| on the DEVELOPMENT out-of-fold predictions (never chosen with the test set)."""
    y, p = np.asarray(y_test, float), np.asarray(p_test, float)
    ref = np.abs(pd.Series(p_dev_oof).dropna().values)
    rows = []
    for q in quantiles:
        thr = float(np.quantile(ref, q)) if q > 0 else 0.0
        m = (np.abs(p) > thr) & (y != 0)
        rows.append({"signal_strength": "all days" if q == 0 else f"|estimate| > dev {int(q * 100)}th pct",
                     "threshold_pct": thr * 100, "days_used": int(m.sum()),
                     "coverage": float(m.sum() / max((y != 0).sum(), 1)),
                     "direction_accuracy": float(np.mean(np.sign(p[m]) == np.sign(y[m]))) if m.any() else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Economic value of the signal (theoretical back-test)
# ---------------------------------------------------------------------------
def backtest_gap(y, p, threshold=0.0, cost_bps=0.0) -> pd.DataFrame:
    """THEORETICAL gap strategy: position = sign(estimate) when |estimate| > threshold, else flat.
    Daily P&L = position * actual gap - cost * |position|. It assumes the position can be held at the
    previous close, so it measures how much economic information the estimate carries (an upper bound),
    not a profit that can be realised by trading at the open."""
    y, p = pd.Series(y, dtype=float), pd.Series(np.asarray(p, float), index=pd.Series(y).index)
    pos = np.sign(p).where(p.abs() > threshold, 0.0)
    pnl = pos * y - (cost_bps / 1e4) * pos.abs()
    return pd.DataFrame({"position": pos, "pnl": pnl, "equity": (1 + pnl).cumprod()})


def backtest_stats(bt: pd.DataFrame) -> dict:
    pnl, eq = bt["pnl"], bt["equity"]
    traded = bt["position"] != 0
    dd = eq / eq.cummax() - 1
    sd = pnl.std()
    return {"total_return": float(eq.iloc[-1] - 1) if len(eq) else np.nan,
            "trades": int(traded.sum()), "win_rate": float((pnl[traded] > 0).mean()) if traded.any() else np.nan,
            "avg_pnl_per_trade_pct": float(pnl[traded].mean() * 100) if traded.any() else np.nan,
            "max_drawdown": float(dd.min()) if len(dd) else np.nan,
            "sharpe_annual": float(pnl.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan}
