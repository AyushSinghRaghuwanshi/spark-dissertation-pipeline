"""
feature_engineering.py
=======================
Feature engineering for the dissertation ML pipeline.
Dissertation: Explainable Identification of Operational Drivers of High-Energy
Consumption in Production Systems
MSc Applied Artificial Intelligence, University of Warwick WMG

Produces features for:
  - Temporal patterns (hour, day, shift, holiday)
  - Rolling statistics (lag, rolling mean/std, rate of change)
  - Emission-aware features (CO2 estimate per window)
  - Operating state features (added after clustering step)
"""

import pandas as pd
import numpy as np
from pathlib import Path

EXOGENOUS_ZIP = Path(
    r"C:\Users\ayush\Downloads\Dissertation_Dataset"
    r"\10.35097-bjdg3m3rg5jv3skk\data\dataset\01exogenous_data.zip"
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEMPORAL FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar and shift-based temporal features.

    Expects a UTC-aware DatetimeIndex. Converts to Europe/Berlin local time
    for hour-of-day and shift computation.

    Added columns:
      hour_of_day, day_of_week, month, is_weekend,
      shift (0=night 22-6, 1=morning 6-14, 2=afternoon 14-22)
    """
    df = df.copy()
    local = df.index.tz_convert("Europe/Berlin")

    df["hour_of_day"]  = local.hour
    df["day_of_week"]  = local.dayofweek          # 0=Monday, 6=Sunday
    df["month"]        = local.month
    df["is_weekend"]   = (local.dayofweek >= 5).astype(int)

    def assign_shift(hour):
        if 6 <= hour < 14:
            return 1   # morning
        elif 14 <= hour < 22:
            return 2   # afternoon
        else:
            return 0   # night

    df["shift"] = df["hour_of_day"].apply(assign_shift)
    return df


def add_holiday_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Join public holiday indicator from HIPE exogenous data.
    Reads holidays_kalsruhe_bw_2018_2024.csv from inside 01exogenous_data.zip.

    Added columns: is_holiday
    """
    import zipfile, io

    if not EXOGENOUS_ZIP.exists():
        print("[WARN] Exogenous ZIP not found — skipping holiday feature.")
        df["is_holiday"] = 0
        return df

    with zipfile.ZipFile(EXOGENOUS_ZIP, "r") as zf:
        with zf.open("01exogenous_data/holidays_kalsruhe_bw_2018_2024.csv") as f:
            holidays = pd.read_csv(f, parse_dates=["date"])

    holidays = holidays[["date", "is_holiday"]].copy()
    holidays["is_holiday"] = holidays["is_holiday"].astype(int)
    holidays["date_only"] = holidays["date"].dt.date

    df = df.copy()
    df["date_only"] = df.index.tz_convert("Europe/Berlin").date
    df = df.merge(
        holidays[["date_only", "is_holiday"]],
        on="date_only",
        how="left"
    ).drop(columns=["date_only"])
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. ROLLING AND LAG FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def add_rolling_features(
    df: pd.DataFrame,
    col: str = "P_total_mean",
    short_window: int = 5,
    long_window: int = 10,
) -> pd.DataFrame:
    """
    Add rolling statistics and lag features on the primary energy channel.

    Added columns:
      {col}_lag1, {col}_roll{short}_mean, {col}_roll{short}_std,
      {col}_roll{long}_mean, {col}_roll{long}_std, {col}_roc
    """
    df = df.copy()
    df[f"{col}_lag1"]               = df[col].shift(1)
    df[f"{col}_roll{short_window}_mean"] = df[col].rolling(short_window).mean()
    df[f"{col}_roll{short_window}_std"]  = df[col].rolling(short_window).std()
    df[f"{col}_roll{long_window}_mean"]  = df[col].rolling(long_window).mean()
    df[f"{col}_roll{long_window}_std"]   = df[col].rolling(long_window).std()
    df[f"{col}_roc"]                = df[col].diff()   # rate of change (window-to-window)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. EMISSION-AWARE FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def load_emission_intensity() -> pd.DataFrame:
    """
    Load grid emission intensity from inside 01exogenous_data.zip.
    Returns a DataFrame indexed by UTC timestamp with column emission_intensity_g_per_kwh.
    Does NOT extract to disk.
    """
    import zipfile, io

    if not EXOGENOUS_ZIP.exists():
        raise FileNotFoundError(f"Exogenous ZIP not found: {EXOGENOUS_ZIP}")

    with zipfile.ZipFile(EXOGENOUS_ZIP, "r") as zf:
        fname = "01exogenous_data/electricity_emissions_15min_transnetbw_2018_2024.csv"
        with zf.open(fname) as f:
            emissions = pd.read_csv(
                f,
                parse_dates=["utc_datetime"],
                index_col="utc_datetime",
            )

    emissions.index = pd.to_datetime(emissions.index, utc=True)
    print(f"[OK] Emission intensity loaded: {len(emissions):,} rows "
          f"({emissions.index.min().date()} → {emissions.index.max().date()})")
    return emissions[["emission_intensity_g_per_kwh"]]


def add_emission_features(
    windows: pd.DataFrame,
    window_duration_minutes: float = 1.0,
) -> pd.DataFrame:
    """
    Join emission intensity and estimate CO2 per window.

    Downsamples windows to 15-minute buckets to match emission data resolution,
    then computes:
      emission_intensity_g_per_kwh  — grid carbon intensity at that time
      estimated_co2_g               — estimated grams CO2 for the window

    Args:
        windows:                  Window DataFrame with UTC DatetimeIndex.
        window_duration_minutes:  Duration of each window in minutes.
    """
    emissions = load_emission_intensity()

    windows = windows.copy()
    # Round index to 15-minute bucket for join
    bucket_15min = windows.index.floor("15min")
    windows["_bucket"] = bucket_15min

    emissions_reset = emissions.reset_index().rename(
        columns={"utc_datetime": "_bucket"}
    )
    windows = windows.merge(emissions_reset, on="_bucket", how="left").drop(
        columns=["_bucket"]
    )

    # Estimate CO2: P_total_mean (W) × window_hours = Wh; Wh/1000 = kWh; × g/kWh = g CO2
    window_hours = window_duration_minutes / 60.0
    windows["estimated_co2_g"] = (
        windows["P_total_mean"] / 1000.0
        * window_hours
        * windows["emission_intensity_g_per_kwh"]
    )
    return windows


# ─────────────────────────────────────────────────────────────────────────────
# 4. STATE FEATURES (added after clustering)
# ─────────────────────────────────────────────────────────────────────────────

def add_state_features(df: pd.DataFrame, state_col: str = "cluster_state") -> pd.DataFrame:
    """
    Add operating state transition features after clustering labels are assigned.

    Expects df to already have a cluster_state column (integer or string label).

    Added columns:
      prev_state        — cluster_state of the previous window
      state_changed     — 1 if state changed from previous window
      state_duration    — consecutive windows in the current state
      transition_type   — string "state_A→state_B" (or "stable" if unchanged)
    """
    df = df.copy()
    df["prev_state"]     = df[state_col].shift(1)
    df["state_changed"]  = (df[state_col] != df["prev_state"]).astype(int)

    # State duration: how many consecutive windows in the same state
    group_ids = df["state_changed"].cumsum()
    df["state_duration"] = group_ids.groupby(group_ids).cumcount() + 1

    df["transition_type"] = df.apply(
        lambda r: f"{r['prev_state']}→{r[state_col]}"
        if r["state_changed"] == 1
        else "stable",
        axis=1,
    )
    return df
