"""
preprocessing.py
================
Preprocessing pipeline for SPARK time-series data.
Dissertation: Explainable Identification of Operational Drivers of High-Energy
Consumption in Production Systems
MSc Applied Artificial Intelligence, University of Warwick WMG

Handles:
- Timezone localisation (naive Europe/Berlin → UTC)
- Short-gap interpolation (≤5 min linear)
- Long-gap flagging (>5 min marked is_gap=True)
- Reindexing to full 5-second DatetimeIndex
- Window creation (non-overlapping, fixed duration)
- High-energy event labelling (percentile-based)

NOTE: Call functions in order:
  1. localise_timestamps()
  2. reindex_to_full_grid()
  3. interpolate_short_gaps()
  4. create_windows()
  5. label_high_energy()
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# 1. TIMESTAMP LOCALISATION
# ─────────────────────────────────────────────────────────────────────────────
def localise_timestamps(df: pd.DataFrame, ts_col: str = "WsDateTime") -> pd.DataFrame:
    """
    Localise naive machine timestamps (assumed Europe/Berlin) to UTC.
    """
    df = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(df[ts_col]):
        df[ts_col] = pd.to_datetime(df[ts_col])

    if df[ts_col].dt.tz is None:
        df[ts_col] = (
            df[ts_col]
            .dt.tz_localize(
                "Europe/Berlin",
                ambiguous="NaT",
                nonexistent="shift_forward"
            )
            .dt.tz_convert("UTC")
        )

    df = df.dropna(subset=[ts_col])
    df = df.set_index(ts_col).sort_index()

    duplicate_count = df.index.duplicated().sum()
    if duplicate_count > 0:
        print(f"[WARN] Dropping {duplicate_count:,} duplicate timestamps after timezone conversion")
        df = df[~df.index.duplicated(keep="first")]

    return df
# ─────────────────────────────────────────────────────────────────────────────
# 2. REINDEX TO FULL 5-SECOND GRID
# ─────────────────────────────────────────────────────────────────────────────

def reindex_to_full_grid(df: pd.DataFrame, freq: str = "5s") -> pd.DataFrame:
    """
    Reindex to a regular DatetimeIndex, making gaps explicit as NaN.

    Args:
        df:   DataFrame with a UTC-aware DatetimeIndex.
        freq: Sampling frequency string (default '5s').

    Returns:
        DataFrame reindexed to a complete regular grid.
    """
    full_index = pd.date_range(
        start=df.index.min().floor(freq),
        end=df.index.max().ceil(freq),
        freq=freq,
        tz="UTC",
    )
    df_reindexed = df.reindex(full_index)
    df_reindexed.index.name = "WsDateTime"
    return df_reindexed


# ─────────────────────────────────────────────────────────────────────────────
# 3. GAP INTERPOLATION AND FLAGGING
# ─────────────────────────────────────────────────────────────────────────────

def interpolate_short_gaps(
    df: pd.DataFrame,
    short_gap_limit: str = "5min",
    freq: str = "5s",
) -> pd.DataFrame:
    """
    Interpolate short gaps (≤ short_gap_limit) with linear interpolation.
    Mark any remaining NaN position as is_gap=True.

    Args:
        df:               Reindexed DataFrame with NaN gaps.
        short_gap_limit:  Max gap duration to interpolate (default '5min').
        freq:             Sampling frequency string.

    Returns:
        DataFrame with interpolated values and an 'is_gap' boolean column.
    """
    df = df.copy()
    limit_steps = pd.Timedelta(short_gap_limit) // pd.Timedelta(freq)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        df[col] = df[col].interpolate(method="time", limit=int(limit_steps))

    df["is_gap"] = df[numeric_cols].isna().any(axis=1)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. WINDOWING
# ─────────────────────────────────────────────────────────────────────────────

def create_windows(
    df: pd.DataFrame,
    window_size: str = "1min",
    min_valid_fraction: float = 0.80,
    value_col: str = "P_total",
) -> pd.DataFrame:
    """
    Create non-overlapping time windows and compute per-window statistics.

    Windows with more than (1 - min_valid_fraction) missing steps are dropped.

    Args:
        df:                  Preprocessed DataFrame with DatetimeIndex.
        window_size:         Non-overlapping window duration (default '1min').
        min_valid_fraction:  Minimum fraction of non-gap steps to keep a window.
        value_col:           Primary channel column name.

    Returns:
        DataFrame indexed by window start time, with columns:
          mean, max, min, std, range, nan_fraction, is_gap_window
    """
    numeric_cols = [c for c in df.columns if c != "is_gap"]

    agg_dict = {}
    for col in numeric_cols:
        agg_dict[f"{col}_mean"] = (col, "mean")
        agg_dict[f"{col}_max"]  = (col, "max")
        agg_dict[f"{col}_std"]  = (col, "std")

    agg_dict["gap_fraction"] = ("is_gap", "mean")

    windows = df.resample(window_size).agg(
        **{k: pd.NamedAgg(column=v[0], aggfunc=v[1]) for k, v in agg_dict.items()}
    )

    # Derive range for primary channel
    primary_max  = df[value_col].resample(window_size).max()
    primary_min  = df[value_col].resample(window_size).min()
    windows[f"{value_col}_range"] = primary_max - primary_min

    # Drop windows with too many gaps
    windows["is_valid"] = windows["gap_fraction"] <= (1 - min_valid_fraction)
    windows = windows[windows["is_valid"]].drop(columns=["is_valid"])

    print(f"Created {len(windows):,} valid windows "
          f"(window_size={window_size}, min_valid={min_valid_fraction:.0%})")
    return windows


# ─────────────────────────────────────────────────────────────────────────────
# 5. HIGH-ENERGY LABELLING
# ─────────────────────────────────────────────────────────────────────────────

def label_high_energy(
    windows: pd.DataFrame,
    value_col: str = "P_total_mean",
    percentile: float = 95.0,
) -> pd.DataFrame:
    """
    Label each window as high_energy (1) or normal (0) using a
    percentile-based threshold computed from the window data.

    Args:
        windows:    Window-aggregated DataFrame from create_windows().
        value_col:  Column to threshold (default 'P_total_mean').
        percentile: Percentile threshold (default 95th).

    Returns:
        DataFrame with added columns:
          high_energy_threshold, high_energy_label
    """
    windows = windows.copy()
    threshold = np.percentile(windows[value_col].dropna(), percentile)
    windows["high_energy_threshold"] = threshold
    windows["high_energy_label"] = (windows[value_col] >= threshold).astype(int)

    n_high = windows["high_energy_label"].sum()
    n_total = len(windows)
    print(f"High-energy threshold ({percentile}th pct): {threshold:.1f} W")
    print(f"High-energy windows: {n_high:,} / {n_total:,} "
          f"({n_high / n_total:.1%})")
    return windows
