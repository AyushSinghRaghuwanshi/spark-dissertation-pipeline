"""
data_loader.py
==============
SPARK Dataset Loader
Dissertation: Explainable Identification of Operational Drivers of High-Energy
Consumption in Production Systems
MSc Applied Artificial Intelligence, University of Warwick WMG

Strict rules:
- NEVER extracts the full dataset to disk
- NEVER modifies any original ZIP or CSV file
- Reads individual .csv.xz files directly from inside ZIP archives using zipfile
- All operations are READ-ONLY on the source dataset

SPARK dataset confirmed at:
  C:\\Users\\ayush\\Downloads\\Dissertation_Dataset\\10.35097-bjdg3m3rg5jv3skk\\data\\dataset

HIPE dataset also available at (precursor dataset, same machines, 2017):
  C:\\Users\\ayush\\Downloads\\Dissertation_Docs\\Dissertation_Dataset
"""

from pathlib import Path
import zipfile
import io

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  — update if you move the dataset
# ─────────────────────────────────────────────────────────────────────────────

SPARK_DATASET_PATH = Path(
    r"C:\Users\ayush\Downloads\Dissertation_Dataset"
    r"\10.35097-bjdg3m3rg5jv3skk\data\dataset"
)

HIPE_DATASET_PATH = Path(
    r"C:\Users\ayush\Downloads\Dissertation_Docs\Dissertation_Dataset"
)

PROJECT_ROOT = Path(r"C:\Users\ayush\Downloads\Dissertation_SPARK_Project")

# Key SPARK ZIP files expected in SPARK_DATASET_PATH
SPARK_KEY_FILES = [
    "00meta_data.zip",
    "01exogenous_data.zip",
    "02dataset_clean_validation.zip",
    "EPI_ChipPress.zip",
    "EPI_SolderOven.zip",
    "EPI_WashingMachine.zip",
    "EPI_TotalLoad.zip",
]

# Recommended working subset for dissertation
SUBSET_MACHINES = ["EPI_ChipPress", "EPI_SolderOven", "EPI_WashingMachine", "EPI_TotalLoad"]
SUBSET_CHANNELS = ["P_total", "I_sys", "PF_total", "Q_total", "S_total", "THD_I1", "Freq"]
SUBSET_YEARS    = [2021, 2022]


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHECK PATHS
# ─────────────────────────────────────────────────────────────────────────────

def check_spark_path():
    """Confirm the SPARK dataset path exists and is accessible."""
    if SPARK_DATASET_PATH.exists():
        print(f"[OK]  SPARK dataset path found:\n      {SPARK_DATASET_PATH}")
        return True
    else:
        print(f"[ERR] SPARK dataset path NOT found:\n      {SPARK_DATASET_PATH}")
        print("      Please verify the path and update SPARK_DATASET_PATH above.")
        return False


def check_hipe_path():
    """Confirm the HIPE dataset path exists."""
    if HIPE_DATASET_PATH.exists():
        print(f"[OK]  HIPE dataset path found:\n      {HIPE_DATASET_PATH}")
        return True
    else:
        print(f"[WARN] HIPE dataset path not found:\n       {HIPE_DATASET_PATH}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# 2. LIST DATASET CONTENTS
# ─────────────────────────────────────────────────────────────────────────────

def list_spark_files():
    """List all files in the SPARK dataset folder with sizes."""
    if not check_spark_path():
        return []

    files = sorted(SPARK_DATASET_PATH.iterdir())
    print(f"\nFound {len(files)} items in SPARK dataset folder:")
    for f in files:
        size_gb = f.stat().st_size / (1024 ** 3)
        print(f"  {size_gb:6.2f} GB  {f.name}")
    return files


def list_hipe_files():
    """List all files and folders in the HIPE dataset folder."""
    if not check_hipe_path():
        return []

    items = sorted(HIPE_DATASET_PATH.iterdir())
    print(f"\nFound {len(items)} items in HIPE dataset folder:")
    for item in items:
        if item.is_dir():
            csv_count = len(list(item.glob("*.csv")))
            print(f"  [DIR]  {item.name}  ({csv_count} CSV files inside)")
        else:
            size_mb = item.stat().st_size / (1024 ** 2)
            print(f"  {size_mb:8.1f} MB  {item.name}")
    return items


# ─────────────────────────────────────────────────────────────────────────────
# 3. CHECK KEY SPARK FILES
# ─────────────────────────────────────────────────────────────────────────────

def check_spark_key_files():
    """Check which of the expected SPARK key files are present."""
    print("\nChecking for key SPARK files:")
    all_found = True
    for fname in SPARK_KEY_FILES:
        fpath = SPARK_DATASET_PATH / fname
        if fpath.exists():
            size_gb = fpath.stat().st_size / (1024 ** 3)
            print(f"  [OK]  {fname}  ({size_gb:.2f} GB)")
        else:
            print(f"  [MISSING]  {fname}")
            all_found = False
    if all_found:
        print("\n  All key SPARK files confirmed present.")
    else:
        print("\n  Some SPARK files are missing — check the dataset path.")
    return all_found


# ─────────────────────────────────────────────────────────────────────────────
# 4. PEEK INSIDE A ZIP (NO EXTRACTION)
# ─────────────────────────────────────────────────────────────────────────────

def list_zip_contents(zip_name: str, max_entries: int = 50):
    """
    Open a SPARK ZIP file and list its internal paths.
    Does NOT extract anything to disk.
    """
    zip_path = SPARK_DATASET_PATH / zip_name
    if not zip_path.exists():
        print(f"[ERR] ZIP not found: {zip_path}")
        return []

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = zf.namelist()

    print(f"\nFirst {max_entries} entries inside {zip_name} "
          f"(total: {len(entries)}):")
    for entry in entries[:max_entries]:
        print(f"  {entry}")
    return entries


def find_channel_file(zip_name: str, machine: str, channel: str, year: int):
    """
    Search inside a ZIP for a specific machine/channel/year .csv.xz file.
    Returns the internal path string if found, else None.
    Does NOT extract.
    """
    target = f"{machine}/{channel}/{year}_{channel}.csv.xz"
    zip_path = SPARK_DATASET_PATH / zip_name
    if not zip_path.exists():
        print(f"[ERR] ZIP not found: {zip_path}")
        return None

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = zf.namelist()

    if target in entries:
        print(f"[FOUND]  {target}  in  {zip_name}")
        return target
    else:
        print(f"[NOT FOUND]  {target}  in  {zip_name}")
        # Show available files for that machine/channel
        matches = [e for e in entries if f"{machine}/{channel}/" in e]
        if matches:
            print(f"  Available years for {machine}/{channel}:")
            for m in matches:
                print(f"    {m}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 5. LOAD A SINGLE CHANNEL (lazy, no full extraction)
# ─────────────────────────────────────────────────────────────────────────────

def load_channel(machine: str, channel: str, year: int):
    """
    Load a single machine/channel/year CSV directly from inside the machine ZIP.
    Uses zipfile + io to stream the .csv.xz without writing to disk.

    Returns a pandas DataFrame with columns [WsDateTime, <channel>].
    Raises FileNotFoundError if the ZIP or internal file is missing.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required: pip install pandas")

    zip_name = f"{machine}.zip"
    zip_path = SPARK_DATASET_PATH / zip_name
    internal_path = f"{machine}/{channel}/{year}_{channel}.csv.xz"

    if not zip_path.exists():
        raise FileNotFoundError(f"Machine ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if internal_path not in zf.namelist():
            raise FileNotFoundError(
                f"Internal file not found: {internal_path} in {zip_name}"
            )
        with zf.open(internal_path) as f:
            raw_bytes = io.BytesIO(f.read())

    df = pd.read_csv(raw_bytes, compression="xz", parse_dates=["WsDateTime"])
    df.rename(columns={df.columns[1]: channel}, inplace=True)
    print(f"[OK] Loaded {machine}/{channel}/{year}: "
          f"{len(df):,} rows, columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. LOAD SUBSET (multi-machine, multi-channel, multi-year)
# ─────────────────────────────────────────────────────────────────────────────

def load_subset(
    machines=None, channels=None, years=None, verbose=True
):
    """
    Load the recommended dissertation subset.
    Defaults to SUBSET_MACHINES, SUBSET_CHANNELS, SUBSET_YEARS.

    Returns a dict: {machine: {channel: {year: DataFrame}}}
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required: pip install pandas")

    machines = machines or SUBSET_MACHINES
    channels = channels or SUBSET_CHANNELS
    years    = years    or SUBSET_YEARS

    data = {}
    for machine in machines:
        data[machine] = {}
        for channel in channels:
            data[machine][channel] = {}
            for year in years:
                try:
                    df = load_channel(machine, channel, year)
                    data[machine][channel][year] = df
                except FileNotFoundError as e:
                    if verbose:
                        print(f"[SKIP] {machine}/{channel}/{year}: {e}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# 7. QUICK RUN (safe inspection only — no data loaded)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("SPARK Dataset Inspection")
    print("=" * 60)

    # Step 1: check paths
    spark_ok = check_spark_path()
    hipe_ok  = check_hipe_path()

    if spark_ok:
        # Step 2: list files
        list_spark_files()

        # Step 3: check key files
        check_spark_key_files()

        # Step 4: peek inside EPI_ChipPress.zip
        entries = list_zip_contents("EPI_ChipPress.zip", max_entries=50)

        # Step 5: search for 2021 P_total file
        find_channel_file("EPI_ChipPress.zip", "EPI_ChipPress", "P_total", 2021)

    if hipe_ok:
        list_hipe_files()

    print("\n" + "=" * 60)
    print("Inspection complete. No files were extracted or modified.")
    print("=" * 60)
