from pathlib import Path

import pandas as pd

from .config import (
    CRIME_SEVERITY,
    MAX_ANALYSIS_ROWS,
    MAX_SOURCE_ROWS,
    RANDOM_STATE,
    RECENT_YEARS_FOR_ANALYSIS,
)


def load_and_prepare_dataset(csv_path):
    csv_path = Path(csv_path)
    cache_path = csv_path.with_name(f"{csv_path.stem}_cleaned_cache.pkl")

    if cache_path.exists() and cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
        return pd.read_pickle(cache_path)

    required_columns = [
        "Date",
        "Primary Type",
        "Community Area",
        "District",
        "Beat",
        "Block",
        "Latitude",
        "Longitude",
        "Location",
    ]
    df = pd.read_csv(
        csv_path,
        usecols=lambda column: column in required_columns,
        low_memory=False,
        nrows=MAX_SOURCE_ROWS,
    )
    df = _standardize_chicago_dataset(df)
    df = df.dropna(subset=["DateTime", "Area", "Latitude", "Longitude", "Crime_Type"]).copy()
    df = _limit_to_recent_clean_window(df)

    df["Hour"] = df["DateTime"].dt.hour
    df["DayOfWeek"] = df["DateTime"].dt.day_name()
    df["Day"] = df["DateTime"].dt.day
    df["Month"] = df["DateTime"].dt.month
    df["Is_Weekend"] = df["DateTime"].dt.dayofweek.isin([5, 6]).astype(int)
    df["Crime_Severity"] = df["Crime_Type"].map(CRIME_SEVERITY).fillna(2).astype(int)

    area_counts = df.groupby("Area").size().rename("Area_Crime_Count")
    df = df.merge(area_counts, on="Area", how="left")

    max_area_count = max(df["Area_Crime_Count"].max(), 1)
    df["Area_Frequency_Score"] = df["Area_Crime_Count"] / max_area_count
    df["Time_Risk_Score"] = df["Hour"].apply(_hour_risk_score)
    df["Severity_Score"] = df["Crime_Severity"] / max(CRIME_SEVERITY.values())

    df["Composite_Risk_Score"] = (
        0.55 * df["Area_Frequency_Score"]
        + 0.25 * df["Time_Risk_Score"]
        + 0.20 * df["Severity_Score"]
    )
    threshold = df["Composite_Risk_Score"].quantile(0.60)
    df["Risk_Level"] = (df["Composite_Risk_Score"] >= threshold).astype(int)
    df["Risk_Label"] = df["Risk_Level"].map({1: "High Risk", 0: "Low Risk"})
    df = df.sort_values("DateTime").reset_index(drop=True)
    df.to_pickle(cache_path)

    return df


def summarize_areas(df):
    summary = (
        df.groupby("Area")
        .agg(
            crime_count=("Area", "size"),
            latitude=("Latitude", "mean"),
            longitude=("Longitude", "mean"),
            avg_hour=("Hour", "mean"),
            high_risk_share=("Risk_Level", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("crime_count", ascending=False).reset_index(drop=True)


def _hour_risk_score(hour):
    if 18 <= hour <= 23:
        return 1.0
    if 0 <= hour <= 4:
        return 0.85
    if 12 <= hour <= 17:
        return 0.55
    return 0.30


def _standardize_chicago_dataset(df):
    renamed = df.copy()
    renamed["DateTime"] = pd.to_datetime(
        renamed["Date"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce",
    )
    renamed["Crime_Type"] = renamed["Primary Type"].astype(str).str.strip().str.upper()

    renamed["Latitude"] = pd.to_numeric(renamed["Latitude"], errors="coerce")
    renamed["Longitude"] = pd.to_numeric(renamed["Longitude"], errors="coerce")

    missing_coords = renamed["Latitude"].isna() | renamed["Longitude"].isna()
    if missing_coords.any() and "Location" in renamed.columns:
        parsed = renamed.loc[missing_coords, "Location"].astype(str).str.extract(
            r"\(([-\d\.]+),\s*([-\d\.]+)\)"
        )
        renamed.loc[missing_coords, "Latitude"] = pd.to_numeric(parsed[0], errors="coerce")
        renamed.loc[missing_coords, "Longitude"] = pd.to_numeric(parsed[1], errors="coerce")

    empty_series = pd.Series(index=renamed.index, dtype="object")
    community_area = pd.to_numeric(renamed.get("Community Area", empty_series), errors="coerce")
    district = renamed.get("District", empty_series)
    beat = renamed.get("Beat", empty_series)
    block = renamed.get("Block", empty_series)

    renamed["Area"] = community_area.apply(
        lambda value: f"Community Area {int(value)}" if pd.notna(value) else None
    )
    renamed["Area"] = renamed["Area"].fillna(
        district.apply(
            lambda value: f"District {str(value).zfill(3)}"
            if pd.notna(value) and str(value).strip()
            else None
        )
    )
    renamed["Area"] = renamed["Area"].fillna(
        beat.apply(
            lambda value: f"Beat {str(value).zfill(4)}"
            if pd.notna(value) and str(value).strip()
            else None
        )
    )
    renamed["Area"] = renamed["Area"].fillna(block.astype(str).str.strip())

    renamed["Area"] = renamed["Area"].replace({"": None, "nan": None, "None": None})
    renamed["Date"] = renamed["DateTime"].dt.strftime("%Y-%m-%d")
    renamed["Time"] = renamed["DateTime"].dt.strftime("%H:%M")

    return renamed[
        [
            "Date",
            "Time",
            "DateTime",
            "Area",
            "Latitude",
            "Longitude",
            "Crime_Type",
        ]
    ].copy()


def _limit_to_recent_clean_window(df):
    latest_date = df["DateTime"].max()
    if pd.isna(latest_date):
        return df

    cutoff = latest_date - pd.DateOffset(years=RECENT_YEARS_FOR_ANALYSIS)
    filtered = df.loc[df["DateTime"] >= cutoff].copy()
    if filtered.empty:
        filtered = df.copy()

    if len(filtered) > MAX_ANALYSIS_ROWS:
        filtered = filtered.sample(n=MAX_ANALYSIS_ROWS, random_state=RANDOM_STATE)

    return filtered.sort_values("DateTime").reset_index(drop=True)
