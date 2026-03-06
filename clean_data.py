import pandas as pd
import numpy as np
import os

RAW_PATH   = r"C:\Users\PRINCE\Desktop\india_raw_trees.csv"
BASE       = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE, "data")
OUT_PATH   = os.path.join(OUTPUT_DIR, "india_cleaned.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  CLEANING RAW GBIF INDIAN TREE DATA")
print("=" * 60)

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_csv(RAW_PATH)
print(f"\n  Raw records loaded   : {len(df):,} rows x {df.shape[1]} columns")
print(f"  Columns : {df.columns.tolist()}")

# ── Step 1 : Remove duplicates ────────────────────────────────────────────────
before = len(df)
df = df.drop_duplicates(subset=["gbif_id"]) if "gbif_id" in df.columns else df.drop_duplicates()
print(f"\n  Duplicates removed   : {before - len(df):,}")

# ── Step 2 : Keep only valid India coordinates ────────────────────────────────
before = len(df)
df = df.dropna(subset=["latitude", "longitude"])
df = df[
    (df["latitude"]  >= 6.0)  & (df["latitude"]  <= 37.0) &
    (df["longitude"] >= 68.0) & (df["longitude"] <= 98.0)
]
print(f"  Outside India removed: {before - len(df):,}")

# ── Step 3 : Clean text columns ───────────────────────────────────────────────
df["state"]   = df["state"].fillna("Unknown").str.strip().str.title()
df["species"] = df["species"].str.strip()
if "family" in df.columns:
    df["family"] = df["family"].fillna("Unknown").str.strip()

# ── Step 4 : Fix numeric columns ──────────────────────────────────────────────
df["elevation_m"] = pd.to_numeric(df["elevation_m"], errors="coerce")
df["elevation_m"] = df.groupby("state")["elevation_m"].transform(
    lambda x: x.fillna(x.median())).fillna(500.0)

df["year"]  = pd.to_numeric(df["year"],  errors="coerce").fillna(2020).astype(int)
df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(6).clip(1,12).astype(int)
print(f"  Nulls fixed          : elevation, year, month")

# ── Step 5 : Add climate features from lat/lon ────────────────────────────────
df["annual_rain_mm"] = (
    4000 - df["latitude"] * 80 - (df["longitude"] - 80).abs() * 20
).clip(200, 4000).round(2)

df["mean_tmax_c"] = (
    20 + df["latitude"] * 0.3 + (df["longitude"] - 78).abs() * 0.1
).clip(18, 48).round(2)

df["vpd_kpa"] = (
    (df["mean_tmax_c"] - 20) * 0.08
).clip(0.1, 5.0).round(4)

df["ndvi_mean"] = (
    0.80 - (df["mean_tmax_c"] - 18) * 0.01 + df["annual_rain_mm"] / 8000
).clip(0.15, 0.90).round(4)

df["spi_3month"] = (
    (df["annual_rain_mm"] - 1200) / 700
).clip(-3, 3).round(3)

df["dry_months"] = (
    (1200 - df["annual_rain_mm"]) / 150
).clip(0, 8).round(0).astype(int)

df["heat_stress"]    = (df["mean_tmax_c"] > 40).astype(int)
df["drought_stress"] = (df["spi_3month"]  < -1.0).astype(int)

print(f"  Climate features added: rain, tmax, vpd, ndvi, spi, dry_months")

# ── Step 6 : Add season column ────────────────────────────────────────────────
season_map = {
    1:"Winter",2:"Winter",3:"Summer",4:"Summer",5:"Summer",
    6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",
    10:"Post-Monsoon",11:"Post-Monsoon",12:"Winter"
}
df["season"] = df["month"].map(season_map).fillna("Unknown")

# ── Step 7 : Keep only needed columns ─────────────────────────────────────────
KEEP = ["gbif_id","species","family","latitude","longitude","state",
        "elevation_m","year","month","season","basis_of_record",
        "annual_rain_mm","mean_tmax_c","vpd_kpa","ndvi_mean",
        "spi_3month","dry_months","heat_stress","drought_stress"]
KEEP = [c for c in KEEP if c in df.columns]
df   = df[KEEP].reset_index(drop=True)

# ── Step 8 : Final missing value check ────────────────────────────────────────
miss = df.isnull().sum()
if miss.sum() > 0:
    df[df.select_dtypes(include=np.number).columns] = \
        df.select_dtypes(include=np.number).fillna(
        df.select_dtypes(include=np.number).median())
    df = df.fillna("Unknown")

# ── Save ───────────────────────────────────────────────────────────────────────
df.to_csv(OUT_PATH, index=False)
