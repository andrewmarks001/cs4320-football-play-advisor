
import pandas as pd

BASE_URL = (
    "https://github.com/nflverse/"
    "nflverse-data/releases/download"
)

season = 2024

pbp = pd.read_parquet(
    f"{BASE_URL}/pbp/play_by_play_{season}.parquet"
)

charting = pd.read_parquet(
    f"{BASE_URL}/ftn_charting/"
    f"ftn_charting_{season}.parquet"
)

print("\nRUN LOCATIONS")
print(pbp["run_location"].value_counts(dropna=False))

print("\nRUN GAPS")
print(pbp["run_gap"].value_counts(dropna=False))

print("\nPASS LENGTHS")
print(pbp["pass_length"].value_counts(dropna=False))

print("\nAIR YARDS")
print(pbp["air_yards"].describe())

print("\nSCREEN PASSES")
print(charting["is_screen_pass"].value_counts(dropna=False))

print("\nPLAY ACTION")
print(charting["is_play_action"].value_counts(dropna=False))

print("\nRUN PASS OPTIONS")
print(charting["is_rpo"].value_counts(dropna=False))

print("\nQB SNEAKS")
print(charting["is_qb_sneak"].value_counts(dropna=False))

print("\nPASS PLAYS WITHOUT TARGET DEPTH")
passes = pbp[pbp["play_type"] == "pass"]
print(passes["air_yards"].isna().sum())

print("\nCHECKING PARTICIPATION DATA")

try:
    participation = pd.read_parquet(
        f"{BASE_URL}/pbp_participation/"
        "pbp_participation.parquet"
    )

    print(participation.columns.tolist())

    if "route" in participation.columns:
        print("\nRECEIVER ROUTES")
        print(
            participation["route"]
            .value_counts(dropna=False)
        )

except Exception as error:
    print(error)
