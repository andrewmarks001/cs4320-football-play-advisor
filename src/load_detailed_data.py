
from pathlib import Path
import pandas as pd

from src.load_nfl_data import BASE_URL, SEASONS


def classify_play(row):

    if row["play_type"] == "run":

        if row["is_qb_sneak"] == True:
            return "qb_sneak"

        if row["run_location"] == "middle":
            return "inside_run"

        if row["run_gap"] in ["guard", "tackle"]:
            return "inside_run"

        if row["run_gap"] == "end":
            return "outside_run"

    if row["play_type"] == "pass":

        if row["is_screen_pass"] == True:
            return "screen_pass"

        if row["is_play_action"] == True:
            return "play_action_pass"

        air_yards = row["air_yards"]

        if pd.isna(air_yards):
            return "unknown_pass"

        if air_yards < 10:
            return "short_pass"

        if air_yards < 20:
            return "intermediate_pass"

        return "deep_pass"

    return "unknown"


def main():

    datasets = []

    for season in SEASONS:

        print(f"Downloading {season} data...")

        pbp = pd.read_parquet(
            f"{BASE_URL}/pbp/"
            f"play_by_play_{season}.parquet"
        )

        charting = pd.read_parquet(
            f"{BASE_URL}/ftn_charting/"
            f"ftn_charting_{season}.parquet"
        )

        charting = charting.rename(columns={
            "nflverse_game_id": "game_id",
            "nflverse_play_id": "play_id"
        })

        charting = charting[[
            "game_id",
            "play_id",
            "qb_location",
            "n_offense_backfield",
            "n_defense_box",
            "is_screen_pass",
            "is_play_action",
            "is_rpo",
            "is_qb_sneak"
        ]].drop_duplicates(["game_id", "play_id"])

        pbp["play_id"] = pbp["play_id"].astype(int)

        charting["play_id"] = (
            charting["play_id"].astype(int)
        )

        merged = pbp.merge(
            charting,
            on=["game_id", "play_id"],
            how="inner"
        )

        datasets.append(merged)

    df = pd.concat(datasets, ignore_index=True)

    df = df[
        df["play_type"].isin(["run", "pass"])
    ].copy()

    df = df[
        df["qb_scramble"].fillna(0) == 0
    ]

    df = df[
        df["qb_location"].isin(["U", "S", "P"])
    ]

    df = df[df["is_rpo"] == False].copy()

    df["play"] = df.apply(classify_play, axis=1)

    df = df.dropna(subset=["epa"])

    df["success"] = (df["epa"] > 0).astype(int)

    columns = [
        "season",
        "qb_location",
        "n_offense_backfield",
        "n_defense_box",
        "down",
        "ydstogo",
        "yardline_100",
        "play",
        "success",
        "yards_gained",
        "epa"
    ]

    df = df[columns].dropna()

    print("\nPlay category counts:")
    print(df["play"].value_counts())

    print("\nUnclassified plays:")

    print(
        df["play"].isin([
            "unknown",
            "unknown_pass"
        ]).sum()
    )

    df = df[
        ~df["play"].isin([
            "unknown",
            "unknown_pass"
        ])
    ]

    Path("data/nfl").mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        "data/nfl/detailed_plays.csv",
        index=False
    )

    print(f"\nSaved {len(df)} classified plays.")

    summary = df.groupby("play").agg(
        total_plays=("success", "size"),
        success_rate=("success", "mean"),
        average_yards=("yards_gained", "mean"),
        average_epa=("epa", "mean")
    )

    print("\nHistorical Play Statistics:")
    print(summary.round(3))

    print("\nPlay Counts by Season:")
    print(pd.crosstab(df["play"], df["season"]))


if __name__ == "__main__":
    main()
