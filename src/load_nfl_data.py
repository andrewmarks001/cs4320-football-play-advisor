
from pathlib import Path

import pandas as pd


BASE_URL = (
    "https://github.com/nflverse/"
    "nflverse-data/releases/download"
)

SEASONS = [2022, 2023, 2024]


def load_data():
    datasets = []

    for season in SEASONS:
        print(f"Downloading {season} data...")

        pbp = pd.read_parquet(
            f"{BASE_URL}/pbp/play_by_play_{season}.parquet"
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
            "n_defense_box"
        ]].drop_duplicates(["game_id", "play_id"])

        pbp["play_id"] = pbp["play_id"].astype(int)
        charting["play_id"] = charting["play_id"].astype(int)

        merged = pbp.merge(
            charting,
            on=["game_id", "play_id"],
            how="inner"
        )

        datasets.append(merged)

    return pd.concat(datasets, ignore_index=True)


def preprocess(df):
    df = df[
        df["play_type"].isin(["run", "pass"])
    ].copy()

    df = df[df["qb_scramble"].fillna(0) == 0]

    df = df[df["qb_location"].isin(["U", "S", "P"])]

    df["play"] = df["play_type"]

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

    return df


if __name__ == "__main__":
    data = load_data()
    data = preprocess(data)

    output = Path("data/nfl")
    output.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        output / "historical_plays.csv",
        index=False
    )

    print(f"Saved {len(data)} historical plays.")
    print(data["play"].value_counts())
    print(data.head())
