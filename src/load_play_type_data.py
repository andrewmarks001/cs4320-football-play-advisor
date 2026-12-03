
from pathlib import Path

import pandas as pd

from src.load_nfl_data import SEASONS

from src.load_advanced_data import (
    load_season,
    parse_defense
)


def main():

    datasets = []

    for season in SEASONS:

        datasets.append(load_season(season))

    df = pd.concat(
        datasets,
        ignore_index=True
    )

    # Include designed runs and passing attempts.
    # Passing attempts include sacks and scrambles.

    df = df[
        df["play_type"].isin(["run", "pass"])
    ].copy()

    df["play"] = df["play_type"]

    df.loc[
        df["qb_scramble"].fillna(0) == 1,
        "play"
    ] = "pass"

    df.loc[
        df["sack"].fillna(0) == 1,
        "play"
    ] = "pass"

    # Exclude run-pass options because their
    # intended play type can be ambiguous.

    df = df[
        df["is_rpo"] == False
    ].copy()

    # Keep supported quarterback alignments.

    df = df[
        df["qb_location"].isin(["U", "S", "P"])
    ].copy()

    # Extract defensive personnel.

    personnel = df[
        "defense_personnel"
    ].apply(parse_defense)

    df[
        [
            "defensive_linemen",
            "linebackers",
            "defensive_backs"
        ]
    ] = pd.DataFrame(
        personnel.tolist(),
        index=df.index
    )

    df = df.dropna(
        subset=[
            "defensive_linemen",
            "linebackers",
            "defensive_backs"
        ]
    ).copy()

    # Remove invalid game situations.

    df = df[
        df["down"].isin([1, 2, 3, 4])
    ]

    df = df[
        df["n_defense_box"].between(1, 11)
    ]

    df = df[
        df["yardline_100"].between(1, 99)
    ]

    df = df[
        df["ydstogo"] >= 1
    ]

    df = df[
        df["ydstogo"] <= df["yardline_100"]
    ]

    # Define success as positive EPA.

    df = df.dropna(
        subset=["epa"]
    ).copy()

    df["success"] = (
        df["epa"] > 0
    ).astype(int)

    columns = [
        "season",
        "game_id",
        "play_id",
        "qb_location",
        "n_offense_backfield",
        "n_defense_box",
        "defensive_linemen",
        "linebackers",
        "defensive_backs",
        "down",
        "ydstogo",
        "yardline_100",
        "play",
        "success",
        "yards_gained",
        "epa"
    ]

    df = df[columns].dropna()

    output = Path("data/nfl")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output / "play_type_data.csv",
        index=False
    )

    print("\nDataset created successfully.")

    print(f"\nTotal plays: {len(df):,}")

    print("\nPlay Counts:")

    print(df["play"].value_counts())

    print("\nPlay Counts by Season:")

    print(
        pd.crosstab(
            df["season"],
            df["play"]
        )
    )

    print("\nHistorical Play Statistics:")

    summary = df.groupby("play").agg(
        total_plays=("success", "size"),
        success_rate=("success", "mean"),
        average_yards=("yards_gained", "mean"),
        average_epa=("epa", "mean")
    )

    print(summary.round(4))

    print("\nSuccess Rates by Down:")

    print(
        pd.pivot_table(
            df,
            values="success",
            index="down",
            columns="play",
            aggfunc="mean"
        ).round(4)
    )

    print(
        "\nSaved data/nfl/play_type_data.csv"
    )


if __name__ == "__main__":

    main()
