
import pandas as pd

from src.load_nfl_data import BASE_URL, SEASONS


for season in SEASONS:

    print(f"\nChecking {season}...")

    pbp = pd.read_parquet(
        f"{BASE_URL}/pbp/"
        f"play_by_play_{season}.parquet"
    )

    charting = pd.read_parquet(
        f"{BASE_URL}/ftn_charting/"
        f"ftn_charting_{season}.parquet"
    )

    participation = pd.read_parquet(
        f"{BASE_URL}/pbp_participation/"
        f"pbp_participation_{season}.parquet"
    )

    print("\nParticipation columns:")
    print(participation.columns.tolist())

    print("\nParticipation sample:")
    print(participation.head(2).to_string())

    charting = charting.rename(columns={
        "nflverse_game_id": "game_id",
        "nflverse_play_id": "play_id"
    })

    charting = charting[[
        "game_id",
        "play_id",
        "n_blitzers",
        "n_pass_rushers"
    ]].drop_duplicates(["game_id", "play_id"])

    pbp["play_id"] = pbp["play_id"].astype(int)
    charting["play_id"] = charting["play_id"].astype(int)

    merged = pbp.merge(
        charting,
        on=["game_id", "play_id"],
        how="inner"
    )

    merged = merged[
        merged["play_type"].isin(["run", "pass"])
    ]

    print("\nBlitzers by play type:")

    print(pd.crosstab(
        merged["n_blitzers"],
        merged["play_type"]
    ))

    print("\nPass rushers by play type:")

    print(pd.crosstab(
        merged["n_pass_rushers"],
        merged["play_type"]
    ))

    print("\nMissing values by play type:")

    print(
        merged.groupby("play_type")[
            ["n_blitzers", "n_pass_rushers"]
        ].apply(lambda x: x.isna().sum())
    )

    if "route" in participation.columns:

        print("\nAvailable receiver routes:")

        print(
            participation["route"]
            .value_counts(dropna=False)
        )
