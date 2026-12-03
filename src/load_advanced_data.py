
from pathlib import Path
import re
import pandas as pd

from src.load_nfl_data import BASE_URL, SEASONS
from src.load_detailed_data import classify_play


POSITION_GROUPS = {
    "DL": "dl",
    "DE": "dl",
    "DT": "dl",
    "NT": "dl",

    "LB": "lb",
    "ILB": "lb",
    "OLB": "lb",
    "MLB": "lb",

    "DB": "db",
    "CB": "db",
    "S": "db",
    "FS": "db",
    "SS": "db",
    "SAF": "db"
}


ROUTE_MAPPING = {
    "HITCH": "hitch_curl",
    "HITCH/CURL": "hitch_curl",

    "FLAT": "flat",
    "SWING": "flat",

    "OUT": "out",
    "QUICK OUT": "out",
    "DEEP OUT": "out",

    "CROSS": "cross",
    "SHALLOW CROSS/DRAG": "cross",

    "IN": "dig",
    "IN/DIG": "dig",

    "GO": "go",
    "SLANT": "slant",
    "POST": "post",
    "CORNER": "corner",
    "SCREEN": "screen",
    "WHEEL": "wheel",

    "ANGLE": "angle",
    "TEXAS/ANGLE": "angle"
}


def parse_defense(personnel):

    if pd.isna(personnel):
        return None, None, None

    counts = {
        "dl": 0,
        "lb": 0,
        "db": 0
    }

    for item in personnel.split(","):

        match = re.fullmatch(
            r"(\d+)\s+([A-Z]+)",
            item.strip()
        )

        if match is None:
            return None, None, None

        count = int(match.group(1))
        position = match.group(2)

        group = POSITION_GROUPS.get(position)

        if group is None:
            return None, None, None

        counts[group] += count

    if sum(counts.values()) != 11:
        return None, None, None

    return (
        counts["dl"],
        counts["lb"],
        counts["db"]
    )


def normalize_ids(df):

    df = df.copy()

    df["play_id"] = pd.to_numeric(
        df["play_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["game_id", "play_id"]
    )

    df["play_id"] = df["play_id"].astype(int)

    return df


def load_season(season):

    print(f"\nDownloading {season}...")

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

    charting = charting.rename(columns={
        "nflverse_game_id": "game_id",
        "nflverse_play_id": "play_id"
    })

    participation = participation.rename(columns={
        "nflverse_game_id": "game_id"
    })

    charting = charting[[
        "game_id",
        "play_id",
        "qb_location",
        "n_offense_backfield",
        "n_defense_box",
        "n_blitzers",
        "n_pass_rushers",
        "is_screen_pass",
        "is_play_action",
        "is_rpo",
        "is_qb_sneak"
    ]]

    participation = participation[[
        "game_id",
        "play_id",
        "offense_formation",
        "defense_personnel",
        "defense_man_zone_type",
        "defense_coverage_type",
        "route"
    ]]

    pbp = normalize_ids(pbp)

    charting = normalize_ids(
        charting
    ).drop_duplicates(["game_id", "play_id"])

    participation = normalize_ids(
        participation
    ).drop_duplicates(["game_id", "play_id"])

    merged = pbp.merge(
        charting,
        on=["game_id", "play_id"],
        how="inner",
        validate="one_to_one"
    )

    print("After FTN merge:", len(merged))

    merged = merged.merge(
        participation,
        on=["game_id", "play_id"],
        how="inner",
        validate="one_to_one"
    )

    print("After participation merge:", len(merged))

    return merged


def main():

    datasets = []

    for season in SEASONS:
        datasets.append(load_season(season))

    df = pd.concat(
        datasets,
        ignore_index=True
    )

    df = df[
        df["play_type"].isin(["run", "pass"])
    ].copy()

    df = df[
        df["qb_scramble"].fillna(0) == 0
    ]

    df = df[
        df["is_rpo"] == False
    ].copy()

    df = df[
        df["qb_location"].isin(["U", "S", "P"])
    ].copy()

    # Convert defensive personnel to counts

    personnel = df["defense_personnel"].apply(
        parse_defense
    )

    df[[
        "defensive_linemen",
        "linebackers",
        "defensive_backs"
    ]] = pd.DataFrame(
        personnel.tolist(),
        index=df.index
    )

    # Remove invalid personnel records

    df = df.dropna(subset=[
        "defensive_linemen",
        "linebackers",
        "defensive_backs"
    ]).copy()

    df["defensive_front"] = (
        df["defensive_linemen"].astype(int).astype(str)
        + "-"
        + df["linebackers"].astype(int).astype(str)
        + "-"
        + df["defensive_backs"].astype(int).astype(str)
    )

    # Standardize receiver routes

    df["receiver_route"] = (
        df["route"]
        .astype("string")
        .str.strip()
        .str.upper()
        .map(ROUTE_MAPPING)
    )

    # Standardize defensive coverage

    df["coverage"] = (
        df["defense_coverage_type"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
    )

    # Existing detailed play categories

    df["play"] = df.apply(
        classify_play,
        axis=1
    )

    # Clean invalid pass-rusher counts

    df.loc[
        ~df["n_pass_rushers"].between(1, 11),
        "n_pass_rushers"
    ] = float("nan")

    df.loc[
        ~df["n_blitzers"].between(0, 11),
        "n_blitzers"
    ] = float("nan")

    # Group uncommon heavy blitzes

    df["blitz_group"] = (
        df["n_blitzers"].clip(upper=3)
    )

    # Remove invalid game situations

    df = df[df["down"].isin([1, 2, 3, 4])]

    df = df[
        df["n_defense_box"].between(1, 11)
    ]

    df = df.dropna(subset=[
        "epa",
        "yards_gained",
        "ydstogo",
        "yardline_100",
        "n_offense_backfield"
    ]).copy()

    df["success"] = (
        df["epa"] > 0
    ).astype(int)

    common_columns = [
        "season",
        "game_id",
        "play_id",
        "qb_location",
        "n_offense_backfield",
        "n_defense_box",
        "defensive_linemen",
        "linebackers",
        "defensive_backs",
        "defensive_front",
        "down",
        "ydstogo",
        "yardline_100",
        "success",
        "yards_gained",
        "epa"
    ]

    # Create running dataset

    runs = df[
        (df["play_type"] == "run")
        & df["play"].isin([
            "inside_run",
            "outside_run",
            "qb_sneak"
        ])
    ].copy()

    runs = runs[
        common_columns + ["play"]
    ]

    # Create passing dataset

    passes = df[
        df["play_type"] == "pass"
    ].copy()

    passes = passes.dropna(subset=[
        "receiver_route",
        "blitz_group",
        "coverage"
    ])

    passes = passes[
        common_columns + [
            "receiver_route",
            "blitz_group",
            "n_pass_rushers",
            "coverage",
            "is_play_action"
        ]
    ]

    # Save datasets

    Path("data/nfl").mkdir(
        parents=True,
        exist_ok=True
    )

    runs.to_csv(
        "data/nfl/advanced_runs.csv",
        index=False
    )

    passes.to_csv(
        "data/nfl/advanced_passes.csv",
        index=False
    )

    print("\nTotal Running Plays:", len(runs))
    print("Total Passing Plays:", len(passes))

    print("\nRunning Plays by Season:")
    print(runs["season"].value_counts().sort_index())

    print("\nPassing Plays by Season:")
    print(passes["season"].value_counts().sort_index())

    print("\nDefensive Personnel Groups:")
    print(df["defensive_front"].value_counts().head(20))

    print("\nRunning Play Categories:")
    print(runs["play"].value_counts())

    print("\nReceiver Routes:")
    print(passes["receiver_route"].value_counts())

    print("\nBlitz Groups:")
    print(passes["blitz_group"].value_counts())

    print("\nDefensive Coverages:")
    print(passes["coverage"].value_counts())

    print("\nReceiver Routes by Blitz Group:")

    print(pd.crosstab(
        passes["receiver_route"],
        passes["blitz_group"]
    ))

    print("\nAdvanced datasets saved successfully.")


if __name__ == "__main__":
    main()
